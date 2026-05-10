#!/usr/bin/env python3
"""
Generate a two-panel animated GIF showing the Aliens generalisation gap.

Since GVGAI gameplay can't be recorded without the gvgai package, this script
creates an animated bar-chart comparison using the real experimental data:

  Left panel  : Training level (Level 0, DORL mean ~47.3)
  Right panel : Test level     (Level 3, DORL mean ~18.2) — worst test level

The bars animate upward, holding the final frame for 2 seconds, then the gap
annotation fades in. The result is more legible than gameplay footage for a
30-minute remote presentation.

Usage (from code/ directory, venv active):
    python scripts/make_aliens_gap_gif.py
    python scripts/make_aliens_gap_gif.py --train-score 47.3 --test-score 18.2 --fps 20
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

# ── Layout constants ─────────────────────────────────────────────────────────
PANEL_W   = 360
PANEL_H   = 480
DIVIDER_W = 6
CANVAS_W  = PANEL_W * 2 + DIVIDER_W
CANVAS_H  = PANEL_H

BAR_X0    = 60       # bar left edge
BAR_X1    = PANEL_W - 60  # bar right edge (= 300)
BAR_W     = BAR_X1 - BAR_X0

CHART_TOP = 80       # y-coordinate of the top of the chart area
CHART_BOT = PANEL_H - 100  # y-coordinate of the zero-line
CHART_H   = CHART_BOT - CHART_TOP

MAX_SCORE = 60.0     # y-axis maximum

# ── Colours ──────────────────────────────────────────────────────────────────
BG           = (15, 15, 25)
TRAIN_BG     = (25, 60, 35)
TEST_BG      = (60, 25, 25)
TRAIN_BAR    = (60, 200, 90)
TEST_BAR     = (220, 70, 70)
LABEL_FG     = (230, 230, 230)
AXIS_FG      = (100, 100, 110)
GAP_FG       = (255, 220, 50)
DIVIDER_FG   = (60, 60, 70)

HOLD_FRAMES  = 16    # frames to hold at peak before gap annotation
GAP_FRAMES   = 12    # frames for gap annotation fade-in
END_FRAMES   = 24    # frames to hold final state


def _font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for p in [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
        "/usr/share/fonts/TTF/DejaVuSans-Bold.ttf",
    ]:
        try:
            return ImageFont.truetype(p, size)
        except (IOError, OSError):
            pass
    return ImageFont.load_default()


def _centred_text(draw: ImageDraw.Draw, text: str, cx: int, y: int,
                  font: ImageFont.ImageFont, fill: tuple) -> None:
    bb = draw.textbbox((0, 0), text, font=font)
    w = bb[2] - bb[0]
    draw.text((cx - w // 2, y), text, fill=fill, font=font)


def draw_panel(
    draw: ImageDraw.Draw,
    ox: int,          # panel left-edge x offset on canvas
    label: str,
    sublabel: str,
    score: float,     # current animated score (0..final)
    final_score: float,
    bar_colour: tuple,
    bg_colour: tuple,
    show_gap: bool,
    gap_alpha: float,  # 0..1
    gap_pct: float,
):
    """Draw one panel into the shared ImageDraw context."""
    # Background
    draw.rectangle([(ox, 0), (ox + PANEL_W, PANEL_H)], fill=bg_colour)

    fn28 = _font(28)
    fn20 = _font(20)
    fn16 = _font(16)
    fn14 = _font(14)

    # Title
    _centred_text(draw, label,    ox + PANEL_W // 2, 12, fn28, LABEL_FG)
    _centred_text(draw, sublabel, ox + PANEL_W // 2, 46, fn20, AXIS_FG)

    # Axis
    ax0 = ox + BAR_X0
    ax1 = ox + BAR_X1
    draw.line([(ax0, CHART_TOP), (ax0, CHART_BOT + 5)],      fill=AXIS_FG, width=2)
    draw.line([(ax0, CHART_BOT), (ax1 + 10, CHART_BOT)],     fill=AXIS_FG, width=2)

    # Y-axis ticks
    for tick in [0, 20, 40, 60]:
        ty = CHART_BOT - int(CHART_H * tick / MAX_SCORE)
        draw.line([(ax0 - 5, ty), (ax0, ty)], fill=AXIS_FG, width=1)
        _centred_text(draw, str(tick), ox + BAR_X0 - 22, ty - 8, fn14, AXIS_FG)

    # Animated bar
    bar_h = int(CHART_H * score / MAX_SCORE)
    bar_top = CHART_BOT - bar_h
    if bar_h > 0:
        draw.rectangle(
            [(ax0 + 20, bar_top), (ax1 - 20, CHART_BOT)],
            fill=bar_colour,
        )

    # Score label above bar
    score_y = max(bar_top - 34, CHART_TOP)
    _centred_text(draw, f"{score:.1f}", ox + PANEL_W // 2, score_y, fn28, LABEL_FG)

    # Gap annotation (only on test panel when show_gap=True)
    if show_gap and gap_alpha > 0:
        alpha_i = int(gap_alpha * 255)
        # Arrow stub
        arrow_x = ox + PANEL_W // 2
        arrow_y_top = CHART_BOT - int(CHART_H * final_score / MAX_SCORE) - 10
        arrow_y_bot = CHART_BOT - int(CHART_H * final_score / MAX_SCORE) - 90
        a = max(0, int(alpha_i * 0.5))
        draw.line([(arrow_x, arrow_y_top), (arrow_x, arrow_y_bot)],
                  fill=(GAP_FG[0], GAP_FG[1], GAP_FG[2]), width=3)
        gap_txt = f"−{gap_pct:.0f}% gap"
        bb = draw.textbbox((0, 0), gap_txt, font=fn20)
        tw = bb[2] - bb[0]
        draw.text((arrow_x - tw // 2, arrow_y_bot - 30), gap_txt,
                  fill=GAP_FG, font=fn20)


def make_frame(
    train_score: float,
    test_score:  float,
    train_final: float,
    test_final:  float,
    show_gap:    bool,
    gap_alpha:   float,
    gap_pct:     float,
) -> Image.Image:
    canvas = Image.new("RGB", (CANVAS_W, CANVAS_H), BG)
    draw   = ImageDraw.Draw(canvas)

    # Divider
    draw.rectangle(
        [(PANEL_W, 0), (PANEL_W + DIVIDER_W, CANVAS_H)],
        fill=DIVIDER_FG,
    )

    draw_panel(draw, 0,        "Training level", "Level 0 (Aliens)",
               train_score, train_final, TRAIN_BAR, TRAIN_BG,
               False, 0.0, gap_pct)
    draw_panel(draw, PANEL_W + DIVIDER_W, "Test level", "Level 3 (Aliens)",
               test_score, test_final, TEST_BAR, TEST_BG,
               show_gap, gap_alpha, gap_pct)

    return canvas


def ease_in_out(t: float) -> float:
    """Smooth 0→1 easing."""
    return t * t * (3 - 2 * t)


def main():
    ap = argparse.ArgumentParser(description="Aliens generalisation-gap animated GIF")
    ap.add_argument("--train-score", type=float, default=47.3,
                    help="DORL mean reward on training level 0")
    ap.add_argument("--test-score",  type=float, default=18.2,
                    help="DORL mean reward on test level 3 (worst test level)")
    ap.add_argument("--fps",  type=int, default=20)
    ap.add_argument("--rise-frames", type=int, default=30,
                    help="Frames to animate bar rising")
    ap.add_argument("--output", default=None)
    args = ap.parse_args()

    out_dir = Path(__file__).parent.parent.parent / "visualizations"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = Path(args.output) if args.output else out_dir / "aliens_dorl_train_vs_test.gif"

    train_final = args.train_score
    test_final  = args.test_score
    gap_pct     = 100.0 * (train_final - test_final) / train_final

    images: list[Image.Image] = []

    # Phase 1: both bars rise together
    for i in range(args.rise_frames):
        t = ease_in_out(i / (args.rise_frames - 1))
        images.append(make_frame(
            train_score = t * train_final,
            test_score  = t * test_final,
            train_final = train_final,
            test_final  = test_final,
            show_gap    = False,
            gap_alpha   = 0.0,
            gap_pct     = gap_pct,
        ))

    # Phase 2: hold at peak
    for _ in range(HOLD_FRAMES):
        images.append(make_frame(train_final, test_final, train_final, test_final,
                                 False, 0.0, gap_pct))

    # Phase 3: gap annotation fades in
    for i in range(GAP_FRAMES):
        alpha = ease_in_out(i / (GAP_FRAMES - 1))
        images.append(make_frame(train_final, test_final, train_final, test_final,
                                 True, alpha, gap_pct))

    # Phase 4: hold final state
    for _ in range(END_FRAMES):
        images.append(make_frame(train_final, test_final, train_final, test_final,
                                 True, 1.0, gap_pct))

    duration_ms = int(1000 / args.fps)
    images[0].save(
        out_path,
        save_all=True,
        append_images=images[1:],
        duration=duration_ms,
        loop=0,
        optimize=False,
    )
    total_s = len(images) / args.fps
    print(f"Saved: {out_path}")
    print(f"  {len(images)} frames  |  {total_s:.1f}s  |  {args.fps} fps  |  {images[0].size}")
    print(f"  Training {train_final:.1f}  →  Test {test_final:.1f}  (−{gap_pct:.0f}%)")


if __name__ == "__main__":
    main()
