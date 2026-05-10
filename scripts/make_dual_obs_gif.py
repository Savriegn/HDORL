#!/usr/bin/env python3
"""
Generate a dual-observation GIF for a GVGAI game episode.

Layout
------
Left column (both scaled to the same width):
  ┌─────────────────────┐
  │  [banner] Game View │
  │  game render        │
  ├─────────────────────┤
  │  [banner] Global    │
  │  tile-vector grid   │
  └─────────────────────┘

Right column:
  ┌──────────────┐
  │[banner] Local│
  │  5×5 grid   │
  │  (very large)│
  │              │
  │              │
  │              │
  └──────────────┘

Below the two columns (full width):
  ┌─────────────────────────────────────────────────────┐
  │  Action: UP | Reward: +1.0 | Total: 15.0 | Step: 42 │
  ├─────────────────────────────────────────────────────┤
  │  FIXED LEGEND — all 16 tile types, every frame      │
  └─────────────────────────────────────────────────────┘

Usage
-----
    # From code/ dir, venv active:
    python scripts/make_dual_obs_gif.py --game aliens --model dorl --seed 42 --level 0
    python scripts/make_dual_obs_gif.py --game aliens --model dorl --seed 42 --level 3
    python scripts/make_dual_obs_gif.py --game zelda  --model hdorl --seed 42 --level 0
"""
from __future__ import annotations

import argparse
import sys
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
from PIL import Image, ImageDraw, ImageFont

import hdorl.models.feature_extractor  # noqa: F401
from stable_baselines3 import PPO

# ──────────────────────────────────────────────────────────────────────────────
# Tile type catalogue  (index 0-15 matches the one-hot channel order)
# ──────────────────────────────────────────────────────────────────────────────
TILE_NAMES = [
    "Empty",      "Wall",     "Player",  "Enemy",
    "Key/Goal",   "Door",     "Bullet",  "Floor",
    "Resource",   "NPC",      "Water",   "Portal",
    "Special",    "Neutral",  "Treasure","Other",
]
TILE_COLORS = [
    (20,  20,  30 ),   # 0  Empty          dark navy
    (139, 90,  43 ),   # 1  Wall           brown
    (50,  205, 50 ),   # 2  Player         lime green
    (220, 40,  40 ),   # 3  Enemy          red
    (255, 215, 0  ),   # 4  Key/Goal       gold
    (65,  105, 225),   # 5  Door           royal blue
    (255, 100, 255),   # 6  Bullet         magenta
    (128, 128, 128),   # 7  Floor          gray
    (34,  139, 34 ),   # 8  Resource       forest green
    (255, 165, 0  ),   # 9  NPC            orange
    (64,  224, 208),   # 10 Water          turquoise
    (148, 0,   211),   # 11 Portal         purple
    (255, 182, 193),   # 12 Special        pink
    (192, 192, 192),   # 13 Neutral        silver
    (255, 255, 0  ),   # 14 Treasure       yellow
    (255, 255, 255),   # 15 Other          white
]

# ──────────────────────────────────────────────────────────────────────────────
# Layout constants  (all in pixels)
# ──────────────────────────────────────────────────────────────────────────────
# Global obs grid — cell size governs the left-column width
CELL_GLOBAL = 15          # px per tile cell  →  59×15 = 885 left-col width
CELL_LOCAL  = 84          # px per tile cell  →  5×84  = 420 local-obs size

BANNER_H    = 40          # label banner above each sub-panel
INNER_DIV_H = 6           # horizontal rule between game and global in left col
COL_DIV_W   = 8           # vertical rule between left and right columns
INFO_H      = 36          # info bar height
LEGEND_H    = 56          # fixed legend height (2 rows × 28 px)
RIGHT_PAD   = 20          # horizontal padding inside right column

BG          = (18,  18,  28 )
BANNER_GAME = (38,  80,  155)   # blue
BANNER_GLOB = (38,  100, 68 )   # green
BANNER_LOC  = (130, 55,  20 )   # orange-brown
DIVIDER_COL = (55,  55,  65 )
INFO_BG     = (22,  22,  35 )
INFO_FG     = (220, 220, 220)
LEGEND_BG   = (28,  28,  42 )
SWATCH_H    = 14
SWATCH_W    = 20


# ──────────────────────────────────────────────────────────────────────────────
# Helpers
# ──────────────────────────────────────────────────────────────────────────────
def _font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for p in [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
        "/usr/share/fonts/TTF/DejaVuSans-Bold.ttf",
    ]:
        try:
            return ImageFont.truetype(p, size)
        except (IOError, OSError):
            pass
    return ImageFont.load_default()


def _centred(draw: ImageDraw.Draw, text: str, cx: int, cy: int, font, fill) -> None:
    bb = draw.textbbox((0, 0), text, font=font)
    w, h = bb[2] - bb[0], bb[3] - bb[1]
    draw.text((cx - w // 2, cy - h // 2), text, fill=fill, font=font)


def render_tile_grid(
    obs: np.ndarray,         # (16, H, W) one-hot
    cell_px: int,
    highlight_center: bool = False,
) -> Image.Image:
    """Render a tile-vector obs as a sharp grid image."""
    tile_idx = np.argmax(obs, axis=0)   # (H, W)
    rows, cols = tile_idx.shape
    w_px = cols * cell_px + 1
    h_px = rows * cell_px + 1

    img  = Image.new("RGB", (w_px, h_px), (40, 40, 50))
    draw = ImageDraw.Draw(img)

    for r in range(rows):
        for c in range(cols):
            t = tile_idx[r, c]
            x0, y0 = c * cell_px + 1, r * cell_px + 1
            x1, y1 = x0 + cell_px - 1, y0 + cell_px - 1
            draw.rectangle([x0, y0, x1, y1], fill=TILE_COLORS[t])

    # Grid lines
    grid_c = (60, 60, 70)
    for r in range(rows + 1):
        draw.line([(0, r * cell_px), (w_px, r * cell_px)], fill=grid_c)
    for c in range(cols + 1):
        draw.line([(c * cell_px, 0), (c * cell_px, h_px)], fill=grid_c)

    # Highlight avatar cell in local obs
    if highlight_center:
        cr, cc = rows // 2, cols // 2
        for off in range(3):
            draw.rectangle(
                [cc*cell_px+off, cr*cell_px+off,
                 (cc+1)*cell_px-off, (cr+1)*cell_px-off],
                outline=(255, 255, 255),
            )

    return img


def draw_banner(draw: ImageDraw.Draw, x0: int, y0: int, w: int, h: int,
                text: str, bg: tuple, font) -> None:
    draw.rectangle([(x0, y0), (x0 + w, y0 + h)], fill=bg)
    _centred(draw, text, x0 + w // 2, y0 + h // 2, font, (255, 255, 255))


def draw_fixed_legend(draw: ImageDraw.Draw, x0: int, y0: int, total_w: int,
                      legend_h: int, font_small) -> None:
    """Draw all 16 tile types as a fixed 2-row legend."""
    draw.rectangle([(x0, y0), (x0 + total_w, y0 + legend_h)], fill=LEGEND_BG)

    per_col = 8                                   # 8 items per row → 2 rows
    item_w  = total_w // per_col
    row_h   = legend_h // 2

    for idx, (name, color) in enumerate(zip(TILE_NAMES, TILE_COLORS)):
        row = idx // per_col
        col = idx  % per_col
        ix  = x0 + col * item_w + 6
        iy  = y0 + row * row_h + (row_h - SWATCH_H) // 2

        # Colour swatch
        draw.rectangle(
            [(ix, iy), (ix + SWATCH_W, iy + SWATCH_H)],
            fill=color, outline=(100, 100, 110),
        )
        # Name label
        bb = draw.textbbox((0, 0), name, font=font_small)
        th = bb[3] - bb[1]
        draw.text(
            (ix + SWATCH_W + 5, iy + (SWATCH_H - th) // 2),
            name, fill=(200, 200, 210), font=font_small,
        )


# ──────────────────────────────────────────────────────────────────────────────
# Frame builder
# ──────────────────────────────────────────────────────────────────────────────
def make_frame(
    game_frame:  np.ndarray,    # (H, W, 3)
    global_obs:  np.ndarray,    # (16, GH, GW)
    local_obs:   np.ndarray,    # (16, 5, 5)
    action_str:  str,
    reward:      float,
    total:       float,
    step:        int,
    canvas_w:    int,
    canvas_h:    int,
    left_w:      int,
    game_h:      int,
    global_h:    int,
    local_sz:    int,
    right_col_x: int,
    right_col_w: int,
    fonts:       dict,
) -> Image.Image:

    canvas = Image.new("RGB", (canvas_w, canvas_h), BG)
    draw   = ImageDraw.Draw(canvas)

    # ── Left column ──────────────────────────────────────────────────────
    y = 0

    # Game banner + frame
    draw_banner(draw, 0, y, left_w, BANNER_H, "Game View", BANNER_GAME, fonts["banner"])
    y += BANNER_H
    game_img = Image.fromarray(game_frame).resize((left_w, game_h), Image.Resampling.NEAREST)
    canvas.paste(game_img, (0, y))
    y += game_h

    # Thin divider
    draw.rectangle([(0, y), (left_w, y + INNER_DIV_H)], fill=DIVIDER_COL)
    y += INNER_DIV_H

    # Global obs banner + grid
    draw_banner(draw, 0, y, left_w, BANNER_H, "Global Observation", BANNER_GLOB, fonts["banner"])
    y += BANNER_H
    g_img = render_tile_grid(global_obs, CELL_GLOBAL, highlight_center=False)
    g_img = g_img.resize((left_w, global_h), Image.Resampling.NEAREST)
    canvas.paste(g_img, (0, y))
    y += global_h   # y now = top of info+legend area

    # ── Vertical column divider ───────────────────────────────────────────
    draw.rectangle(
        [(left_w, 0), (left_w + COL_DIV_W, y)],
        fill=DIVIDER_COL,
    )

    # ── Right column ─────────────────────────────────────────────────────
    banner_y = 0
    draw_banner(draw, right_col_x, banner_y, right_col_w, BANNER_H,
                "Local Observation", BANNER_LOC, fonts["banner"])

    local_y  = banner_y + BANNER_H
    local_x  = right_col_x + (right_col_w - local_sz) // 2
    l_img    = render_tile_grid(local_obs, CELL_LOCAL, highlight_center=True)
    canvas.paste(l_img, (local_x, local_y))

    # ── Info bar (full width, below left column content) ─────────────────
    info_y = y
    draw.rectangle([(0, info_y), (canvas_w, info_y + INFO_H)], fill=INFO_BG)
    info_txt = (
        f"Action: {action_str:8s}"
        f"  |  Reward: {reward:+.1f}"
        f"  |  Total: {total:.1f}"
        f"  |  Step: {step}"
    )
    bb = draw.textbbox((0, 0), info_txt, font=fonts["info"])
    ih = bb[3] - bb[1]
    draw.text((16, info_y + (INFO_H - ih) // 2), info_txt,
              fill=INFO_FG, font=fonts["info"])

    # ── Fixed legend (full width, below info bar) ─────────────────────────
    legend_y = info_y + INFO_H
    draw_fixed_legend(draw, 0, legend_y, canvas_w, LEGEND_H, fonts["legend"])

    return canvas


# ──────────────────────────────────────────────────────────────────────────────
# Episode runner
# ──────────────────────────────────────────────────────────────────────────────
def run_episode(model, env, max_steps: int, frame_skip: int, fonts: dict,
                canvas_w: int, canvas_h: int, left_w: int, game_h: int,
                global_h: int, local_sz: int, right_col_x: int,
                right_col_w: int) -> list[Image.Image]:
    ACTION_NAMES = ["NIL", "UP", "DOWN", "LEFT", "RIGHT", "USE"]

    obs, _ = env.reset()
    frames: list[Image.Image] = []
    total  = 0.0
    prev_action = 0
    prev_reward = 0.0

    for step in range(max_steps):
        game_frame = env.render()
        action, _  = model.predict(obs, deterministic=True)
        action     = int(action)
        obs, reward, terminated, truncated, _ = env.step(action)
        total += reward

        if step % frame_skip == 0 or terminated or truncated:
            a_str = ACTION_NAMES[action] if action < len(ACTION_NAMES) else str(action)
            img = make_frame(
                game_frame=game_frame,
                global_obs=obs["global"],
                local_obs=obs["local"],
                action_str=a_str,
                reward=reward,
                total=total,
                step=step,
                canvas_w=canvas_w,
                canvas_h=canvas_h,
                left_w=left_w,
                game_h=game_h,
                global_h=global_h,
                local_sz=local_sz,
                right_col_x=right_col_x,
                right_col_w=right_col_w,
                fonts=fonts,
            )
            frames.append(img)

        if terminated or truncated:
            break

    return frames, total


# ──────────────────────────────────────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────────────────────────────────────
def main():
    ap = argparse.ArgumentParser(description="Dual-observation GIF for GVGAI agents")
    ap.add_argument("--game",       default="aliens", choices=["aliens", "zelda", "sokoban"])
    ap.add_argument("--model",      default="dorl",   choices=["dorl", "hdorl"])
    ap.add_argument("--seed",       type=int, default=42)
    ap.add_argument("--level",      type=int, default=0,
                    help="Level to record (0-1 training, 2-4 test)")
    ap.add_argument("--max-steps",  type=int, default=500)
    ap.add_argument("--frame-skip", type=int, default=3,
                    help="Capture every Nth frame (default 3 ≈ 16fps feel at 5fps gif)")
    ap.add_argument("--fps",        type=int, default=8)
    ap.add_argument("--output",     default=None, help="Override output path")
    args = ap.parse_args()

    # ── Load model ──────────────────────────────────────────────────────────
    exp_name   = f"{args.game}_{args.model}_s{args.seed}"
    model_path = PROJECT_ROOT / "experiments" / exp_name / "final_model.zip"
    if not model_path.exists():
        print(f"ERROR: model not found at {model_path}")
        sys.exit(1)
    print(f"Loading {model_path} …")
    model = PPO.load(str(model_path))

    # ── Create env to probe obs shape ───────────────────────────────────────
    from hdorl.envs.dual_obs_wrapper import make_dual_obs_env
    env = make_dual_obs_env(args.game, level=args.level, encoding="tile_vector")
    obs0, _ = env.reset()
    g_shape = obs0["global"].shape   # (16, GH, GW)
    l_shape = obs0["local"].shape    # (16, LH, LW)
    r_shape = env.render().shape     # (H, W, 3)
    print(f"  render {r_shape}  |  global {g_shape}  |  local {l_shape}")

    # ── Layout geometry ─────────────────────────────────────────────────────
    GW, GH   = g_shape[2], g_shape[1]       # global tile cols, rows
    LW_tiles = l_shape[2]                   # local tile cols (= rows, it's square)
    R_W, R_H = r_shape[1], r_shape[0]       # game render pixel width, height

    left_w   = GW * CELL_GLOBAL             # left-column pixel width (= global grid width)
    game_h   = round(left_w * R_H / R_W)   # scale game render to left_w keeping aspect
    global_h = GH * CELL_GLOBAL            # global grid pixel height

    local_sz  = LW_tiles * CELL_LOCAL       # local obs square size
    right_col_w = local_sz + 2 * RIGHT_PAD
    right_col_x = left_w + COL_DIV_W

    left_content_h = BANNER_H + game_h + INNER_DIV_H + BANNER_H + global_h
    canvas_w = right_col_x + right_col_w
    canvas_h = left_content_h + INFO_H + LEGEND_H

    print(f"  Canvas {canvas_w} × {canvas_h}  |  "
          f"left_w={left_w}  game_h={game_h}  global_h={global_h}  "
          f"local_sz={local_sz}")

    # ── Preload fonts ────────────────────────────────────────────────────────
    fonts = {
        "banner": _font(22),
        "info":   _font(18),
        "legend": _font(14),
    }

    # ── Record episode ───────────────────────────────────────────────────────
    print(f"\nRecording {args.game} {args.model} s{args.seed} level {args.level} …")
    frames, score = run_episode(
        model=model, env=env,
        max_steps=args.max_steps,
        frame_skip=args.frame_skip,
        fonts=fonts,
        canvas_w=canvas_w, canvas_h=canvas_h,
        left_w=left_w, game_h=game_h, global_h=global_h,
        local_sz=local_sz, right_col_x=right_col_x, right_col_w=right_col_w,
    )
    env.close()
    print(f"  {len(frames)} frames, score={score:.1f}")

    # ── Save ─────────────────────────────────────────────────────────────────
    viz_dir = PROJECT_ROOT.parent / "visualizations"
    out = (Path(args.output)
           if args.output
           else viz_dir / f"{exp_name}_lvl{args.level}_dual_obs.gif")
    out.parent.mkdir(parents=True, exist_ok=True)

    duration_ms = int(1000 / args.fps)
    frames[0].save(
        out,
        save_all=True,
        append_images=frames[1:],
        duration=duration_ms,
        loop=0,
        optimize=False,
    )
    total_s = len(frames) / args.fps
    print(f"\nSaved: {out}")
    print(f"  {len(frames)} frames  |  {total_s:.1f}s  |  {args.fps} fps  |  {frames[0].size}")


if __name__ == "__main__":
    main()
