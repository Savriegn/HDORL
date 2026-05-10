#!/usr/bin/env python3
"""
Generate a stacked "Training level / Test level" GIF for Aliens (DORL, seed 42).

Top panel    : level 0 (training)  labelled "Training level"
Bottom panel : level 3 (test)      labelled "Test level"

Game renders at native 300x110px, scaled up 3x to 900x330.
When the test episode ends early a GAME OVER overlay is shown rather than
freezing, making the generalisation collapse visually explicit.

Usage (from code/ directory, with venv active):
    python scripts/make_aliens_comparison_gif.py
    python scripts/make_aliens_comparison_gif.py --seed 42 --fps 10 --max-steps 500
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

import hdorl.models.feature_extractor  # noqa: F401  — registers custom extractor
from stable_baselines3 import PPO

EXPERIMENTS_DIR = PROJECT_ROOT / "experiments"
VIZ_DIR = PROJECT_ROOT.parent / "visualizations"

# Native GVGAI Aliens render: 300x110px.  Scale up to keep the landscape aspect.
NATIVE_W   = 300
NATIVE_H   = 110
SCALE       = 3          # → 900 x 330 per game panel
GAME_W      = NATIVE_W * SCALE   # 900
GAME_H      = NATIVE_H * SCALE   # 330
BANNER_H    = 44         # label banner above each panel
SCORE_H     = 38         # score strip below each panel
DIVIDER_H   = 6          # horizontal divider between top and bottom
FONT_LARGE  = 26
FONT_SMALL  = 20

TRAIN_BLUE  = (45,  85,  160)
TEST_RED    = (140, 40,  40)
SCORE_BG    = (22,  22,  22)
SCORE_FG    = (220, 220, 60)
DIVIDER_COL = (70,  70,  80)
OVERLAY_COL = (180, 20,  20, 180)  # RGBA semi-transparent red


# ---------------------------------------------------------------------------
# Environment helpers
# ---------------------------------------------------------------------------

def make_env(game: str, level: int):
    from hdorl.envs.dual_obs_wrapper import make_dual_obs_env
    return make_dual_obs_env(game, level=level, encoding="tile_vector")


# ---------------------------------------------------------------------------
# Frame capture
# ---------------------------------------------------------------------------

def capture_episode(model, env, max_steps: int, frame_skip: int = 1) -> tuple[list[np.ndarray], float, bool]:
    """Run one deterministic episode.
    Returns (rgb_frames, total_reward, ended_naturally).
    frame_skip=N captures every Nth frame to keep the GIF short."""
    obs, _ = env.reset()
    frames: list[np.ndarray] = []
    total = 0.0
    ended = False
    for step in range(max_steps):
        if step % frame_skip == 0:
            frames.append(env.render())
        action, _ = model.predict(obs, deterministic=True)
        obs, reward, terminated, truncated, _ = env.step(int(action))
        total += reward
        if terminated or truncated:
            frames.append(env.render())
            ended = True
            break
    return frames, total, ended


# ---------------------------------------------------------------------------
# Frame composition
# ---------------------------------------------------------------------------

def _font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for candidate in [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
        "/usr/share/fonts/TTF/DejaVuSans-Bold.ttf",
    ]:
        try:
            return ImageFont.truetype(candidate, size)
        except (IOError, OSError):
            pass
    return ImageFont.load_default()


def _centred(draw: ImageDraw.Draw, text: str, cx: int, cy: int, font, fill) -> None:
    bb = draw.textbbox((0, 0), text, font=font)
    w, h = bb[2] - bb[0], bb[3] - bb[1]
    draw.text((cx - w // 2, cy - h // 2), text, fill=fill, font=font)


def build_panel(
    frame: np.ndarray,
    label: str,
    score: float,
    game_over: bool,
) -> Image.Image:
    """Build one stacked panel: banner + game render (scaled) + score strip."""
    banner_col = TRAIN_BLUE if "Training" in label else TEST_RED
    panel_h = BANNER_H + GAME_H + SCORE_H
    panel = Image.new("RGB", (GAME_W, panel_h), (15, 15, 15))
    draw  = ImageDraw.Draw(panel)

    # Banner
    draw.rectangle([(0, 0), (GAME_W, BANNER_H)], fill=banner_col)
    _centred(draw, label, GAME_W // 2, BANNER_H // 2, _font(FONT_LARGE), (255, 255, 255))

    # Game frame — scale to GAME_W x GAME_H preserving the landscape ratio
    game_img = Image.fromarray(frame).resize((GAME_W, GAME_H), Image.Resampling.NEAREST)

    # GAME OVER overlay (RGBA composite)
    if game_over:
        overlay = Image.new("RGBA", (GAME_W, GAME_H), OVERLAY_COL)
        base    = game_img.convert("RGBA")
        game_img = Image.alpha_composite(base, overlay).convert("RGB")
        od = ImageDraw.Draw(game_img)
        _centred(od, "GAME OVER", GAME_W // 2, GAME_H // 2, _font(FONT_LARGE + 10), (255, 255, 255))

    panel.paste(game_img, (0, BANNER_H))

    # Score strip
    score_y = BANNER_H + GAME_H
    draw.rectangle([(0, score_y), (GAME_W, panel_h)], fill=SCORE_BG)
    _centred(draw, f"Score: {score:.1f}", GAME_W // 2, score_y + SCORE_H // 2,
             _font(FONT_SMALL), SCORE_FG)

    return panel


def make_comparison_gif(
    train_frames: list[np.ndarray],
    test_frames:  list[np.ndarray],
    train_score:  float,
    test_score:   float,
    test_ended:   bool,
    output_path:  Path,
    fps:          int,
):
    n_train = len(train_frames)
    n_test  = len(test_frames)
    n       = max(n_train, n_test)

    # Pad shorter sequence by holding its last frame
    train_pad = train_frames + [train_frames[-1]] * (n - n_train)
    test_pad  = test_frames  + [test_frames[-1]]  * (n - n_test)

    # Running score: spread total uniformly across frames captured
    t_per = train_score / max(n_train, 1)
    s_per = test_score  / max(n_test,  1)

    panel_h  = BANNER_H + GAME_H + SCORE_H
    canvas_h = panel_h * 2 + DIVIDER_H

    images: list[Image.Image] = []
    for i, (tf, sf) in enumerate(zip(train_pad, test_pad)):
        t_score = t_per * min(i + 1, n_train)
        s_score = s_per * min(i + 1, n_test)
        game_over_now = test_ended and (i >= n_test)

        top = build_panel(tf, "Training level", t_score, game_over=False)
        bot = build_panel(sf, "Test level",     s_score, game_over=game_over_now)

        canvas = Image.new("RGB", (GAME_W, canvas_h), DIVIDER_COL)
        canvas.paste(top, (0, 0))
        canvas.paste(bot, (0, panel_h + DIVIDER_H))
        images.append(canvas)

    duration_ms = int(1000 / fps)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    images[0].save(
        output_path,
        save_all=True,
        append_images=images[1:],
        duration=duration_ms,
        loop=0,
        optimize=False,
    )
    gap_pct = 100 * (train_score - test_score) / max(abs(train_score), 1e-6)
    print(f"\nSaved: {output_path}")
    print(f"  Frames : {len(images)}  |  Size : {images[0].size}  |  FPS : {fps}")
    print(f"  Training score : {train_score:.1f}  |  Test score : {test_score:.1f}  |  Gap : {gap_pct:.1f}%")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser(description="Training-vs-test comparison GIF for Aliens")
    ap.add_argument("--game",       default="aliens", choices=["aliens", "zelda", "sokoban"])
    ap.add_argument("--model",      default="dorl",   choices=["dorl", "hdorl"])
    ap.add_argument("--seed",       type=int, default=42)
    ap.add_argument("--train-level",type=int, default=0, help="Training level index (default 0)")
    ap.add_argument("--test-level", type=int, default=3, help="Test level index (default 3 — worst)")
    ap.add_argument("--max-steps",  type=int, default=500)
    ap.add_argument("--frame-skip", type=int, default=4, help="Capture every Nth frame (default 4)")
    ap.add_argument("--fps",        type=int, default=10)
    ap.add_argument("--output",     default=None, help="Override output path")
    args = ap.parse_args()

    exp_name   = f"{args.game}_{args.model}_s{args.seed}"
    model_path = EXPERIMENTS_DIR / exp_name / "final_model.zip"

    if not model_path.exists():
        print(f"ERROR: model not found at {model_path}")
        sys.exit(1)

    print(f"Loading {model_path} …")
    model = PPO.load(str(model_path))

    print(f"\nRecording training level (level {args.train_level}) …")
    env_train = make_env(args.game, args.train_level)
    train_frames, train_score, _ = capture_episode(model, env_train, args.max_steps, args.frame_skip)
    env_train.close()
    print(f"  {len(train_frames)} frames, score={train_score:.1f}")

    print(f"\nRecording test level (level {args.test_level}) …")
    env_test = make_env(args.game, args.test_level)
    test_frames, test_score, test_ended = capture_episode(model, env_test, args.max_steps, args.frame_skip)
    env_test.close()
    print(f"  {len(test_frames)} frames, score={test_score:.1f}, ended_naturally={test_ended}")

    out = Path(args.output) if args.output else VIZ_DIR / f"{exp_name}_train_vs_test.gif"

    make_comparison_gif(
        train_frames=train_frames,
        test_frames=test_frames,
        train_score=train_score,
        test_score=test_score,
        test_ended=test_ended,
        output_path=out,
        fps=args.fps,
    )


if __name__ == "__main__":
    main()
