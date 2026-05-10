#!/usr/bin/env python3
"""
Save high-resolution PNG stills of the dual-observation layout for thesis figures.

Captures frames at specified step indices and saves each as a PNG.
Run from the code/ directory with venv active.

Usage:
    python scripts/make_dual_obs_stills.py --game aliens --model dorl --seed 42 --level 0
    python scripts/make_dual_obs_stills.py --game aliens --model dorl --seed 42 --level 0 --steps 50 120 200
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
from PIL import Image

import hdorl.models.feature_extractor  # noqa: F401
from stable_baselines3 import PPO

# Reuse all layout / rendering code from make_dual_obs_gif
from make_dual_obs_gif import (
    CELL_GLOBAL, CELL_LOCAL, BANNER_H, INNER_DIV_H,
    COL_DIV_W, INFO_H, LEGEND_H, RIGHT_PAD,
    _font, make_frame,
)


def main():
    ap = argparse.ArgumentParser(description="Save dual-obs PNG stills for thesis figures")
    ap.add_argument("--game",    default="aliens", choices=["aliens", "zelda", "sokoban"])
    ap.add_argument("--model",   default="dorl",   choices=["dorl", "hdorl"])
    ap.add_argument("--seed",    type=int, default=42)
    ap.add_argument("--level",   type=int, default=0)
    ap.add_argument("--steps",   type=int, nargs="+", default=None,
                    help="Step indices to save (default: auto-pick 3 evenly spaced)")
    ap.add_argument("--max-steps", type=int, default=500)
    ap.add_argument("--output",  default=None, help="Override output directory")
    args = ap.parse_args()

    # ── Load model ────────────────────────────────────────────────────────
    exp_name   = f"{args.game}_{args.model}_s{args.seed}"
    model_path = PROJECT_ROOT / "experiments" / exp_name / "final_model.zip"
    if not model_path.exists():
        print(f"ERROR: model not found at {model_path}")
        sys.exit(1)
    print(f"Loading {model_path} …")
    model = PPO.load(str(model_path))

    # ── Create env ────────────────────────────────────────────────────────
    from hdorl.envs.dual_obs_wrapper import make_dual_obs_env
    env = make_dual_obs_env(args.game, level=args.level, encoding="tile_vector")
    obs0, _ = env.reset()
    g_shape = obs0["global"].shape
    l_shape = obs0["local"].shape
    r_shape = env.render().shape
    print(f"  render {r_shape}  |  global {g_shape}  |  local {l_shape}")

    # ── Layout geometry (identical to make_dual_obs_gif) ──────────────────
    GW, GH  = g_shape[2], g_shape[1]
    R_W, R_H = r_shape[1], r_shape[0]
    left_w   = GW * CELL_GLOBAL
    game_h   = round(left_w * R_H / R_W)
    global_h = GH * CELL_GLOBAL
    local_sz  = l_shape[2] * CELL_LOCAL
    right_col_w = local_sz + 2 * RIGHT_PAD
    right_col_x = left_w + COL_DIV_W
    left_content_h = BANNER_H + game_h + INNER_DIV_H + BANNER_H + global_h
    canvas_w = right_col_x + right_col_w
    canvas_h = left_content_h + INFO_H + LEGEND_H

    fonts = {"banner": _font(22), "info": _font(18), "legend": _font(14)}

    # ── Run episode, collect all frames ───────────────────────────────────
    ACTION_NAMES = ["NIL", "UP", "DOWN", "LEFT", "RIGHT", "USE"]
    obs, _ = env.reset()
    all_frames: list[dict] = []
    total = 0.0

    for step in range(args.max_steps):
        game_frame = env.render()
        action, _  = model.predict(obs, deterministic=True)
        action     = int(action)
        obs, reward, terminated, truncated, _ = env.step(action)
        total += reward
        all_frames.append({
            "game": game_frame,
            "global": obs["global"].copy(),
            "local":  obs["local"].copy(),
            "action": ACTION_NAMES[action] if action < len(ACTION_NAMES) else str(action),
            "reward": reward,
            "total":  total,
            "step":   step,
        })
        if terminated or truncated:
            break

    env.close()
    n_steps = len(all_frames)
    print(f"  Episode complete: {n_steps} steps, score={total:.1f}")

    # ── Choose which steps to save ────────────────────────────────────────
    if args.steps:
        chosen = [min(s, n_steps - 1) for s in args.steps]
    else:
        # Auto: pick 3 evenly spaced steps, skipping first 10% (boring start)
        start = max(0, n_steps // 10)
        chosen = [
            start,
            start + (n_steps - start) // 3,
            start + 2 * (n_steps - start) // 3,
        ]
    print(f"  Saving stills at steps: {chosen}")

    # ── Render and save ───────────────────────────────────────────────────
    out_dir = Path(args.output) if args.output else PROJECT_ROOT.parent / "visualizations"
    out_dir.mkdir(parents=True, exist_ok=True)

    saved = []
    for step_idx in chosen:
        f = all_frames[step_idx]
        img = make_frame(
            game_frame=f["game"],
            global_obs=f["global"],
            local_obs=f["local"],
            action_str=f["action"],
            reward=f["reward"],
            total=f["total"],
            step=f["step"],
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
        out_path = out_dir / f"{exp_name}_lvl{args.level}_step{f['step']:04d}.png"
        img.save(out_path, format="PNG")
        saved.append(out_path)
        print(f"  Saved: {out_path}  ({img.size[0]}×{img.size[1]}px)")

    print(f"\nDone. {len(saved)} stills saved to {out_dir}")


if __name__ == "__main__":
    main()
