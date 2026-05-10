#!/usr/bin/env python3
"""
Generate a GIF of a trained Phase 2 HDORL/DORL agent.

Usage:
    python scripts/make_gif.py --game doorkey --model hdorl --variant rewdoor_deep --seed 42
    python scripts/make_gif.py --game doorkey --model dorl  --variant rewdoor_deep --seed 42
    python scripts/make_gif.py --game doorkey --model hdorl --variant rewdoor_deep --seed 42 --size 32x32
"""
from __future__ import annotations

import argparse
import os
import sys
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np
from PIL import Image

import hdorl.models.feature_extractor  # noqa: F401  — registers custom extractor
from stable_baselines3 import PPO

EXPERIMENTS_DIR = Path(__file__).parent.parent / "experiments"
VIZ_DIR = Path(__file__).parent.parent.parent / "visualizations"

ENV_IDS = {
    "doorkey": {
        "16x16": "MiniGrid-DoorKey-16x16-v0",
        "32x32": "MiniGrid-DoorKey-32x32-v0",
    },
    "obstacles": {
        "6x6": "MiniGrid-Dynamic-Obstacles-6x6-v0",
        "8x8": "MiniGrid-Dynamic-Obstacles-8x8-v0",
    },
    "multiroom": {
        "N6": "MiniGrid-MultiRoom-N6-v0",
        "N10": "MiniGrid-MultiRoom-N10-v0",
    },
}

DEFAULT_SIZE = {
    "doorkey": "16x16",
    "obstacles": "6x6",
    "multiroom": "N6",
}


def make_env(game: str, size: str | None):
    import gymnasium as gym
    from minigrid.wrappers import RGBImgObsWrapper
    from hdorl.envs.minigrid_dual_obs_wrapper import MiniGridDualObsWrapper

    size = size or DEFAULT_SIZE[game]
    env_id = ENV_IDS[game][size]
    base = gym.make(env_id, render_mode="rgb_array")
    # Wrap to produce dict obs expected by the trained model
    env = MiniGridDualObsWrapper(base)
    return env


def run_episodes(model, env, n_episodes: int, max_steps: int):
    frames = []
    for ep in range(n_episodes):
        obs, _ = env.reset()
        total = 0.0
        for _ in range(max_steps):
            frame = env.render()
            frames.append(frame)
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, terminated, truncated, _ = env.step(int(action))
            total += reward
            if terminated or truncated:
                frames.append(env.render())  # capture final state
                break
        print(f"  Episode {ep+1}: reward={total:.2f}, frames so far={len(frames)}")
    return frames


def save_gif(frames, path: Path, fps: int, size: tuple[int, int] | None):
    images = []
    for f in frames:
        img = Image.fromarray(f)
        if size:
            img = img.resize(size, Image.Resampling.LANCZOS)
        images.append(img)
    duration_ms = int(1000 / fps)
    images[0].save(
        path,
        save_all=True,
        append_images=images[1:],
        duration=duration_ms,
        loop=0,
        optimize=False,
    )
    print(f"Saved: {path}  ({len(images)} frames @ {fps} fps, size {images[0].size})")


def main():
    ap = argparse.ArgumentParser(description="Generate a GIF of a trained Phase 2 agent")
    ap.add_argument("--game", default="doorkey", choices=["doorkey", "obstacles", "multiroom"])
    ap.add_argument("--model", default="hdorl", choices=["dorl", "hdorl"])
    ap.add_argument("--variant", default="rewdoor_deep",
                    help="Experiment variant suffix, e.g. rewdoor_deep (default) or '' for baseline")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--size", default=None,
                    help="Environment size override, e.g. 32x32 for novel-size DoorKey")
    ap.add_argument("--episodes", type=int, default=3)
    ap.add_argument("--max-steps", type=int, default=500)
    ap.add_argument("--fps", type=int, default=8,
                    help="Frames per second in output GIF (default 8, lower = easier to follow)")
    ap.add_argument("--output-size", default="480",
                    help="Output pixel size (square, default 480). Use 'native' to skip resize.")
    ap.add_argument("--output", default=None, help="Override output file path")
    args = ap.parse_args()

    # Build experiment name
    if args.variant:
        exp_name = f"{args.game}_{args.model}_{args.variant}_s{args.seed}"
    else:
        exp_name = f"{args.game}_{args.model}_s{args.seed}"

    model_path = EXPERIMENTS_DIR / exp_name / "final_model.zip"
    if not model_path.exists():
        print(f"ERROR: model not found at {model_path}")
        sys.exit(1)

    print(f"Loading model: {model_path}")
    model = PPO.load(str(model_path))

    print(f"Making environment: game={args.game}, size={args.size or DEFAULT_SIZE[args.game]}")
    env = make_env(args.game, args.size)

    print(f"Running {args.episodes} episode(s), max {args.max_steps} steps each …")
    frames = run_episodes(model, env, args.episodes, args.max_steps)
    env.close()

    # Output path
    VIZ_DIR.mkdir(parents=True, exist_ok=True)
    size_tag = args.size or DEFAULT_SIZE[args.game]
    out_path = Path(args.output) if args.output else VIZ_DIR / f"{exp_name}_{size_tag}.gif"

    # Resize
    if args.output_size == "native":
        resize_to = None
    else:
        px = int(args.output_size)
        resize_to = (px, px)

    save_gif(frames, out_path, args.fps, resize_to)


if __name__ == "__main__":
    main()
