#!/usr/bin/env python3
"""
Visualization Script for Phase 2 (MiniGrid) HDORL/DORL Agents

Creates gameplay GIFs of trained agents in MiniGrid environments,
mirroring the GVGAI visualize.py for Phase 1.

Supports side-by-side views showing the game RGB render, global observation
grid, and local observation grid.

Usage:
    python scripts/visualize_minigrid.py --game doorkey --model hdorl --seed 42
    python scripts/visualize_minigrid.py --game obstacles --model dorl --seed 123 --episodes 1
    python scripts/visualize_minigrid.py --game multiroom --compare --episodes 1
    python scripts/visualize_minigrid.py --game doorkey --model hdorl --seed 42 --simple
"""

import argparse
import sys
import os
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from datetime import datetime
from typing import List, Tuple
import warnings

warnings.filterwarnings("ignore", message="Gym has been unmaintained")
warnings.filterwarnings("ignore", category=DeprecationWarning)
warnings.filterwarnings("ignore", category=UserWarning, module="gym")

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

GAMES = {
    "obstacles": {
        "env_id": "MiniGrid-Dynamic-Obstacles-6x6-v0",
        "reward_type": "dense",
        "max_steps": 200,
    },
    "doorkey": {
        "env_id": "MiniGrid-DoorKey-16x16-v0",
        "reward_type": "periodic",
        "max_steps": 500,
    },
    "multiroom": {
        "env_id": "MiniGrid-MultiRoom-N6-v0",
        "reward_type": "sparse",
        "max_steps": 400,
    },
}

SEEDS = [42, 123, 456, 789, 1000, 2024, 2025, 2026, 3141, 9999]

# MiniGrid action names (from minigrid.core.constants.Actions)
ACTION_NAMES = ["LEFT", "RIGHT", "FWD", "PICKUP", "DROP", "TOGGLE", "DONE"]

# Object-type colors for rendering one-hot observations (indices 0-10)
OBJ_COLORS = {
    0: (40, 40, 50),     # unseen
    1: (200, 200, 200),  # empty
    2: (100, 100, 100),  # wall
    3: (180, 180, 160),  # floor
    4: (65, 105, 225),   # door
    5: (255, 215, 0),    # key
    6: (220, 40, 40),    # ball
    7: (160, 80, 200),   # box
    8: (50, 205, 50),    # goal
    9: (255, 100, 30),   # lava
    10: (0, 200, 255),   # agent
}

OBJ_NAMES = [
    "Unseen", "Empty", "Wall", "Floor", "Door",
    "Key", "Ball", "Box", "Goal", "Lava", "Agent",
]

NUM_OBJECT_TYPES = 11
NUM_COLORS = 6
NUM_STATES = 3
NUM_ONE_HOT = NUM_OBJECT_TYPES + NUM_COLORS + NUM_STATES  # 20


# ---------------------------------------------------------------------------
# Rendering helpers
# ---------------------------------------------------------------------------

def render_one_hot_grid(
    obs: np.ndarray,
    target_size: int,
    highlight_center: bool = False,
) -> Image.Image:
    """Render a 20-channel one-hot MiniGrid observation as a colour grid.

    We decode the object-type channels (0-10) to pick the cell colour,
    then overlay colour/state info via tinting.

    Args:
        obs: (20, H, W) float32 one-hot observation.
        target_size: Target image dimension in pixels (square).
        highlight_center: If True, draw a white border on the centre cell
                          (useful for the local/ego-centric view).
    """
    # Decode object type from first 11 channels
    obj_types = np.argmax(obs[:NUM_OBJECT_TYPES], axis=0)  # (H, W)
    h, w = obj_types.shape

    cell_size = max(2, (target_size - 1) // max(h, w))
    img_w = w * cell_size + 1
    img_h = h * cell_size + 1

    img = Image.new("RGB", (img_w, img_h), (30, 30, 30))
    draw = ImageDraw.Draw(img)

    for r in range(h):
        for c in range(w):
            color = OBJ_COLORS.get(int(obj_types[r, c]), (128, 128, 128))
            x0 = c * cell_size + 1
            y0 = r * cell_size + 1
            x1 = x0 + cell_size - 1
            y1 = y0 + cell_size - 1
            draw.rectangle([x0, y0, x1, y1], fill=color)

    # Grid lines
    grid_color = (60, 60, 70)
    for r in range(h + 1):
        y = r * cell_size
        draw.line([(0, y), (img_w, y)], fill=grid_color)
    for c in range(w + 1):
        x = c * cell_size
        draw.line([(x, 0), (x, img_h)], fill=grid_color)

    if highlight_center:
        cr, cc = h // 2, w // 2
        x0 = cc * cell_size
        y0 = cr * cell_size
        x1 = x0 + cell_size
        y1 = y0 + cell_size
        for offset in range(2):
            draw.rectangle(
                [x0 + offset, y0 + offset, x1 - offset, y1 - offset],
                outline=(255, 255, 255),
            )

    img = img.resize((target_size, target_size), Image.Resampling.NEAREST)
    return img


def get_active_objects(
    global_obs: np.ndarray, local_obs: np.ndarray,
) -> List[Tuple[str, Tuple[int, int, int]]]:
    """Return legend entries for object types present in the observations."""
    global_types = set(np.unique(np.argmax(global_obs[:NUM_OBJECT_TYPES], axis=0)).tolist())
    local_types = set(np.unique(np.argmax(local_obs[:NUM_OBJECT_TYPES], axis=0)).tolist())
    active = sorted(global_types | local_types)
    # Skip unseen (0) and empty (1) to keep legend concise
    return [
        (OBJ_NAMES[t], OBJ_COLORS[t])
        for t in active
        if t > 1 and t < len(OBJ_NAMES)
    ]


def create_dual_obs_frame(
    game_frame: np.ndarray,
    global_obs: np.ndarray,
    local_obs: np.ndarray,
    action: int,
    reward: float,
    total_reward: float,
    step: int,
) -> np.ndarray:
    """Create a composite frame: Game | Global Obs | Local Obs + info bar."""
    game_height = 280
    obs_size = 200
    label_height = 22
    panel_height = 28
    obs_area_height = game_height - label_height
    total_height = game_height + panel_height

    # Scale game frame
    game_img = Image.fromarray(game_frame)
    scale = game_height / game_frame.shape[0]
    game_width = int(game_frame.shape[1] * scale)
    game_img = game_img.resize((game_width, game_height), Image.Resampling.NEAREST)

    # Render obs grids
    global_img = render_one_hot_grid(global_obs, obs_area_height)
    gh, gw = global_obs.shape[1], global_obs.shape[2]
    aspect = gw / gh
    global_display_w = min(int(obs_area_height * aspect), obs_size * 2)
    global_img = global_img.resize(
        (global_display_w, obs_area_height), Image.Resampling.NEAREST,
    )

    local_img = render_one_hot_grid(local_obs, obs_area_height, highlight_center=True)
    local_display_w = obs_area_height

    gap = 8
    total_width = game_width + gap + global_display_w + gap + local_display_w + gap

    composite = Image.new("RGB", (total_width, total_height), (30, 30, 30))
    draw = ImageDraw.Draw(composite)

    try:
        font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf", 13)
        small_font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf", 11)
        title_font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf", 12)
    except Exception:
        font = ImageFont.load_default()
        small_font = font
        title_font = font

    # Paste panels
    composite.paste(game_img, (0, 0))

    global_x = game_width + gap
    draw.text((global_x, 3), "Global Obs", fill=(180, 200, 255), font=title_font)
    composite.paste(global_img, (global_x, label_height))

    local_x = global_x + global_display_w + gap
    draw.text((local_x, 3), "Local Obs", fill=(255, 200, 180), font=title_font)
    composite.paste(local_img, (local_x, label_height))

    # Action name
    action_str = ACTION_NAMES[action] if action < len(ACTION_NAMES) else str(action)

    # Info bar
    info_y = game_height + 6
    info_text = (
        f"Action: {action_str:7s}| Reward: {reward:+.2f} "
        f"| Total: {total_reward:.2f} | Step: {step}"
    )
    draw.text((8, info_y), info_text, fill=(255, 255, 255), font=font)

    # Legend
    legend_items = get_active_objects(global_obs, local_obs)
    if legend_items:
        lx = total_width - 10
        for name, color in reversed(legend_items):
            text_w = draw.textlength(name, font=small_font)
            lx_start = lx - text_w - 16
            draw.rectangle(
                [int(lx_start), info_y + 1, int(lx_start) + 10, info_y + 11],
                fill=color, outline=(100, 100, 100),
            )
            draw.text((lx_start + 13, info_y), name, fill=(180, 180, 180), font=small_font)
            lx = lx_start - 8

    return np.array(composite)


def save_frames_as_gif(
    frames: List[np.ndarray],
    output_path: str,
    duration: int = 100,
):
    """Save list of RGB frames as an animated GIF."""
    images = [Image.fromarray(f) for f in frames]
    images[0].save(
        output_path,
        save_all=True,
        append_images=images[1:],
        duration=duration,
        loop=0,
    )
    print(f"Saved GIF: {output_path}")


# ---------------------------------------------------------------------------
# Environment construction (with render_mode)
# ---------------------------------------------------------------------------

def make_render_env(game: str):
    """Create a MiniGrid dual-obs env that also supports rgb_array rendering."""
    import gymnasium as gym
    import minigrid  # noqa: F401

    config = GAMES[game]
    env = gym.make(config["env_id"], render_mode="rgb_array")

    reward_type = config["reward_type"]
    if reward_type == "dense":
        from hdorl.envs.reward_wrappers import DenseRewardWrapper
        env = DenseRewardWrapper(env)
    elif reward_type == "periodic":
        from hdorl.envs.reward_wrappers import PeriodicRewardWrapper
        env = PeriodicRewardWrapper(env)

    from hdorl.envs.minigrid_dual_obs_wrapper import MiniGridDualObsWrapper
    env = MiniGridDualObsWrapper(env)

    return env


# ---------------------------------------------------------------------------
# Main visualization
# ---------------------------------------------------------------------------

def run_visualization(
    game: str,
    model_type: str,
    seed: int,
    n_episodes: int = 3,
    max_steps: int = 0,
    output_dir: str = "visualizations",
    show_dual_obs: bool = True,
    exp_name: str = "",
):
    from stable_baselines3 import PPO
    import hdorl.models.feature_extractor  # noqa: F401

    if not exp_name:
        exp_name = f"{game}_{model_type}_s{seed}"
    model_path = project_root / "experiments" / exp_name / "final_model.zip"

    if not model_path.exists():
        print(f"Error: Model not found at {model_path}")
        return None

    print(f"Loading model: {model_path}")
    model = PPO.load(str(model_path))

    env = make_render_env(game)

    if max_steps <= 0:
        max_steps = GAMES[game]["max_steps"]

    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    all_frames = []
    episode_rewards = []

    for ep in range(n_episodes):
        print(f"\nEpisode {ep + 1}/{n_episodes}")

        obs, _ = env.reset()
        frames = []
        total_reward = 0.0
        step = 0

        while step < max_steps:
            # Render BEFORE step (current state)
            game_frame = env.render()

            action, _ = model.predict(obs, deterministic=True)
            obs, reward, terminated, truncated, info = env.step(action)
            total_reward += reward

            if show_dual_obs:
                frame = create_dual_obs_frame(
                    game_frame=game_frame,
                    global_obs=obs["global"],
                    local_obs=obs["local"],
                    action=int(action),
                    reward=reward,
                    total_reward=total_reward,
                    step=step,
                )
            else:
                img = Image.fromarray(game_frame)
                scale = 3
                img = img.resize(
                    (game_frame.shape[1] * scale, game_frame.shape[0] * scale),
                    Image.Resampling.NEAREST,
                )
                frame = np.array(img)

            frames.append(frame)
            step += 1

            if terminated or truncated:
                break

        episode_rewards.append(total_reward)
        all_frames.extend(frames)

        success = info.get("is_success", False)
        print(f"  Steps: {step}, Reward: {total_reward:.2f}, Success: {success}")

    env.close()

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_file = output_path / f"{exp_name}_{timestamp}.gif"
    save_frames_as_gif(all_frames, str(output_file), duration=100)

    print(f"\n=== Visualization Summary ===")
    print(f"Model: {model_type.upper()}")
    print(f"Game: {game}")
    print(f"Episodes: {n_episodes}")
    print(f"Avg Reward: {np.mean(episode_rewards):.2f} ± {np.std(episode_rewards):.2f}")
    print(f"Output: {output_file}")

    return {"output_file": str(output_file), "episode_rewards": episode_rewards}


def compare_models(game: str, seed: int, n_episodes: int = 1, output_dir: str = "visualizations"):
    """Generate GIFs for both DORL and HDORL on the same game/seed."""
    for model_type in ["dorl", "hdorl"]:
        print(f"\n{'=' * 50}")
        print(f"Visualizing {model_type.upper()} seed {seed}")
        print("=" * 50)
        run_visualization(
            game=game, model_type=model_type, seed=seed,
            n_episodes=n_episodes, output_dir=output_dir,
        )


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Visualize trained HDORL/DORL agents in MiniGrid environments",
    )
    parser.add_argument(
        "--game", "-g", type=str, default="doorkey",
        choices=list(GAMES.keys()),
        help="MiniGrid game to visualize",
    )
    parser.add_argument(
        "--model", "-m", type=str, default="hdorl",
        choices=["dorl", "hdorl"],
        help="Model type",
    )
    parser.add_argument(
        "--seed", "-s", type=int, default=42,
        help="Seed used during training",
    )
    parser.add_argument(
        "--episodes", "-e", type=int, default=3,
        help="Number of episodes to record",
    )
    parser.add_argument(
        "--max-steps", type=int, default=0,
        help="Max steps per episode (0 = use game default)",
    )
    parser.add_argument(
        "--output-dir", "-o", type=str, default="visualizations",
        help="Output directory",
    )
    parser.add_argument(
        "--simple", action="store_true",
        help="Simple view (game only, no dual obs panel)",
    )
    parser.add_argument(
        "--compare", action="store_true",
        help="Compare DORL vs HDORL (ignores --model)",
    )
    parser.add_argument(
        "--exp-name", type=str, default="",
        help="Full experiment name (overrides --game/--model/--seed, e.g. doorkey_hdorl_rewdoor_deep_s123)",
    )

    args = parser.parse_args()

    show_dual_obs = not args.simple

    if args.compare:
        compare_models(
            game=args.game, seed=args.seed,
            n_episodes=args.episodes, output_dir=args.output_dir,
        )
    else:
        run_visualization(
            game=args.game, model_type=args.model, seed=args.seed,
            n_episodes=args.episodes, max_steps=args.max_steps,
            output_dir=args.output_dir, show_dual_obs=show_dual_obs,
            exp_name=args.exp_name,
        )


if __name__ == "__main__":
    main()
