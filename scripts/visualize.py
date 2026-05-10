#!/usr/bin/env python3
"""
Visualization Script for HDORL Thesis

Creates gameplay recordings of trained agents for thesis defense presentation.
Supports side-by-side views showing game, global observation, and local observation.

Usage:
    python scripts/visualize.py --game aliens --model hdorl --seed 42 --episodes 3
    python scripts/visualize.py --game zelda --model dorl --seed 123 --output-dir viz_output
    python scripts/visualize.py --game aliens --model hdorl --seed 42 --show-dual-obs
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
from typing import List, Optional, Tuple, Dict
import warnings

# Suppress gym deprecation warning
warnings.filterwarnings("ignore", message="Gym has been unmaintained")


def load_model(model_path: str, model_type: str):
    """Load a trained model from path."""
    from stable_baselines3 import PPO
    # Ensure custom feature extractors are importable
    import hdorl.models.feature_extractor  # noqa: F401
    
    model = PPO.load(model_path)
    return model


def render_tile_grid(
    tile_obs: np.ndarray,
    target_size: int,
    label: str = "",
    highlight_center: bool = False,
) -> Image.Image:
    """
    Render a tile-vector observation as a clean grid image with lines and legend.
    
    Args:
        tile_obs: One-hot encoded tiles (16, H, W)
        target_size: Target image size in pixels (square)
        label: Optional label for the panel 
        highlight_center: If True, highlight the center cell (avatar in local obs)
    """
    # Tile type colors
    colors = np.array([
        [20, 20, 30],      # 0: Empty/background
        [139, 90, 43],     # 1: Wall
        [50, 205, 50],     # 2: Avatar/Player
        [220, 40, 40],     # 3: Enemy
        [255, 215, 0],     # 4: Goal/Key
        [65, 105, 225],    # 5: Door
        [255, 100, 255],   # 6: Projectile
        [128, 128, 128],   # 7: Platform/floor
        [34, 139, 34],     # 8: Resource
        [255, 165, 0],     # 9: NPC/collectible
        [64, 224, 208],    # 10: Water
        [148, 0, 211],     # 11: Portal
        [255, 182, 193],   # 12: Special
        [192, 192, 192],   # 13: Neutral
        [255, 255, 0],     # 14: Treasure
        [255, 255, 255],   # 15: Other
    ], dtype=np.uint8)
    
    tile_types = np.argmax(tile_obs, axis=0)  # (H, W)
    h, w = tile_types.shape
    
    # Calculate cell size to fit the target with grid lines
    # Leave 1px for each grid line
    cell_size = max(2, (target_size - 1) // max(h, w))
    img_w = w * cell_size + 1
    img_h = h * cell_size + 1
    
    # Create image
    img = Image.new("RGB", (img_w, img_h), (40, 40, 50))
    draw = ImageDraw.Draw(img)
    
    # Draw each cell
    for r in range(h):
        for c in range(w):
            tile_type = tile_types[r, c]
            color = tuple(colors[tile_type])
            x0 = c * cell_size + 1
            y0 = r * cell_size + 1
            x1 = x0 + cell_size - 1
            y1 = y0 + cell_size - 1
            draw.rectangle([x0, y0, x1, y1], fill=color)
    
    # Draw grid lines
    grid_color = (60, 60, 70)
    for r in range(h + 1):
        y = r * cell_size
        draw.line([(0, y), (img_w, y)], fill=grid_color)
    for c in range(w + 1):
        x = c * cell_size
        draw.line([(x, 0), (x, img_h)], fill=grid_color)
    
    # Highlight center cell for local obs (avatar position)
    if highlight_center:
        cr, cc = h // 2, w // 2
        x0 = cc * cell_size
        y0 = cr * cell_size
        x1 = x0 + cell_size
        y1 = y0 + cell_size
        # Draw bright border around center cell
        for offset in range(2):
            draw.rectangle(
                [x0 + offset, y0 + offset, x1 - offset, y1 - offset],
                outline=(255, 255, 255),
            )
    
    # Resize to target using NEAREST to keep sharp pixels
    img = img.resize((target_size, target_size), Image.Resampling.NEAREST)
    
    return img


def create_dual_obs_frame(
    game_frame: np.ndarray,
    global_obs: np.ndarray,
    local_obs: np.ndarray,
    action: int,
    reward: float,
    total_reward: float,
    step: int,
    action_names: List[str] = None,
) -> np.ndarray:
    """
    Create a side-by-side frame showing game, global obs, and local obs.
    
    Layout:
    +------------------------+------------------+------------------+
    |       Game View        |   Global Obs     |    Local Obs     |
    |      (scaled)          |   (with grid)    |   (with grid)    |
    +------------------------+------------------+------------------+
    |           Action: LEFT | Reward: +1.0 | Total: 15.0 | Step: 42
    +------------------------------------------------------------------+
    """
    # Target dimensions
    game_height = 240
    obs_size = 180
    label_height = 22
    panel_height = 28
    obs_area_height = game_height - label_height
    total_height = game_height + panel_height
    
    # Scale game frame
    game_img = Image.fromarray(game_frame)
    game_aspect = game_frame.shape[1] / game_frame.shape[0]
    game_width = int(game_height * game_aspect)
    game_img = game_img.resize((game_width, game_height), Image.Resampling.LANCZOS)
    
    # Render observation grids
    if global_obs.ndim == 3 and global_obs.shape[0] == 16:
        global_img = render_tile_grid(global_obs, obs_area_height, highlight_center=False)
        # Global obs is usually wider than tall — adjust aspect
        gh, gw = global_obs.shape[1], global_obs.shape[2]
        aspect = gw / gh
        global_display_w = min(int(obs_area_height * aspect), obs_size * 2)
        global_img = global_img.resize(
            (global_display_w, obs_area_height), Image.Resampling.NEAREST
        )
    else:
        global_img = Image.fromarray(global_obs.astype(np.uint8))
        global_display_w = obs_size
        global_img = global_img.resize(
            (global_display_w, obs_area_height), Image.Resampling.NEAREST
        )
    
    if local_obs.ndim == 3 and local_obs.shape[0] == 16:
        local_img = render_tile_grid(local_obs, obs_area_height, highlight_center=True)
    else:
        local_img = Image.fromarray(local_obs.astype(np.uint8))
        local_img = local_img.resize(
            (obs_area_height, obs_area_height), Image.Resampling.NEAREST
        )
    local_display_w = obs_area_height  # square
    
    # Calculate total width
    gap = 8
    total_width = game_width + gap + global_display_w + gap + local_display_w + gap
    
    # Create composite image
    composite = Image.new("RGB", (total_width, total_height), (30, 30, 30))
    draw = ImageDraw.Draw(composite)
    
    # Try to use a nicer font
    try:
        font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf", 13)
        small_font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf", 11)
        title_font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf", 12)
    except Exception:
        font = ImageFont.load_default()
        small_font = font
        title_font = font
    
    # Paste game frame
    composite.paste(game_img, (0, 0))
    
    # Global obs panel
    global_x = game_width + gap
    draw.text((global_x, 3), "Global Obs", fill=(180, 200, 255), font=title_font)
    composite.paste(global_img, (global_x, label_height))
    
    # Local obs panel
    local_x = global_x + global_display_w + gap
    draw.text((local_x, 3), "Local Obs", fill=(255, 200, 180), font=title_font)
    composite.paste(local_img, (local_x, label_height))
    
    # Action name
    if action_names and action < len(action_names):
        action_str = action_names[action]
    else:
        action_str = str(action)
    
    # Info bar at bottom
    info_y = game_height + 6
    info_text = f"Action: {action_str:8s}| Reward: {reward:+.1f} | Total: {total_reward:.1f} | Step: {step}"
    draw.text((8, info_y), info_text, fill=(255, 255, 255), font=font)
    
    # Draw legend in bottom-right corner
    legend_items = _get_active_tile_types(global_obs, local_obs)
    if legend_items:
        lx = total_width - 10
        for name, color in reversed(legend_items):
            text_w = draw.textlength(name, font=small_font)
            lx_start = lx - text_w - 16
            draw.rectangle(
                [int(lx_start), info_y + 1, int(lx_start) + 10, info_y + 11],
                fill=color,
                outline=(100, 100, 100),
            )
            draw.text((lx_start + 13, info_y), name, fill=(180, 180, 180), font=small_font)
            lx = lx_start - 8
    
    return np.array(composite)


def _get_active_tile_types(
    global_obs: np.ndarray, local_obs: np.ndarray
) -> List[Tuple[str, Tuple[int, int, int]]]:
    """Get legend entries for tile types present in the observations."""
    tile_names = [
        "Empty", "Wall", "Player", "Enemy", "Key/Goal", "Door",
        "Projectile", "Floor", "Resource", "NPC", "Water",
        "Portal", "Special", "Neutral", "Treasure", "Other",
    ]
    tile_colors = [
        (20, 20, 30), (139, 90, 43), (50, 205, 50), (220, 40, 40),
        (255, 215, 0), (65, 105, 225), (255, 100, 255), (128, 128, 128),
        (34, 139, 34), (255, 165, 0), (64, 224, 208), (148, 0, 211),
        (255, 182, 193), (192, 192, 192), (255, 255, 0), (255, 255, 255),
    ]
    
    # Find all active tile types
    global_types = set(np.unique(np.argmax(global_obs, axis=0)).tolist())
    local_types = set(np.unique(np.argmax(local_obs, axis=0)).tolist())
    active = sorted(global_types | local_types)
    
    # Skip empty (0) in legend, keep it short
    return [
        (tile_names[t], tile_colors[t])
        for t in active
        if t > 0 and t < len(tile_names)
    ]


def tile_vector_to_rgb(tile_obs: np.ndarray, cell_size: int = 1) -> np.ndarray:
    """
    Convert tile-vector observation (16, H, W) to RGB for visualization.
    
    Args:
        tile_obs: One-hot encoded tiles (16, H, W)
        cell_size: Pixels per tile cell (1 = raw, >1 = upscaled with grid)
    
    Uses a color palette where each tile type maps to a distinct color.
    """
    # Tile type colors (roughly matching GVGAI aesthetics)
    colors = np.array([
        [20, 20, 30],      # 0: Empty/background (dark blue-black)
        [139, 90, 43],     # 1: Wall (brown)
        [50, 205, 50],     # 2: Avatar/Player (lime green)
        [220, 40, 40],     # 3: Enemy (red)
        [255, 215, 0],     # 4: Goal/Key (gold)
        [65, 105, 225],    # 5: Door (royal blue)
        [255, 100, 255],   # 6: Projectile (magenta)
        [128, 128, 128],   # 7: Platform/floor (gray)
        [34, 139, 34],     # 8: Resource (forest green)
        [255, 165, 0],     # 9: NPC/collectible (orange)
        [64, 224, 208],    # 10: Water (turquoise)
        [148, 0, 211],     # 11: Portal (purple)
        [255, 182, 193],   # 12: Special (pink)
        [192, 192, 192],   # 13: Neutral (silver)
        [255, 255, 0],     # 14: Treasure (yellow)
        [255, 255, 255],   # 15: Other (white)
    ], dtype=np.uint8)
    
    # Get argmax across channel dimension to find dominant tile type
    # Shape: (H, W)
    tile_types = np.argmax(tile_obs, axis=0)
    
    # Map to colors
    # Shape: (H, W, 3)
    rgb = colors[tile_types]
    
    return rgb


def save_frames_as_gif(
    frames: List[np.ndarray],
    output_path: str,
    duration: int = 100,  # ms per frame
):
    """Save frames as animated GIF."""
    images = [Image.fromarray(frame) for frame in frames]
    images[0].save(
        output_path,
        save_all=True,
        append_images=images[1:],
        duration=duration,
        loop=0,
    )
    print(f"Saved GIF: {output_path}")


def save_frames_as_mp4(
    frames: List[np.ndarray],
    output_path: str,
    fps: int = 10,
):
    """Save frames as MP4 video using cv2."""
    try:
        import cv2
    except ImportError:
        print("Warning: cv2 not installed, saving as GIF instead")
        save_frames_as_gif(frames, output_path.replace(".mp4", ".gif"))
        return
    
    h, w = frames[0].shape[:2]
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_path, fourcc, fps, (w, h))
    
    for frame in frames:
        # Convert RGB to BGR for cv2
        bgr_frame = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
        out.write(bgr_frame)
    
    out.release()
    print(f"Saved MP4: {output_path}")


def run_visualization(
    game: str,
    model_type: str,
    seed: int,
    n_episodes: int = 3,
    max_steps_per_episode: int = 500,
    output_dir: str = "visualizations",
    show_dual_obs: bool = True,
    output_format: str = "gif",
    level: int = 0,
):
    """
    Run visualization for a trained agent.
    
    Args:
        game: Game name (aliens, zelda, sokoban)
        model_type: Model type (dorl, hdorl)
        seed: Seed used during training
        n_episodes: Number of episodes to record
        max_steps_per_episode: Max steps per episode
        output_dir: Directory to save visualizations
        show_dual_obs: Whether to show dual observation panel
        output_format: Output format (gif, mp4)
        level: Level to visualize (default: 0)
    """
    # Load model
    exp_name = f"{game}_{model_type}_s{seed}"
    model_path = project_root / "experiments" / exp_name / "final_model.zip"
    
    if not model_path.exists():
        print(f"Error: Model not found at {model_path}")
        return None
    
    print(f"Loading model: {model_path}")
    model = load_model(str(model_path), model_type)
    
    # Create environment
    from hdorl.envs.dual_obs_wrapper import make_dual_obs_env
    env = make_dual_obs_env(game, level=level, encoding="tile_vector")
    
    # Action names for display
    action_names = ["NIL", "UP", "DOWN", "LEFT", "RIGHT", "USE"]
    
    # Create output directory
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    all_frames = []
    episode_rewards = []
    
    for ep in range(n_episodes):
        print(f"\nEpisode {ep + 1}/{n_episodes}")
        
        obs, info = env.reset()
        frames = []
        total_reward = 0
        step = 0
        
        while step < max_steps_per_episode:
            # Get action from model
            action, _ = model.predict(obs, deterministic=True)
            
            # Get render frame BEFORE step (current state)
            game_frame = env.render()
            
            # Take step
            obs, reward, terminated, truncated, info = env.step(action)
            total_reward += reward
            
            # Create visualization frame
            if show_dual_obs:
                frame = create_dual_obs_frame(
                    game_frame=game_frame,
                    global_obs=obs["global"],
                    local_obs=obs["local"],
                    action=int(action),
                    reward=reward,
                    total_reward=total_reward,
                    step=step,
                    action_names=action_names,
                )
            else:
                # Just use game frame scaled up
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
        
        winner = info.get("winner", "unknown")
        print(f"  Steps: {step}, Reward: {total_reward:.1f}, Result: {winner}")
    
    env.close()
    
    # Save visualization
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    
    if output_format == "gif":
        output_file = output_path / f"{exp_name}_lvl{level}_{timestamp}.gif"
        save_frames_as_gif(all_frames, str(output_file), duration=100)
    else:
        output_file = output_path / f"{exp_name}_lvl{level}_{timestamp}.mp4"
        save_frames_as_mp4(all_frames, str(output_file), fps=10)
    
    # Summary
    print(f"\n=== Visualization Summary ===")
    print(f"Model: {model_type.upper()}")
    print(f"Game: {game}, Level: {level}")
    print(f"Episodes: {n_episodes}")
    print(f"Avg Reward: {np.mean(episode_rewards):.2f} ± {np.std(episode_rewards):.2f}")
    print(f"Output: {output_file}")
    
    return {
        "output_file": str(output_file),
        "episode_rewards": episode_rewards,
        "n_frames": len(all_frames),
    }


def compare_models(
    game: str,
    seeds: List[int],
    n_episodes: int = 1,
    output_dir: str = "visualizations",
    level: int = 0,
):
    """
    Create side-by-side comparison of DORL vs HDORL on same game.
    
    Generates separate visualizations for each model for easy comparison.
    """
    results = {}
    
    for model_type in ["dorl", "hdorl"]:
        for seed in seeds:
            print(f"\n{'='*50}")
            print(f"Visualizing {model_type.upper()} seed {seed}")
            print('='*50)
            
            result = run_visualization(
                game=game,
                model_type=model_type,
                seed=seed,
                n_episodes=n_episodes,
                output_dir=output_dir,
                show_dual_obs=True,
                level=level,
            )
            
            if result:
                results[f"{model_type}_s{seed}"] = result
    
    return results


def main():
    parser = argparse.ArgumentParser(
        description="Visualize trained HDORL agents playing GVGAI games"
    )
    
    parser.add_argument(
        "--game", "-g",
        type=str,
        default="aliens",
        choices=["aliens", "zelda", "sokoban"],
        help="Game to visualize",
    )
    parser.add_argument(
        "--model", "-m",
        type=str,
        default="hdorl",
        choices=["dorl", "hdorl"],
        help="Model type",
    )
    parser.add_argument(
        "--seed", "-s",
        type=int,
        default=42,
        help="Seed used during training",
    )
    parser.add_argument(
        "--episodes", "-e",
        type=int,
        default=3,
        help="Number of episodes to record",
    )
    parser.add_argument(
        "--level", "-l",
        type=int,
        default=0,
        help="Game level to visualize (0-4)",
    )
    parser.add_argument(
        "--output-dir", "-o",
        type=str,
        default="visualizations",
        help="Output directory",
    )
    parser.add_argument(
        "--format", "-f",
        type=str,
        default="gif",
        choices=["gif", "mp4"],
        help="Output format",
    )
    parser.add_argument(
        "--show-dual-obs",
        action="store_true",
        default=True,
        help="Show dual observation panel",
    )
    parser.add_argument(
        "--simple",
        action="store_true",
        help="Simple view (game only, no dual obs panel)",
    )
    parser.add_argument(
        "--compare",
        action="store_true",
        help="Compare DORL vs HDORL (ignores --model)",
    )
    parser.add_argument(
        "--all-seeds",
        action="store_true",
        help="Visualize all 5 seeds",
    )
    
    args = parser.parse_args()
    
    # Handle simple mode
    if args.simple:
        args.show_dual_obs = False
    
    # Determine seeds to use
    if args.all_seeds:
        seeds = [42, 123, 456, 789, 1000]
    else:
        seeds = [args.seed]
    
    if args.compare:
        # Compare mode: visualize both models
        compare_models(
            game=args.game,
            seeds=seeds,
            n_episodes=args.episodes,
            output_dir=args.output_dir,
            level=args.level,
        )
    else:
        # Single model visualization
        for seed in seeds:
            run_visualization(
                game=args.game,
                model_type=args.model,
                seed=seed,
                n_episodes=args.episodes,
                output_dir=args.output_dir,
                show_dual_obs=args.show_dual_obs,
                output_format=args.format,
                level=args.level,
            )


if __name__ == "__main__":
    main()
