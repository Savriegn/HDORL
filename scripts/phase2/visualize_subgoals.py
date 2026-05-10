#!/usr/bin/env python
"""
Phase 2c-viz: Subgoal Visualization

Loads a trained HDORL model, runs evaluation episodes, and collects the
Manager's 64-dim subgoal vectors at each step along with game-state
metadata. Produces PCA and t-SNE scatter plots coloured by game state.

This is a standalone script — it does NOT modify any training code.
It uses PyTorch forward hooks to intercept the Manager's subgoal output
without altering the model's forward() method.

Usage:
    # Single model (most common — quick exploration)
    python scripts/phase2/visualize_subgoals.py --game doorkey --model hdorl --seed 42

    # All HDORL models for a game (aggregate analysis)
    python scripts/phase2/visualize_subgoals.py --game doorkey --all-seeds

    # More episodes for denser plots
    python scripts/phase2/visualize_subgoals.py --game doorkey --model hdorl --seed 42 --episodes 50

    # Custom output directory
    python scripts/phase2/visualize_subgoals.py --game doorkey --model hdorl --seed 42 --output-dir results/viz
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import warnings
from datetime import datetime
from pathlib import Path
from typing import Optional

import numpy as np

# Suppress gym deprecation notices (emitted via print to stderr by gym_notices)
import contextlib
with open(os.devnull, 'w') as _devnull, contextlib.redirect_stderr(_devnull):
    import gym  # noqa: F401

warnings.filterwarnings("ignore", category=DeprecationWarning)
warnings.filterwarnings("ignore", category=UserWarning, module="gym")

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

GAMES = {
    "obstacles": {
        "env_id": "MiniGrid-Dynamic-Obstacles-6x6-v0",
        "reward_type": "dense",
        "state_labels": ["alive", "collision"],
        "state_extractor": "obstacles",
    },
    "doorkey": {
        "env_id": "MiniGrid-DoorKey-16x16-v0",
        "reward_type": "periodic",
        "state_labels": ["no_key", "has_key", "door_open", "at_goal"],
        "state_extractor": "doorkey",
    },
    "multiroom": {
        "env_id": "MiniGrid-MultiRoom-N6-v0",
        "reward_type": "sparse",
        "state_labels": ["exploring"],
        "state_extractor": "multiroom",
    },
}

SEEDS = [42, 123, 456, 789, 1000, 2024, 2025, 2026, 3141, 9999]
DEFAULT_EPISODES = 20

SCRIPT_DIR = Path(__file__).parent
CODE_DIR = SCRIPT_DIR.parent.parent
EXPERIMENTS_DIR = CODE_DIR / "experiments"


# ---------------------------------------------------------------------------
# Game-state extraction (per-step metadata for colouring plots)
# ---------------------------------------------------------------------------

def extract_game_state_obstacles(env) -> dict:
    """Extract game state for Dynamic-Obstacles."""
    unwrapped = env.unwrapped
    agent_pos = tuple(unwrapped.agent_pos)
    return {
        "agent_pos_x": agent_pos[0],
        "agent_pos_y": agent_pos[1],
        "agent_dir": unwrapped.agent_dir,
        "state_label": "alive",
    }


def extract_game_state_doorkey(env) -> dict:
    """Extract game state for DoorKey — tracks key/door progression."""
    unwrapped = env.unwrapped
    agent_pos = tuple(unwrapped.agent_pos)

    carrying = unwrapped.carrying
    has_key = carrying is not None and carrying.type == "key"

    # Check if any door is open
    door_open = False
    for i in range(unwrapped.grid.width):
        for j in range(unwrapped.grid.height):
            cell = unwrapped.grid.get(i, j)
            if cell is not None and cell.type == "door" and cell.is_open:
                door_open = True
                break
        if door_open:
            break

    if door_open:
        label = "door_open"
    elif has_key:
        label = "has_key"
    else:
        label = "no_key"

    return {
        "agent_pos_x": agent_pos[0],
        "agent_pos_y": agent_pos[1],
        "agent_dir": unwrapped.agent_dir,
        "has_key": has_key,
        "door_open": door_open,
        "state_label": label,
    }


def extract_game_state_multiroom(env) -> dict:
    """Extract game state for MultiRoom — tracks room index."""
    unwrapped = env.unwrapped
    agent_pos = tuple(unwrapped.agent_pos)

    # Determine which room the agent is in
    room_idx = 0
    if hasattr(unwrapped, 'rooms'):
        for idx, room in enumerate(unwrapped.rooms):
            top = room.top
            size = room.size
            if (top[0] <= agent_pos[0] < top[0] + size[0] and
                    top[1] <= agent_pos[1] < top[1] + size[1]):
                room_idx = idx
                break

    return {
        "agent_pos_x": agent_pos[0],
        "agent_pos_y": agent_pos[1],
        "agent_dir": unwrapped.agent_dir,
        "room_idx": room_idx,
        "state_label": f"room_{room_idx}",
    }


STATE_EXTRACTORS = {
    "obstacles": extract_game_state_obstacles,
    "doorkey": extract_game_state_doorkey,
    "multiroom": extract_game_state_multiroom,
}


# ---------------------------------------------------------------------------
# Subgoal collection
# ---------------------------------------------------------------------------

def collect_subgoals(
    model_path: Path,
    game: str,
    n_episodes: int = DEFAULT_EPISODES,
    device: str = "auto",
) -> dict:
    """Load a trained HDORL model and collect subgoal vectors during evaluation.

    Returns:
        dict with keys:
            subgoals: (N, 64) float array — Manager's subgoal at each step
            states: list of N dicts — game-state metadata per step
            episode_ids: (N,) int array — which episode each step belongs to
            rewards: (N,) float array — per-step reward
            episode_rewards: list of float — total reward per episode
    """
    import torch
    from stable_baselines3 import PPO
    from hdorl.envs.minigrid_dual_obs_wrapper import make_minigrid_dual_obs_env

    config = GAMES[game]
    state_extractor = STATE_EXTRACTORS[config["state_extractor"]]

    # Load model
    model = PPO.load(model_path, device=device)

    # Check that the model is HDORL (has get_subgoal method)
    extractor = model.policy.features_extractor
    if not hasattr(extractor, 'get_subgoal'):
        raise ValueError(
            f"Model at {model_path} is not HDORL — it has no get_subgoal method. "
            "Subgoal visualization only works with HDORL models."
        )

    # Collect data
    all_subgoals = []
    all_states = []
    all_episode_ids = []
    all_rewards = []
    episode_rewards = []

    # Suppress stderr during env creation (gym notices)
    with open(os.devnull, 'w') as devnull, contextlib.redirect_stderr(devnull):
        env = make_minigrid_dual_obs_env(config["env_id"], reward_type=config["reward_type"])

    print(f"Collecting subgoals over {n_episodes} episodes...")

    for ep in range(n_episodes):
        obs, _ = env.reset(seed=ep * 1000)  # deterministic per-episode seeds
        done = False
        ep_reward = 0.0
        step = 0

        while not done:
            # Get subgoal from manager (no grad needed)
            obs_tensor = {}
            for key in obs:
                obs_tensor[key] = torch.as_tensor(obs[key], dtype=torch.float32).unsqueeze(0)
                if device != "cpu" and device != "auto":
                    obs_tensor[key] = obs_tensor[key].to(device)
                elif device == "auto":
                    obs_tensor[key] = obs_tensor[key].to(model.device)

            with torch.no_grad():
                subgoal = extractor.get_subgoal(obs_tensor).cpu().numpy().squeeze(0)

            # Get game state metadata
            game_state = state_extractor(env)
            game_state["step"] = step
            game_state["episode"] = ep

            # Store
            all_subgoals.append(subgoal)
            all_states.append(game_state)
            all_episode_ids.append(ep)

            # Step the environment
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated
            ep_reward += reward
            all_rewards.append(reward)
            step += 1

        episode_rewards.append(ep_reward)

    env.close()

    return {
        "subgoals": np.array(all_subgoals),
        "states": all_states,
        "episode_ids": np.array(all_episode_ids),
        "rewards": np.array(all_rewards),
        "episode_rewards": episode_rewards,
    }


# ---------------------------------------------------------------------------
# Dimensionality reduction & plotting
# ---------------------------------------------------------------------------

def create_plots(
    data: dict,
    game: str,
    model_label: str,
    output_dir: Path,
    perplexity: int = 30,
):
    """Generate PCA and t-SNE plots from collected subgoal data."""
    import matplotlib
    matplotlib.use("Agg")  # non-interactive backend
    import matplotlib.pyplot as plt
    from sklearn.decomposition import PCA
    from sklearn.manifold import TSNE

    subgoals = data["subgoals"]
    states = data["states"]
    n_samples = len(subgoals)

    print(f"Generating plots for {n_samples} subgoal vectors...")

    output_dir.mkdir(parents=True, exist_ok=True)

    # Extract state labels for colouring
    state_labels = [s["state_label"] for s in states]
    unique_labels = sorted(set(state_labels))
    label_to_idx = {label: idx for idx, label in enumerate(unique_labels)}
    colour_indices = np.array([label_to_idx[l] for l in state_labels])

    # Colour map
    if len(unique_labels) <= 10:
        cmap = plt.cm.tab10
    else:
        cmap = plt.cm.tab20

    # --- PCA ---
    print("  Computing PCA...")
    pca = PCA(n_components=2)
    subgoals_pca = pca.fit_transform(subgoals)
    explained_var = pca.explained_variance_ratio_

    fig, ax = plt.subplots(figsize=(10, 8))
    for idx, label in enumerate(unique_labels):
        mask = colour_indices == idx
        ax.scatter(
            subgoals_pca[mask, 0], subgoals_pca[mask, 1],
            c=[cmap(idx / max(len(unique_labels) - 1, 1))],
            label=label, alpha=0.6, s=8, edgecolors='none',
        )
    ax.set_xlabel(f"PC1 ({explained_var[0]:.1%} variance)")
    ax.set_ylabel(f"PC2 ({explained_var[1]:.1%} variance)")
    ax.set_title(f"Manager Subgoals — PCA\n{model_label}")
    ax.legend(loc="best", markerscale=3, fontsize=9)
    fig.tight_layout()
    pca_path = output_dir / f"{game}_subgoals_pca.png"
    fig.savefig(pca_path, dpi=150)
    plt.close(fig)
    print(f"  Saved: {pca_path}")

    # --- t-SNE ---
    # Subsample for t-SNE if dataset is very large
    TSNE_MAX = 200000  # effectively no limit for our dataset sizes
    if n_samples > TSNE_MAX:
        print(f"  Subsampling {TSNE_MAX}/{n_samples} vectors for t-SNE...")
        rng = np.random.RandomState(42)
        tsne_idx = rng.choice(n_samples, TSNE_MAX, replace=False)
        tsne_input = subgoals[tsne_idx]
        tsne_labels = colour_indices[tsne_idx]
    else:
        tsne_input = subgoals
        tsne_labels = colour_indices
        tsne_idx = None

    print("  Computing t-SNE (this may take a moment)...")
    effective_perplexity = min(perplexity, len(tsne_input) // 4, len(tsne_input) - 1)
    if effective_perplexity < 5:
        print("  WARNING: Too few samples for t-SNE, skipping.")
        return

    tsne = TSNE(
        n_components=2,
        perplexity=effective_perplexity,
        random_state=42,
        max_iter=1000,
        init="pca",
        learning_rate="auto",
    )
    subgoals_tsne = tsne.fit_transform(tsne_input)

    tsne_n = len(tsne_input)
    tsne_title_suffix = f" (n={tsne_n})" if tsne_n < n_samples else ""

    fig, ax = plt.subplots(figsize=(10, 8))
    for idx, label in enumerate(unique_labels):
        mask = tsne_labels == idx
        ax.scatter(
            subgoals_tsne[mask, 0], subgoals_tsne[mask, 1],
            c=[cmap(idx / max(len(unique_labels) - 1, 1))],
            label=label, alpha=0.6, s=8, edgecolors='none',
        )
    ax.set_xlabel("t-SNE 1")
    ax.set_ylabel("t-SNE 2")
    ax.set_title(f"Manager Subgoals — t-SNE (perplexity={effective_perplexity}){tsne_title_suffix}\n{model_label}")
    ax.legend(loc="best", markerscale=3, fontsize=9)
    fig.tight_layout()
    tsne_path = output_dir / f"{game}_subgoals_tsne.png"
    fig.savefig(tsne_path, dpi=150)
    plt.close(fig)
    print(f"  Saved: {tsne_path}")

    # --- PCA coloured by episode progress (step within episode) ---
    steps = np.array([s["step"] for s in states])
    max_step = steps.max() if steps.max() > 0 else 1

    fig, ax = plt.subplots(figsize=(10, 8))
    scatter = ax.scatter(
        subgoals_pca[:, 0], subgoals_pca[:, 1],
        c=steps / max_step, cmap="viridis", alpha=0.6, s=8, edgecolors='none',
    )
    cbar = fig.colorbar(scatter, ax=ax)
    cbar.set_label("Episode progress (0=start, 1=end)")
    ax.set_xlabel(f"PC1 ({explained_var[0]:.1%} variance)")
    ax.set_ylabel(f"PC2 ({explained_var[1]:.1%} variance)")
    ax.set_title(f"Manager Subgoals — PCA (temporal)\n{model_label}")
    fig.tight_layout()
    temporal_path = output_dir / f"{game}_subgoals_pca_temporal.png"
    fig.savefig(temporal_path, dpi=150)
    plt.close(fig)
    print(f"  Saved: {temporal_path}")

    # --- Game-specific plots ---
    if game == "doorkey":
        _plot_doorkey_spatial(data, subgoals_pca, explained_var, model_label, output_dir)
    elif game == "multiroom":
        _plot_multiroom_rooms(data, subgoals_pca, explained_var, model_label, output_dir)

    # --- Save raw data as JSON for later analysis ---
    metadata = {
        "game": game,
        "model_label": model_label,
        "n_samples": n_samples,
        "n_episodes": len(data["episode_rewards"]),
        "episode_rewards": [float(r) for r in data["episode_rewards"]],
        "pca_explained_variance": [float(v) for v in explained_var],
        "unique_state_labels": unique_labels,
        "label_counts": {l: int((colour_indices == i).sum()) for i, l in enumerate(unique_labels)},
        "timestamp": datetime.now().isoformat(),
    }
    meta_path = output_dir / f"{game}_subgoals_metadata.json"
    with open(meta_path, "w") as f:
        json.dump(metadata, f, indent=2)
    print(f"  Saved: {meta_path}")

    # --- FuN-style temporal cluster plot ---
    if game == "doorkey":
        _plot_temporal_clusters(data, subgoals, game, model_label, output_dir)


def _plot_temporal_clusters(data, subgoals, game, model_label, output_dir):
    """FuN-style plot: subgoal cluster assignment over timesteps per episode.

    Clusters all subgoals with k-means, then for a few complete episodes
    plots which cluster the Manager selects at each timestep, with game-phase
    transitions shown as background colour bands.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.cluster import KMeans

    states = data["states"]
    episode_ids = data["episode_ids"]

    # Fit k-means on all subgoals (t-SNE showed ~20-30 clusters)
    n_clusters = 25
    print(f"  Fitting k-means (k={n_clusters}) for temporal plot...")
    km = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    cluster_ids = km.fit_predict(subgoals)

    # Select episodes that go through all 3 phases (no_key → has_key → door_open)
    unique_episodes = sorted(set(episode_ids))
    complete_episodes = []
    for ep in unique_episodes:
        ep_mask = episode_ids == ep
        ep_labels = set(s["state_label"] for s, m in zip(states, ep_mask) if m)
        if {"no_key", "has_key", "door_open"} <= ep_labels:
            complete_episodes.append(ep)
        if len(complete_episodes) >= 4:
            break

    # Fall back to first episodes if none are "complete"
    if not complete_episodes:
        complete_episodes = unique_episodes[:4]

    n_eps = len(complete_episodes)
    fig, axes = plt.subplots(n_eps, 1, figsize=(14, 3 * n_eps), sharex=False)
    if n_eps == 1:
        axes = [axes]

    phase_colors = {"no_key": "#E8F4FD", "has_key": "#FFF3E0", "door_open": "#E8F5E9"}

    for ax, ep in zip(axes, complete_episodes):
        ep_mask = episode_ids == ep
        ep_steps = np.array([s["step"] for s, m in zip(states, ep_mask) if m])
        ep_clusters = cluster_ids[ep_mask]
        ep_labels = [s["state_label"] for s, m in zip(states, ep_mask) if m]

        # Draw phase background bands
        prev_label = ep_labels[0]
        band_start = ep_steps[0]
        for i in range(1, len(ep_steps)):
            if ep_labels[i] != prev_label or i == len(ep_steps) - 1:
                end = ep_steps[i] if ep_labels[i] != prev_label else ep_steps[i] + 1
                color = phase_colors.get(prev_label, "#F5F5F5")
                ax.axvspan(band_start, end, alpha=0.4, color=color, zorder=0)
                # Mark phase transition
                if i < len(ep_steps) and ep_labels[i] != prev_label:
                    ax.axvline(x=ep_steps[i], color="#666666", linestyle="--",
                               linewidth=1, alpha=0.7, zorder=1)
                prev_label = ep_labels[i]
                band_start = ep_steps[i]

        # Plot cluster assignments as a step plot
        ax.step(ep_steps, ep_clusters, where="mid", linewidth=1.5,
                color="#2C3E50", alpha=0.9, zorder=2)
        ax.scatter(ep_steps, ep_clusters, c="#2C3E50", s=6, zorder=3,
                   edgecolors="none", alpha=0.7)

        ax.set_ylabel("Cluster ID")
        ax.set_title(f"Episode {ep}", fontsize=10, loc="left")
        ax.set_ylim(-1, n_clusters)
        ax.set_xlim(ep_steps[0] - 1, ep_steps[-1] + 1)

    axes[-1].set_xlabel("Timestep")

    # Shared legend for phase colours
    from matplotlib.patches import Patch
    legend_patches = [
        Patch(facecolor=phase_colors.get(p, "#F5F5F5"), alpha=0.5, label=p)
        for p in ["no_key", "has_key", "door_open"]
    ]
    fig.legend(handles=legend_patches, loc="upper right", fontsize=9,
               title="Game Phase", title_fontsize=10)

    fig.suptitle(f"Manager Subgoal Mode Over Time (k-means, k={n_clusters})\n{model_label}",
                 fontsize=12, y=1.02)
    fig.tight_layout()
    path = output_dir / f"{game}_subgoals_temporal_clusters.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {path}")


def _plot_doorkey_spatial(data, subgoals_pca, explained_var, model_label, output_dir):
    """DoorKey-specific: colour PCA by agent position relative to key/door."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    states = data["states"]

    # Colour by has_key boolean
    has_key = np.array([1 if s.get("has_key", False) else 0 for s in states])

    fig, ax = plt.subplots(figsize=(10, 8))
    for val, label, color in [(0, "no key", "#e74c3c"), (1, "has key", "#2ecc71")]:
        mask = has_key == val
        ax.scatter(
            subgoals_pca[mask, 0], subgoals_pca[mask, 1],
            c=color, label=label, alpha=0.6, s=8, edgecolors='none',
        )
    ax.set_xlabel(f"PC1 ({explained_var[0]:.1%} variance)")
    ax.set_ylabel(f"PC2 ({explained_var[1]:.1%} variance)")
    ax.set_title(f"Manager Subgoals — Key Possession\n{model_label}")
    ax.legend(loc="best", markerscale=3, fontsize=9)
    fig.tight_layout()
    path = output_dir / "doorkey_subgoals_key_possession.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"  Saved: {path}")


def _plot_multiroom_rooms(data, subgoals_pca, explained_var, model_label, output_dir):
    """MultiRoom-specific: colour PCA by which room the agent is in."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    states = data["states"]
    room_indices = np.array([s.get("room_idx", 0) for s in states])
    unique_rooms = sorted(set(room_indices))

    cmap = plt.cm.tab10

    fig, ax = plt.subplots(figsize=(10, 8))
    for room_idx in unique_rooms:
        mask = room_indices == room_idx
        ax.scatter(
            subgoals_pca[mask, 0], subgoals_pca[mask, 1],
            c=[cmap(room_idx / max(len(unique_rooms) - 1, 1))],
            label=f"Room {room_idx}", alpha=0.6, s=8, edgecolors='none',
        )
    ax.set_xlabel(f"PC1 ({explained_var[0]:.1%} variance)")
    ax.set_ylabel(f"PC2 ({explained_var[1]:.1%} variance)")
    ax.set_title(f"Manager Subgoals — Room Location\n{model_label}")
    ax.legend(loc="best", markerscale=3, fontsize=9)
    fig.tight_layout()
    path = output_dir / "multiroom_subgoals_rooms.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"  Saved: {path}")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args():
    parser = argparse.ArgumentParser(
        description="Phase 2c-viz: Visualize HDORL Manager subgoal vectors"
    )
    parser.add_argument(
        "--game", type=str, required=True,
        choices=list(GAMES.keys()),
        help="Game to visualize",
    )
    parser.add_argument(
        "--model", type=str, default="hdorl",
        choices=["hdorl"],
        help="Model type (only hdorl has subgoals)",
    )
    parser.add_argument(
        "--seed", type=int, default=None,
        help="Specific seed to visualize (default: required unless --all-seeds)",
    )
    parser.add_argument(
        "--all-seeds", action="store_true",
        help="Aggregate subgoals from all available HDORL seeds",
    )
    parser.add_argument(
        "--episodes", type=int, default=DEFAULT_EPISODES,
        help=f"Episodes per model (default: {DEFAULT_EPISODES})",
    )
    parser.add_argument(
        "--suffix", type=str, default=None,
        help="Experiment suffix (e.g. 'rewdoor_deep' for doorkey_hdorl_rewdoor_deep_s42)",
    )
    parser.add_argument(
        "--output-dir", type=str, default=None,
        help="Output directory for plots (default: experiments/phase2_subgoal_viz/)",
    )
    parser.add_argument(
        "--device", type=str, default="auto",
        choices=["auto", "cpu", "cuda"],
        help="Device for model inference (default: auto)",
    )
    parser.add_argument(
        "--perplexity", type=int, default=30,
        help="t-SNE perplexity parameter (default: 30)",
    )
    return parser.parse_args()


def main():
    args = parse_args()

    if args.seed is None and not args.all_seeds:
        print("ERROR: Specify --seed <N> or --all-seeds")
        sys.exit(1)

    # Determine output directory
    if args.output_dir:
        output_dir = Path(args.output_dir)
    else:
        output_dir = EXPERIMENTS_DIR / "phase2_subgoal_viz"

    # Determine which seeds to process
    if args.all_seeds:
        seeds_to_run = []
        for seed in SEEDS:
            if args.suffix:
                exp_name = f"{args.game}_hdorl_{args.suffix}_s{seed}"
            else:
                exp_name = f"{args.game}_hdorl_s{seed}"
            model_path = EXPERIMENTS_DIR / exp_name / "final_model.zip"
            if model_path.exists():
                seeds_to_run.append(seed)
        if not seeds_to_run:
            print(f"ERROR: No completed HDORL models found for {args.game}")
            sys.exit(1)
        print(f"Found {len(seeds_to_run)} completed HDORL models for {args.game}: {seeds_to_run}")
    else:
        seeds_to_run = [args.seed]

    # Collect and plot
    all_data = None

    for seed in seeds_to_run:
        if args.suffix:
            exp_name = f"{args.game}_hdorl_{args.suffix}_s{seed}"
        else:
            exp_name = f"{args.game}_hdorl_s{seed}"
        model_path = EXPERIMENTS_DIR / exp_name / "final_model.zip"

        if not model_path.exists():
            print(f"WARNING: {model_path} not found, skipping seed {seed}")
            continue

        print(f"\n{'='*60}")
        print(f"Processing: {exp_name}")
        print(f"Model: {model_path}")
        print(f"{'='*60}")

        data = collect_subgoals(
            model_path=model_path,
            game=args.game,
            n_episodes=args.episodes,
            device=args.device,
        )

        n = len(data["subgoals"])
        mean_reward = np.mean(data["episode_rewards"])
        print(f"Collected {n} subgoal vectors over {args.episodes} episodes")
        print(f"Mean episode reward: {mean_reward:.4f}")

        if not args.all_seeds:
            # Single seed — plot immediately
            seed_output_dir = output_dir / exp_name
            create_plots(
                data=data,
                game=args.game,
                model_label=f"{exp_name} ({args.episodes} episodes, reward={mean_reward:.2f})",
                output_dir=seed_output_dir,
                perplexity=args.perplexity,
            )
        else:
            # Accumulate for aggregate plot
            if all_data is None:
                all_data = data
            else:
                all_data["subgoals"] = np.concatenate([all_data["subgoals"], data["subgoals"]])
                all_data["states"].extend(data["states"])
                all_data["episode_ids"] = np.concatenate([
                    all_data["episode_ids"],
                    data["episode_ids"] + all_data["episode_ids"].max() + 1
                ])
                all_data["rewards"] = np.concatenate([all_data["rewards"], data["rewards"]])
                all_data["episode_rewards"].extend(data["episode_rewards"])

    # Aggregate plot (all seeds)
    if args.all_seeds and all_data is not None:
        n_total = len(all_data["subgoals"])
        mean_reward = np.mean(all_data["episode_rewards"])
        agg_output_dir = output_dir / f"{args.game}_hdorl_all_seeds"

        print(f"\n{'='*60}")
        print(f"Generating aggregate plots: {n_total} vectors from {len(seeds_to_run)} seeds")
        print(f"{'='*60}")

        create_plots(
            data=all_data,
            game=args.game,
            model_label=f"{args.game} HDORL (all seeds, {n_total} vectors, reward={mean_reward:.2f})",
            output_dir=agg_output_dir,
            perplexity=args.perplexity,
        )

    print(f"\nDone! Plots saved to: {output_dir}")


if __name__ == "__main__":
    main()
