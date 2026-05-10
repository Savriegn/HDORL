#!/usr/bin/env python
"""
Phase 2 Generalization Evaluation: Cross-complexity transfer test.

Evaluates trained Phase 2 models on both training-size and harder test
environments to measure zero-shot generalization via cross-complexity
transfer, mirroring Phase 1b's generalization gap formula:

    gen_gap = (train_score - test_score) / |train_score|

Test environments (harder than training):
    obstacles:  6×6 (train) → 8×8 (test)   — larger grid, more obstacles
    doorkey:    16×16 (train) → 32×32 (test) — 4× search space
    multiroom:  N6 (train) → N10 (test)     — 10 rooms instead of 6

Weight transfer works because AdaptiveAvgPool2d(4) normalises variable
global observation sizes to a fixed (C, 4, 4) representation, and local
observations are always 7×7.

Usage:
    python scripts/phase2/evaluate.py                              # Evaluate all 60 models
    python scripts/phase2/evaluate.py --game obstacles --model hdorl
    python scripts/phase2/evaluate.py --episodes 50                # More episodes
    python scripts/phase2/evaluate.py --dry-run                    # Preview plan
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import warnings
from datetime import datetime
from pathlib import Path

from rich.console import Console
from rich.progress import (
    BarColumn, MofNCompleteColumn, Progress, SpinnerColumn,
    TextColumn, TimeElapsedColumn, TimeRemainingColumn,
)
from rich.table import Table
from rich import box

warnings.filterwarnings("ignore", category=DeprecationWarning)
warnings.filterwarnings("ignore", category=UserWarning, module="gym")

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

GAMES = ["obstacles", "doorkey", "multiroom"]
MODELS = ["dorl", "hdorl"]
SEEDS = [42, 123, 456, 789, 1000, 2024, 2025, 2026, 3141, 9999]
EPISODES_PER_CONDITION = 20

# Train environments (same as Phase 2b training)
TRAIN_ENVS = {
    "obstacles": {
        "env_id": "MiniGrid-Dynamic-Obstacles-6x6-v0",
        "reward_type": "dense",
    },
    "doorkey": {
        "env_id": "MiniGrid-DoorKey-16x16-v0",
        "reward_type": "periodic",
    },
    "multiroom": {
        "env_id": "MiniGrid-MultiRoom-N6-v0",
        "reward_type": "sparse",
    },
}

# Test environments (harder variants for cross-complexity generalization)
TEST_ENVS = {
    "obstacles": {
        "env_id": "MiniGrid-Dynamic-Obstacles-8x8-v0",
        "reward_type": "dense",
        "description": "8×8 grid (larger, more obstacles)",
    },
    "doorkey": {
        "env_id": None,  # Custom — no registered 32×32 variant
        "custom_class": "DoorKeyEnv",
        "custom_kwargs": {"size": 32},
        "max_steps": 10240,  # 10 * 32^2
        "reward_type": "periodic",
        "description": "32×32 grid (4× search space)",
    },
    "multiroom": {
        "env_id": None,  # Custom — no registered N10 variant
        "custom_class": "MultiRoomEnv",
        "custom_kwargs": {"minNumRooms": 10, "maxNumRooms": 10, "maxRoomSize": 6},
        "max_steps": 400,  # 10 * 40 (more rooms = more steps needed)
        "reward_type": "sparse",
        "description": "N10 (10 rooms instead of 6)",
    },
}

# Paths
SCRIPT_DIR = Path(__file__).parent
CODE_DIR = SCRIPT_DIR.parent.parent
EXPERIMENTS_DIR = CODE_DIR / "experiments"
EVAL_DIR = EXPERIMENTS_DIR / "phase2_evaluations"


def get_exp_name(game: str, model: str, seed: int, suffix: str = "") -> str:
    if suffix:
        return f"{game}_{model}_{suffix}_s{seed}"
    return f"{game}_{model}_s{seed}"


# ---------------------------------------------------------------------------
# Environment construction
# ---------------------------------------------------------------------------

def make_eval_env(game: str, condition: str):
    """Create a single evaluation environment.

    Args:
        game: Game name (obstacles, doorkey, multiroom)
        condition: "train" or "test"

    Returns:
        Wrapped MiniGrid env with dual observations and reward shaping.
    """
    import gymnasium as gym
    import minigrid  # noqa: F401 — registers envs
    from hdorl.envs.minigrid_dual_obs_wrapper import make_minigrid_dual_obs_env

    config = TRAIN_ENVS[game] if condition == "train" else TEST_ENVS[game]

    if config.get("env_id") is not None:
        # Registered environment
        return make_minigrid_dual_obs_env(config["env_id"], reward_type=config["reward_type"])
    else:
        # Custom environment (not in registry)
        if config["custom_class"] == "DoorKeyEnv":
            from minigrid.envs.doorkey import DoorKeyEnv
            env = DoorKeyEnv(**config["custom_kwargs"])
        elif config["custom_class"] == "MultiRoomEnv":
            from minigrid.envs.multiroom import MultiRoomEnv
            env = MultiRoomEnv(**config["custom_kwargs"])
        else:
            raise ValueError(f"Unknown custom class: {config['custom_class']}")

        # Apply time limit
        env = gym.wrappers.TimeLimit(env, max_episode_steps=config["max_steps"])

        # Apply reward wrapper
        reward_type = config["reward_type"]
        if reward_type == "dense":
            from hdorl.envs.reward_wrappers import DenseRewardWrapper
            env = DenseRewardWrapper(env)
        elif reward_type == "periodic":
            from hdorl.envs.reward_wrappers import PeriodicRewardWrapper
            env = PeriodicRewardWrapper(env)

        # Apply dual observation wrapper
        from hdorl.envs.minigrid_dual_obs_wrapper import MiniGridDualObsWrapper
        env = MiniGridDualObsWrapper(env)

        return env


# ---------------------------------------------------------------------------
# Model evaluation
# ---------------------------------------------------------------------------

def evaluate_model_on_env(model, env, episodes: int, progress=None, task_id=None):
    """Run deterministic evaluation episodes and return statistics."""
    import numpy as np

    rewards = []
    lengths = []

    for _ in range(episodes):
        obs, _ = env.reset()
        episode_reward = 0.0
        episode_length = 0
        done = False

        while not done:
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, terminated, truncated, info = env.step(action)
            episode_reward += reward
            episode_length += 1
            done = terminated or truncated

        rewards.append(episode_reward)
        lengths.append(episode_length)

        if progress and task_id is not None:
            progress.advance(task_id)

    return {
        "mean_reward": float(np.mean(rewards)),
        "std_reward": float(np.std(rewards)),
        "min_reward": float(np.min(rewards)),
        "max_reward": float(np.max(rewards)),
        "mean_length": float(np.mean(lengths)),
        "episodes": episodes,
    }


def evaluate_seed(game: str, model_type: str, seed: int,
                  episodes: int, device: str,
                  progress=None, episode_task=None,
                  console: Console = None,
                  suffix: str = "") -> dict | None:
    """Evaluate one seed's model on train and test environments."""
    from stable_baselines3 import PPO

    exp_name = get_exp_name(game, model_type, seed, suffix)
    model_path = EXPERIMENTS_DIR / exp_name / "final_model.zip"

    if not model_path.exists():
        if console:
            console.print(f"    [yellow]Seed {seed}: no final_model.zip found[/yellow]")
        return None

    result = {"seed": seed, "model_path": str(model_path)}

    for condition in ["train", "test"]:
        label = f"s{seed} {condition}"
        if progress and episode_task is not None:
            progress.reset(episode_task, total=episodes)
            progress.update(episode_task, description=f"  [cyan]{label}[/cyan]", completed=0)

        env = make_eval_env(game, condition)

        # Load model and update observation spaces to match this env
        # (test envs have different global shapes; AdaptiveAvgPool2d handles
        # the actual tensor shapes, but SB3 validates obs against stored spaces)
        model = PPO.load(str(model_path), device=device)
        model.observation_space = env.observation_space
        model.policy.observation_space = env.observation_space

        eval_result = evaluate_model_on_env(
            model, env, episodes,
            progress=progress, task_id=episode_task,
        )
        env.close()

        result[condition] = eval_result

        if console:
            rew = eval_result["mean_reward"]
            std = eval_result["std_reward"]
            cond_desc = "train-size" if condition == "train" else TEST_ENVS[game]["description"]
            console.print(f"      {cond_desc}: reward={rew:.3f} ± {std:.3f}")

    # Compute generalization gap
    train_score = result["train"]["mean_reward"]
    test_score = result["test"]["mean_reward"]
    if abs(train_score) > 1e-8:
        result["generalization_gap"] = (train_score - test_score) / abs(train_score)
    else:
        result["generalization_gap"] = None

    return result


# ---------------------------------------------------------------------------
# Aggregation
# ---------------------------------------------------------------------------

def evaluate_game_model(game: str, model_type: str, episodes: int, device: str,
                        progress=None, episode_task=None, overall_task=None,
                        console: Console = None,
                        partial: dict = None, output_dir: Path = None,
                        suffix: str = "") -> dict | None:
    """Evaluate all seeds for one game/model combo. Returns aggregated results."""
    import numpy as np

    seed_results = {}

    for seed in SEEDS:
        pkey = get_exp_name(game, model_type, seed, suffix)

        # Resume: skip already-evaluated seeds
        if partial and pkey in partial:
            if console:
                console.print(f"    [dim]Seed {seed} — already evaluated (resuming)[/dim]")
            seed_results[seed] = partial[pkey]
            if progress and overall_task is not None:
                progress.advance(overall_task, 2)  # 2 conditions (train + test)
            continue

        if console:
            console.print(f"    [cyan]Seed {seed}[/cyan]")

        sr = evaluate_seed(
            game, model_type, seed, episodes, device,
            progress=progress, episode_task=episode_task, console=console,
            suffix=suffix,
        )

        if sr is not None:
            seed_results[seed] = sr
            # Save partial results for resume
            if partial is not None and output_dir is not None:
                partial[pkey] = sr
                _save_partial(partial, output_dir)

        if progress and overall_task is not None:
            progress.advance(overall_task, 2)

    if not seed_results:
        return None

    # Aggregate
    gen_gaps = [sr["generalization_gap"] for sr in seed_results.values()
                if sr["generalization_gap"] is not None]
    train_rewards = [sr["train"]["mean_reward"] for sr in seed_results.values()]
    test_rewards = [sr["test"]["mean_reward"] for sr in seed_results.values()]

    return {
        "game": game,
        "model": model_type,
        "train_env": TRAIN_ENVS[game]["env_id"],
        "test_env_description": TEST_ENVS[game]["description"],
        "n_seeds": len(seed_results),
        "seed_results": {str(k): v for k, v in seed_results.items()},
        "aggregate": {
            "mean_train_reward": float(np.mean(train_rewards)),
            "std_train_reward": float(np.std(train_rewards, ddof=1)) if len(train_rewards) > 1 else 0.0,
            "mean_test_reward": float(np.mean(test_rewards)),
            "std_test_reward": float(np.std(test_rewards, ddof=1)) if len(test_rewards) > 1 else 0.0,
            "mean_gen_gap": float(np.mean(gen_gaps)) if gen_gaps else None,
            "std_gen_gap": float(np.std(gen_gaps, ddof=1)) if len(gen_gaps) > 1 else 0.0,
        },
    }


# ---------------------------------------------------------------------------
# Save / Resume helpers
# ---------------------------------------------------------------------------

def _save_partial(partial: dict, output_dir: Path):
    path = output_dir / "_partial_results.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(partial, f, indent=2)


def _load_partial(output_dir: Path) -> dict:
    path = output_dir / "_partial_results.json"
    if path.exists():
        with open(path) as f:
            return json.load(f)
    return {}


def save_results(all_results: list, output_dir: Path):
    """Save evaluation results in JSON, Markdown, and CSV."""
    import numpy as np

    output_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    # --- JSON (full detail) ---
    json_path = output_dir / f"phase2_eval_{timestamp}.json"
    with open(json_path, "w") as f:
        json.dump(all_results, f, indent=2)
    print(f"\nDetailed results: {json_path}")

    # --- Markdown summary ---
    md_path = output_dir / f"phase2_eval_{timestamp}.md"
    with open(md_path, "w") as f:
        f.write("# Phase 2: Cross-Complexity Generalization Evaluation\n\n")
        f.write(f"**Date**: {datetime.now().strftime('%Y-%m-%d %H:%M')}\n\n")

        # Summary table
        f.write("## Summary (Aggregated Across Seeds)\n\n")
        f.write("| Game | Model | N Seeds | Train Reward | Test Reward | Gen. Gap |\n")
        f.write("|------|-------|---------|-------------|-------------|----------|\n")

        for r in all_results:
            if r is None:
                continue
            agg = r["aggregate"]
            n = r["n_seeds"]
            tr = _fmt(agg["mean_train_reward"], agg["std_train_reward"])
            te = _fmt(agg["mean_test_reward"], agg["std_test_reward"])
            gg = _fmt_pct(agg["mean_gen_gap"], agg["std_gen_gap"])
            f.write(f"| {r['game']} | {r['model'].upper()} | {n} | {tr} | {te} | {gg} |\n")

        # Test environment descriptions
        f.write("\n## Test Environments\n\n")
        f.write("| Game | Train Env | Test Env |\n")
        f.write("|------|-----------|----------|\n")
        for r in all_results:
            if r is None:
                continue
            f.write(f"| {r['game']} | {r['train_env']} | {r['test_env_description']} |\n")

        # Per-seed breakdown per game/model
        f.write("\n## Per-Seed Breakdown\n\n")
        for r in all_results:
            if r is None:
                continue
            f.write(f"### {r['game'].title()} — {r['model'].upper()}\n\n")
            f.write("| Seed | Train Reward | Test Reward | Gen. Gap |\n")
            f.write("|------|-------------|-------------|----------|\n")
            for seed_str, sr in sorted(r["seed_results"].items(), key=lambda x: int(x[0])):
                tr = f"{sr['train']['mean_reward']:.3f}"
                te = f"{sr['test']['mean_reward']:.3f}"
                gg = f"{sr['generalization_gap']:.1%}" if sr["generalization_gap"] is not None else "N/A"
                f.write(f"| {seed_str} | {tr} | {te} | {gg} |\n")
            f.write("\n")

    print(f"Summary report: {md_path}")

    # --- CSV (one row per seed) ---
    csv_path = output_dir / f"phase2_eval_{timestamp}.csv"
    with open(csv_path, "w") as f:
        f.write("game,model,seed,train_reward,train_std,test_reward,test_std,"
                "train_length,test_length,gen_gap\n")
        for r in all_results:
            if r is None:
                continue
            for seed_str, sr in r["seed_results"].items():
                gg = f"{sr['generalization_gap']:.6f}" if sr["generalization_gap"] is not None else ""
                f.write(f"{r['game']},{r['model']},{seed_str},"
                        f"{sr['train']['mean_reward']:.6f},{sr['train']['std_reward']:.6f},"
                        f"{sr['test']['mean_reward']:.6f},{sr['test']['std_reward']:.6f},"
                        f"{sr['train']['mean_length']:.2f},{sr['test']['mean_length']:.2f},"
                        f"{gg}\n")
    print(f"CSV data: {csv_path}")

    # Clean up partial results file
    partial_path = output_dir / "_partial_results.json"
    if partial_path.exists():
        partial_path.unlink()


def _fmt(mean, std):
    if mean is None:
        return "N/A"
    if std and std > 0:
        return f"{mean:.3f} ± {std:.3f}"
    return f"{mean:.3f}"


def _fmt_pct(mean, std):
    if mean is None:
        return "N/A"
    if std and std > 0:
        return f"{mean:.1%} ± {std:.1%}"
    return f"{mean:.1%}"


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Phase 2 cross-complexity generalization evaluation",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--game", type=str, choices=GAMES,
                        help="Evaluate only this game")
    parser.add_argument("--model", type=str, choices=MODELS,
                        help="Evaluate only this model type")
    parser.add_argument("--episodes", type=int, default=EPISODES_PER_CONDITION,
                        help=f"Episodes per condition (default: {EPISODES_PER_CONDITION})")
    parser.add_argument("--device", type=str, default="cuda",
                        help="Device: cuda, cpu, auto")
    parser.add_argument("--output-dir", type=str, default=str(EVAL_DIR),
                        help=f"Output directory (default: {EVAL_DIR})")
    parser.add_argument("--dry-run", action="store_true",
                        help="Preview what would be evaluated")
    parser.add_argument("--suffix", type=str, default="",
                        help="Experiment name suffix (e.g. 'rewdoor_deep' for doorkey_{model}_rewdoor_deep_s{seed})")
    parser.add_argument("--test-size", type=int, default=None,
                        help="Override test grid size for doorkey (e.g. 64 for 64x64)")

    args = parser.parse_args()

    games = [args.game] if args.game else GAMES
    models = [args.model] if args.model else MODELS
    suffix = args.suffix

    # Override test size if specified
    if args.test_size and "doorkey" in games:
        sz = args.test_size
        TEST_ENVS["doorkey"] = {
            "env_id": None,
            "custom_class": "DoorKeyEnv",
            "custom_kwargs": {"size": sz},
            "max_steps": 10 * sz * sz,
            "reward_type": "periodic",
            "description": f"{sz}x{sz} grid ({(sz//16)**2}x search space)",
        }

    console = Console()
    output_dir = Path(args.output_dir)

    # --- Dry run ---
    if args.dry_run:
        console.print("\n[bold]Phase 2 Evaluation — Dry Run[/bold]\n")
        total = 0
        for game in games:
            for model_type in models:
                available = sum(
                    1 for s in SEEDS
                    if (EXPERIMENTS_DIR / get_exp_name(game, model_type, s, suffix) / "final_model.zip").exists()
                )
                total += available
                console.print(
                    f"  {game}/{model_type}: {available}/{len(SEEDS)} models found  "
                    f"→ {available * 2 * args.episodes} episodes "
                    f"(train-size: {TRAIN_ENVS[game]['env_id']}, "
                    f"test: {TEST_ENVS[game]['description']})"
                )
        console.print(f"\n  Total: {total} models, {total * 2 * args.episodes} episodes")
        return

    # --- Full evaluation ---
    console.print("\n[bold]Phase 2: Cross-Complexity Generalization Evaluation[/bold]\n")

    # Count total work
    total_conditions = 0
    for game in games:
        for model_type in models:
            available = sum(
                1 for s in SEEDS
                if (EXPERIMENTS_DIR / get_exp_name(game, model_type, s, suffix) / "final_model.zip").exists()
            )
            total_conditions += available * 2  # train + test per seed

    partial = _load_partial(output_dir)

    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        BarColumn(),
        MofNCompleteColumn(),
        TimeElapsedColumn(),
        TimeRemainingColumn(),
        console=console,
    ) as progress:
        overall_task = progress.add_task(
            "[bold green]Overall", total=total_conditions,
        )
        episode_task = progress.add_task(
            "  [cyan]...", total=args.episodes, visible=True,
        )

        all_results = []

        for game in games:
            for model_type in models:
                console.print(f"\n  [bold]{game} / {model_type.upper()}[/bold]")

                result = evaluate_game_model(
                    game, model_type, args.episodes, args.device,
                    progress=progress, episode_task=episode_task,
                    overall_task=overall_task, console=console,
                    partial=partial, output_dir=output_dir,
                    suffix=suffix,
                )
                all_results.append(result)

    # Save results
    valid_results = [r for r in all_results if r is not None]
    if valid_results:
        save_results(valid_results, output_dir)

        # Print summary table
        console.print()
        table = Table(title="Phase 2 Generalization Results", box=box.ROUNDED)
        table.add_column("Game", style="bold")
        table.add_column("Model", style="cyan")
        table.add_column("Train Reward")
        table.add_column("Test Reward")
        table.add_column("Gen. Gap", style="bold")

        for r in valid_results:
            agg = r["aggregate"]
            gg = f"{agg['mean_gen_gap']:.1%}" if agg["mean_gen_gap"] is not None else "N/A"
            table.add_row(
                r["game"],
                r["model"].upper(),
                f"{agg['mean_train_reward']:.3f} ± {agg['std_train_reward']:.3f}",
                f"{agg['mean_test_reward']:.3f} ± {agg['std_test_reward']:.3f}",
                gg,
            )
        console.print(table)
    else:
        console.print("[red]No models found to evaluate.[/red]")


if __name__ == "__main__":
    main()
