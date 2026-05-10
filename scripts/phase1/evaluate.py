#!/usr/bin/env python
"""
Phase 1b Generalization Evaluation: Test trained models on unseen levels.

This script evaluates ALL trained models (all seeds) on levels 2-4
(training was on levels 0, 1) to measure zero-shot generalization,
following DORL (Hu et al., 2023) protocol.

Features:
    - Evaluates all seeds per game/model combo (proper statistical analysis)
    - Reports mean±std across seeds for generalization gap
    - Evaluates on multiple unseen levels
    - Computes generalization gap: (train_score - test_score) / train_score
    - Saves detailed results in JSON, CSV, and Markdown

Usage:
    python scripts/phase1/evaluate.py                                    # Evaluate all
    python scripts/phase1/evaluate.py --game zelda --model hdorl         # Specific combo
    python scripts/phase1/evaluate.py --episodes 200                     # More episodes
    python scripts/phase1/evaluate.py --levels 1,2,3,4,5                 # Custom levels
"""

from __future__ import annotations

import argparse
import os
import sys
import warnings
from pathlib import Path
from datetime import datetime
import json
import time

from rich.console import Console
from rich.progress import (
    Progress, BarColumn, TextColumn, TimeRemainingColumn,
    TimeElapsedColumn, MofNCompleteColumn, SpinnerColumn,
)
from rich.table import Table
from rich.panel import Panel
from rich.live import Live
from rich import box

warnings.filterwarnings("ignore", category=DeprecationWarning)
warnings.filterwarnings("ignore", category=UserWarning, module="gym")
os.environ["GYM_IGNORE_DEPRECATION_WARNINGS"] = "1"

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

# Configuration
GAMES = ["aliens", "zelda", "sokoban"]
MODELS = ["dorl", "hdorl"]
SEEDS = [42, 123, 456, 789, 1000]
TRAIN_LEVELS = [0, 1]
TEST_LEVELS = [2, 3, 4]
EPISODES_PER_LEVEL = 20

# Paths
SCRIPT_DIR = Path(__file__).parent          # scripts/phase1/
CODE_DIR = SCRIPT_DIR.parent.parent          # code/
EXPERIMENTS_DIR = CODE_DIR / "experiments"
EVAL_DIR = EXPERIMENTS_DIR / "evaluations"
PARTIAL_RESULTS_FILE = EVAL_DIR / "_partial_results.json"


# Module-level suffix for experiment naming (set via --suffix CLI arg)
_EXP_SUFFIX = ""


def get_exp_name(game: str, model: str, seed: int) -> str:
    """Generate consistent experiment name (matching phase1/run.py)."""
    if _EXP_SUFFIX:
        return f"{game}_{model}_{_EXP_SUFFIX}_s{seed}"
    return f"{game}_{model}_s{seed}"


def load_partial_results(output_dir: Path) -> dict:
    """Load partial results from a previous interrupted run."""
    partial_path = Path(output_dir) / "_partial_results.json"
    if partial_path.exists():
        with open(partial_path) as f:
            return json.load(f)
    return {}


def save_partial_results(partial: dict, output_dir: Path):
    """Save partial results for resume support."""
    partial_path = Path(output_dir) / "_partial_results.json"
    partial_path.parent.mkdir(parents=True, exist_ok=True)
    with open(partial_path, "w") as f:
        json.dump(partial, f, indent=2)


def get_partial_key(game: str, model: str, seed: int) -> str:
    """Key for tracking completed seed evaluations."""
    return f"{game}_{model}_s{seed}"


def find_all_models(game: str, model: str) -> list[tuple[Path, int, float | None]]:
    """
    Find all available trained models for a game/model combo.
    Returns list of (model_path, seed, final_reward), sorted by reward descending.
    """
    models = []
    
    for seed in SEEDS:
        exp_name = get_exp_name(game, model, seed)
        exp_dir = EXPERIMENTS_DIR / exp_name
        model_path = exp_dir / "final_model.zip"
        results_path = exp_dir / "results.md"
        
        if not model_path.exists():
            continue
        
        reward = None
        try:
            content = results_path.read_text()
            for line in content.split("\n"):
                if "| Final Reward (mean) |" in line:
                    reward_str = line.split("|")[2].strip()
                    try:
                        reward = float(reward_str)
                    except ValueError:
                        pass
        except Exception:
            pass
        
        models.append((model_path, seed, reward))
    
    # Sort by reward descending (None values last)
    models.sort(key=lambda x: x[2] if x[2] is not None else float("-inf"), reverse=True)
    return models


def evaluate_model(model_path: Path, game: str, level: int, 
                   episodes: int, device: str = "cuda",
                   progress: Progress = None, task_id=None) -> dict | None:
    """
    Evaluate a model on a specific level.
    Returns dict with mean_reward, std_reward, success_rate, mean_length.
    """
    import numpy as np
    import torch
    import io
    import contextlib
    
    @contextlib.contextmanager
    def suppress_stdout_stderr():
        old_stdout, old_stderr = sys.stdout, sys.stderr
        sys.stdout, sys.stderr = io.StringIO(), io.StringIO()
        try:
            yield
        finally:
            sys.stdout, sys.stderr = old_stdout, old_stderr
    
    with suppress_stdout_stderr():
        from stable_baselines3 import PPO
        from hdorl.envs import make_dual_obs_env
    
    # Load model
    model = PPO.load(str(model_path), device=device)
    
    # Create environment for this level
    env = make_dual_obs_env(game, level=level)
    
    # Patch model's observation space to match this level's dimensions.
    # Different levels can have different map sizes (e.g., sokoban levels 2-4).
    # The CNN uses AdaptiveAvgPool2d so it handles variable input — we just
    # need to update the space so SB3's predict() doesn't reject the shape.
    model.observation_space = env.observation_space
    
    rewards = []
    lengths = []
    successes = []
    
    for ep in range(episodes):
        obs, _ = env.reset()
        episode_reward = 0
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
        
        # Check for success (game won)
        success = info.get("is_success", False)
        if "winner" in info:
            success = info["winner"] == "PLAYER_WINS"
        successes.append(float(success))
        
        # Update progress bar
        if progress and task_id is not None:
            progress.advance(task_id)
    
    env.close()
    
    return {
        "mean_reward": float(np.mean(rewards)),
        "std_reward": float(np.std(rewards)),
        "min_reward": float(np.min(rewards)),
        "max_reward": float(np.max(rewards)),
        "success_rate": float(np.mean(successes)),
        "mean_length": float(np.mean(lengths)),
        "episodes": episodes,
    }


def evaluate_seed(model_path: Path, seed: int, game: str,
                  train_reward: float | None, levels: list,
                  episodes: int, device: str,
                  progress: Progress = None, episode_task=None,
                  overall_task=None, console: Console = None) -> dict:
    """Evaluate a single seed's model on all train and test levels."""
    
    result = {
        "seed": seed,
        "model_path": str(model_path),
        "train_reward_from_training": train_reward,
        "levels": {},
    }
    
    all_levels = list(TRAIN_LEVELS) + [l for l in levels if l not in TRAIN_LEVELS]
    
    for level in all_levels:
        is_train = level in TRAIN_LEVELS
        level_type = "train" if is_train else "test"
        
        # Update episode task description and reset
        if progress and episode_task is not None:
            progress.reset(episode_task, total=episodes)
            progress.update(episode_task,
                description=f"  [cyan]s{seed}[/] lvl {level} ({level_type})",
                completed=0)
        
        try:
            eval_result = evaluate_model(
                model_path, game, level, episodes, device,
                progress=progress, task_id=episode_task
            )
            if eval_result is None:
                if console:
                    console.print(f"      Level {level} ({level_type}): [red]failed[/red]")
                continue
            eval_result["is_train"] = is_train
            result["levels"][f"level_{level}"] = eval_result
            
            if console:
                rew = eval_result['mean_reward']
                std = eval_result['std_reward']
                succ = eval_result['success_rate']
                console.print(
                    f"      Level {level} ({level_type}): "
                    f"reward=[bold]{rew:.2f}[/bold] ± {std:.2f}, "
                    f"success={succ:.0%}"
                )
        except Exception as e:
            if console:
                console.print(f"      Level {level} ({level_type}): [red]error: {e}[/red]")
            result["levels"][f"level_{level}"] = {"error": str(e)}
        
        # Advance overall progress (1 level done)
        if progress and overall_task is not None:
            progress.advance(overall_task)
    
    # Compute per-seed generalization gap
    train_scores = [
        result["levels"][f"level_{l}"]["mean_reward"]
        for l in TRAIN_LEVELS
        if f"level_{l}" in result["levels"] and "mean_reward" in result["levels"][f"level_{l}"]
    ]
    test_scores = [
        result["levels"][f"level_{l}"]["mean_reward"]
        for l in levels
        if f"level_{l}" in result["levels"] and "mean_reward" in result["levels"][f"level_{l}"]
           and l not in TRAIN_LEVELS
    ]
    
    avg_train = sum(train_scores) / len(train_scores) if train_scores else 0
    result["avg_train_reward"] = avg_train if train_scores else None
    
    if test_scores and avg_train != 0:
        avg_test = sum(test_scores) / len(test_scores)
        result["avg_test_reward"] = avg_test
        result["generalization_gap"] = (avg_train - avg_test) / abs(avg_train)
    else:
        result["avg_test_reward"] = sum(test_scores) / len(test_scores) if test_scores else None
        result["generalization_gap"] = None
    
    return result


def evaluate_game_model(game: str, model_type: str, levels: list, 
                        episodes: int, device: str,
                        progress: Progress = None, episode_task=None,
                        overall_task=None, console: Console = None,
                        partial: dict = None, output_dir: Path = None) -> dict | None:
    """Evaluate all seeds for a game/model combo, with cross-seed aggregation."""
    import numpy as np
    
    available_models = find_all_models(game, model_type)
    
    if not available_models:
        if console:
            console.print(f"  [yellow]No trained models found for {game}/{model_type}[/yellow]")
        return None
    
    seeds_list = [s for _, s, _ in available_models]
    if console:
        console.print(f"  Found [bold]{len(available_models)}[/bold] seed(s): {seeds_list}")
    
    seed_results = {}
    for model_path, seed, train_reward in available_models:
        pkey = get_partial_key(game, model_type, seed)
        
        # Resume: skip already-completed seeds (but re-evaluate if any levels had errors)
        if partial and pkey in partial:
            prev = partial[pkey]
            has_errors = any(
                "error" in prev.get("levels", {}).get(f"level_{l}", {})
                for l in list(TRAIN_LEVELS) + [l for l in levels if l not in TRAIN_LEVELS]
            )
            if not has_errors:
                if console:
                    console.print(f"    [dim]Seed {seed} \u2014 already evaluated (resuming)[/dim]")
                seed_results[seed] = prev
                # Advance overall progress for the skipped levels
                if progress and overall_task is not None:
                    n_levels = len(TRAIN_LEVELS) + len([l for l in levels if l not in TRAIN_LEVELS])
                    progress.advance(overall_task, n_levels)
                continue
            else:
                if console:
                    console.print(f"    [yellow]Seed {seed} \u2014 re-evaluating (had errors)[/yellow]")
                del partial[pkey]  # Remove stale entry
        
        train_str = f"{train_reward:.2f}" if train_reward is not None else "?"
        if console:
            console.print(f"    [cyan]Seed {seed}[/cyan] (train reward: {train_str})")
        seed_result = evaluate_seed(
            model_path, seed, game, train_reward,
            levels, episodes, device,
            progress=progress, episode_task=episode_task,
            overall_task=overall_task, console=console,
        )
        seed_results[seed] = seed_result
        
        # Save partial results after each seed completes
        if partial is not None and output_dir is not None:
            partial[pkey] = seed_result
            save_partial_results(partial, output_dir)
    
    # Aggregate across seeds
    gen_gaps = [sr["generalization_gap"] for sr in seed_results.values()
                if sr["generalization_gap"] is not None]
    train_rewards = [sr["avg_train_reward"] for sr in seed_results.values()
                     if sr["avg_train_reward"] is not None]
    test_rewards = [sr["avg_test_reward"] for sr in seed_results.values()
                    if sr["avg_test_reward"] is not None]
    
    # Per-level aggregation across seeds
    all_level_keys = set()
    for sr in seed_results.values():
        all_level_keys.update(sr["levels"].keys())
    
    per_level_agg = {}
    for level_key in sorted(all_level_keys):
        level_rewards = []
        level_successes = []
        level_lengths = []
        for sr in seed_results.values():
            ld = sr["levels"].get(level_key, {})
            if "mean_reward" in ld:
                level_rewards.append(ld["mean_reward"])
            if "success_rate" in ld:
                level_successes.append(ld["success_rate"])
            if "mean_length" in ld:
                level_lengths.append(ld["mean_length"])
        
        is_train = any(
            sr["levels"].get(level_key, {}).get("is_train", False)
            for sr in seed_results.values()
        )
        per_level_agg[level_key] = {
            "mean_reward": float(np.mean(level_rewards)) if level_rewards else None,
            "std_reward_across_seeds": float(np.std(level_rewards, ddof=1)) if len(level_rewards) > 1 else 0.0,
            "mean_success_rate": float(np.mean(level_successes)) if level_successes else None,
            "mean_length": float(np.mean(level_lengths)) if level_lengths else None,
            "n_seeds": len(level_rewards),
            "is_train": is_train,
        }
    
    # Find best seed
    best_seed = max(
        seed_results.keys(),
        key=lambda s: seed_results[s].get("avg_train_reward") or float("-inf")
    )
    
    aggregate = {
        "n_seeds": len(seed_results),
        "mean_train_reward": float(np.mean(train_rewards)) if train_rewards else None,
        "std_train_reward": float(np.std(train_rewards, ddof=1)) if len(train_rewards) > 1 else 0.0,
        "mean_test_reward": float(np.mean(test_rewards)) if test_rewards else None,
        "std_test_reward": float(np.std(test_rewards, ddof=1)) if len(test_rewards) > 1 else 0.0,
        "mean_gen_gap": float(np.mean(gen_gaps)) if gen_gaps else None,
        "std_gen_gap": float(np.std(gen_gaps, ddof=1)) if len(gen_gaps) > 1 else 0.0,
        "per_level": per_level_agg,
    }
    
    return {
        "game": game,
        "model": model_type,
        "train_levels": TRAIN_LEVELS,
        "n_seeds_evaluated": len(seed_results),
        "seed_results": {str(k): v for k, v in seed_results.items()},
        "aggregate": aggregate,
        "best_seed": best_seed,
        "best_seed_reward": seed_results[best_seed].get("avg_train_reward"),
    }


def save_results(all_results: list, output_dir: Path):
    """Save evaluation results in multiple formats (per-seed + aggregate)."""
    output_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    
    # Save JSON (full details)
    json_path = output_dir / f"evaluation_{timestamp}.json"
    with open(json_path, "w") as f:
        json.dump(all_results, f, indent=2)
    print(f"\nDetailed results: {json_path}")
    
    # Save Markdown summary
    md_path = output_dir / f"evaluation_{timestamp}.md"
    with open(md_path, "w") as f:
        f.write("# Phase 1b: Generalization Evaluation Results\n\n")
        f.write(f"**Date**: {datetime.now().strftime('%Y-%m-%d %H:%M')}\n\n")
        
        # Aggregate summary table
        f.write("## Summary (Aggregated Across Seeds)\n\n")
        f.write("| Game | Model | N Seeds | Train Reward | Test Reward | Gen. Gap | Train Success | Test Success |\n")
        f.write("|------|-------|---------|-------------|-------------|----------|---------------|-------------|\n")
        
        for r in all_results:
            if r is None:
                continue
            
            agg = r["aggregate"]
            n = agg["n_seeds"]
            
            train_rew = _fmt_mean_std(agg["mean_train_reward"], agg["std_train_reward"])
            test_rew = _fmt_mean_std(agg["mean_test_reward"], agg["std_test_reward"])
            gen_gap = _fmt_mean_std_pct(agg["mean_gen_gap"], agg["std_gen_gap"])
            
            # Average success rates across train/test levels
            train_succs = [
                agg["per_level"][k]["mean_success_rate"]
                for k in agg["per_level"]
                if agg["per_level"][k]["is_train"] and agg["per_level"][k]["mean_success_rate"] is not None
            ]
            test_succs = [
                agg["per_level"][k]["mean_success_rate"]
                for k in agg["per_level"]
                if not agg["per_level"][k]["is_train"] and agg["per_level"][k]["mean_success_rate"] is not None
            ]
            train_succ = f"{sum(train_succs)/len(train_succs):.1%}" if train_succs else "N/A"
            test_succ = f"{sum(test_succs)/len(test_succs):.1%}" if test_succs else "N/A"
            
            f.write(f"| {r['game']} | {r['model'].upper()} | {n} | {train_rew} | {test_rew} | {gen_gap} | {train_succ} | {test_succ} |\n")
        
        # Per-game/model detailed sections
        f.write("\n## Detailed Results\n\n")
        for r in all_results:
            if r is None:
                continue
            f.write(f"### {r['game'].title()} - {r['model'].upper()}\n\n")
            f.write(f"- Seeds evaluated: {r['n_seeds_evaluated']}\n")
            f.write(f"- Best seed: {r['best_seed']} (train reward: {r['best_seed_reward']:.2f})\n\n")
            
            # Per-level aggregate table
            f.write("#### Per-Level Results (mean ± std across seeds)\n\n")
            f.write("| Level | Type | Mean Reward | Std Across Seeds | Success Rate | Mean Length | N Seeds |\n")
            f.write("|-------|------|-------------|-----------------|--------------|-------------|--------|\n")
            
            agg = r["aggregate"]
            for level_key in sorted(agg["per_level"].keys()):
                ld = agg["per_level"][level_key]
                level_type = "Train" if ld["is_train"] else "Test"
                rew = f"{ld['mean_reward']:.2f}" if ld["mean_reward"] is not None else "N/A"
                std = f"{ld['std_reward_across_seeds']:.2f}" if ld["std_reward_across_seeds"] else "N/A"
                succ = f"{ld['mean_success_rate']:.1%}" if ld["mean_success_rate"] is not None else "N/A"
                length = f"{ld['mean_length']:.1f}" if ld["mean_length"] is not None else "N/A"
                f.write(f"| {level_key} | {level_type} | {rew} | {std} | {succ} | {length} | {ld['n_seeds']} |\n")
            
            # Per-seed breakdown
            f.write(f"\n#### Per-Seed Breakdown\n\n")
            f.write("| Seed | Train Reward | Test Reward | Gen. Gap |\n")
            f.write("|------|-------------|-------------|----------|\n")
            
            for seed_str, sr in sorted(r["seed_results"].items(), key=lambda x: int(x[0])):
                train_r = f"{sr['avg_train_reward']:.2f}" if sr["avg_train_reward"] is not None else "N/A"
                test_r = f"{sr['avg_test_reward']:.2f}" if sr["avg_test_reward"] is not None else "N/A"
                gap = f"{sr['generalization_gap']:.1%}" if sr["generalization_gap"] is not None else "N/A"
                f.write(f"| {seed_str} | {train_r} | {test_r} | {gap} |\n")
            
            f.write("\n")
    
    print(f"Summary report: {md_path}")
    
    # Save CSV for easy analysis (one row per seed × level)
    csv_path = output_dir / f"evaluation_{timestamp}.csv"
    with open(csv_path, "w") as f:
        f.write("game,model,seed,level,is_train,mean_reward,std_reward,success_rate,mean_length\n")
        for r in all_results:
            if r is None:
                continue
            for seed_str, sr in r["seed_results"].items():
                for level_key, level_data in sr["levels"].items():
                    if "error" in level_data:
                        continue
                    is_train = 1 if level_data.get("is_train", False) else 0
                    f.write(f"{r['game']},{r['model']},{seed_str},{level_key},{is_train},"
                            f"{level_data['mean_reward']:.4f},{level_data['std_reward']:.4f},"
                            f"{level_data['success_rate']:.4f},{level_data['mean_length']:.2f}\n")
    
    print(f"CSV data: {csv_path}")


def _fmt_mean_std(mean, std):
    """Format mean ± std, handling None values."""
    if mean is None:
        return "N/A"
    if std and std > 0:
        return f"{mean:.2f} ± {std:.2f}"
    return f"{mean:.2f}"


def _fmt_mean_std_pct(mean, std):
    """Format mean ± std as percentage, handling None values."""
    if mean is None:
        return "N/A"
    if std and std > 0:
        return f"{mean:.1%} ± {std:.1%}"
    return f"{mean:.1%}"


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate trained models on unseen levels (Phase 1b)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--game", type=str, choices=GAMES,
                        help="Evaluate only this game")
    parser.add_argument("--model", type=str, choices=MODELS,
                        help="Evaluate only this model type")
    parser.add_argument("--levels", type=str, default="2,3,4",
                        help="Comma-separated test levels (default: 2,3,4)")
    parser.add_argument("--episodes", type=int, default=EPISODES_PER_LEVEL,
                        help=f"Episodes per level (default: {EPISODES_PER_LEVEL})")
    parser.add_argument("--device", type=str, default="cuda",
                        help="Device: cuda, cpu, or auto")
    parser.add_argument("--output-dir", type=str, default=None,
                        help=f"Output directory (default: {EVAL_DIR})")
    parser.add_argument("--suffix", type=str, default="",
                        help="Experiment name suffix (e.g., 'ent01' for zelda_dorl_ent01_s42)")
    
    args = parser.parse_args()
    
    # Set the module-level suffix so get_exp_name uses it
    global _EXP_SUFFIX
    _EXP_SUFFIX = args.suffix
    
    # Default output-dir includes suffix to keep results separate
    if args.output_dir is None:
        if args.suffix:
            args.output_dir = str(EVAL_DIR / args.suffix)
        else:
            args.output_dir = str(EVAL_DIR)
    
    # Parse levels
    test_levels = [int(l.strip()) for l in args.levels.split(",")]
    
    games = [args.game] if args.game else GAMES
    models = [args.model] if args.model else MODELS
    
    # Calculate total work units for progress bar
    # Count actual available models
    total_level_evals = 0
    n_levels_per_seed = len(TRAIN_LEVELS) + len([l for l in test_levels if l not in TRAIN_LEVELS])
    for game in games:
        for model_type in models:
            available = find_all_models(game, model_type)
            total_level_evals += len(available) * n_levels_per_seed
    
    total_episodes = total_level_evals * args.episodes
    
    console = Console()
    
    console.print(Panel.fit(
        f"[bold]Games:[/bold]          {games}\n"
        f"[bold]Models:[/bold]         {models}\n"
        f"[bold]Train levels:[/bold]   {TRAIN_LEVELS}\n"
        f"[bold]Test levels:[/bold]    {test_levels}\n"
        f"[bold]Episodes/level:[/bold] {args.episodes}\n"
        f"[bold]Device:[/bold]         {args.device}\n"
        f"[bold]Total:[/bold]          {total_level_evals} level evals, {total_episodes} episodes",
        title="PHASE 1b: GENERALIZATION EVALUATION",
        border_style="blue",
    ))
    
    all_results = []
    output_dir = Path(args.output_dir)
    
    # Load partial results from previous interrupted run
    partial = load_partial_results(output_dir)
    if partial:
        n_resumed = len(partial)
        console.print(f"[bold yellow]Resuming:[/bold yellow] found {n_resumed} completed seed evaluation(s) from previous run")
    
    with Progress(
        SpinnerColumn(),
        TextColumn("[bold blue]{task.description}"),
        BarColumn(bar_width=30),
        MofNCompleteColumn(),
        TextColumn("\u2022"),
        TimeElapsedColumn(),
        TextColumn("\u2022"),
        TimeRemainingColumn(),
        console=console,
        expand=False,
    ) as progress:
        # Overall progress: tracks level evaluations completed
        overall_task = progress.add_task(
            "Overall", total=total_level_evals
        )
        # Episode progress: tracks episodes within current level  
        episode_task = progress.add_task(
            "  Episodes", total=args.episodes, visible=True
        )
        
        for game in games:
            for model_type in models:
                console.print(f"\n[bold green]Evaluating {game} / {model_type.upper()}...[/bold green]")
                result = evaluate_game_model(
                    game, model_type, test_levels, args.episodes, args.device,
                    progress=progress, episode_task=episode_task,
                    overall_task=overall_task, console=console,
                    partial=partial, output_dir=output_dir,
                )
                all_results.append(result)
    
    # Save results and clean up partial file
    save_results(all_results, output_dir)
    
    # Remove partial results file on successful completion
    partial_path = output_dir / "_partial_results.json"
    if partial_path.exists():
        partial_path.unlink()
        console.print("[dim]Cleaned up partial results file[/dim]")
    
    # Print summary comparison using Rich table
    console.print()
    summary_table = Table(
        title="Generalization Comparison Summary",
        box=box.ROUNDED,
        title_style="bold white",
    )
    summary_table.add_column("Game", style="cyan")
    summary_table.add_column("DORL Gen. Gap", justify="center")
    summary_table.add_column("HDORL Gen. Gap", justify="center")
    summary_table.add_column("Better", justify="center", style="bold")
    
    for game in games:
        game_results = [r for r in all_results if r and r["game"] == game]
        dorl = next((r for r in game_results if r["model"] == "dorl"), None)
        hdorl = next((r for r in game_results if r["model"] == "hdorl"), None)
        
        dorl_agg = dorl["aggregate"] if dorl else None
        hdorl_agg = hdorl["aggregate"] if hdorl else None
        
        dorl_str = _fmt_mean_std_pct(
            dorl_agg["mean_gen_gap"], dorl_agg["std_gen_gap"]
        ) if dorl_agg and dorl_agg["mean_gen_gap"] is not None else "N/A"
        
        hdorl_str = _fmt_mean_std_pct(
            hdorl_agg["mean_gen_gap"], hdorl_agg["std_gen_gap"]
        ) if hdorl_agg and hdorl_agg["mean_gen_gap"] is not None else "N/A"
        
        winner = ""
        if (dorl_agg and hdorl_agg and 
            dorl_agg["mean_gen_gap"] is not None and 
            hdorl_agg["mean_gen_gap"] is not None):
            if hdorl_agg["mean_gen_gap"] < dorl_agg["mean_gen_gap"]:
                winner = "[green]HDORL[/green]"
            elif dorl_agg["mean_gen_gap"] < hdorl_agg["mean_gen_gap"]:
                winner = "[yellow]DORL[/yellow]"
            else:
                winner = "Tie"
        
        summary_table.add_row(game, dorl_str, hdorl_str, winner)
    
    console.print(summary_table)
    console.print()
    console.print("[dim]Lower generalization gap is better (negative means test > train)[/dim]")


if __name__ == "__main__":
    main()
