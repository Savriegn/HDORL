#!/usr/bin/env python
"""
Subgoal-Zeroed Ablation: Does the Worker actually use the Manager's subgoal?

Evaluates trained HDORL models in two modes:
  1. Normal:  forward() runs as trained
  2. Zeroed:  subgoal vector is replaced with zeros before concatenation

If performance is unchanged → Worker ignores subgoal (hierarchy bypassed).
If performance drops → Worker relies on subgoal (hierarchy contributes).

Tests on both train-size (16×16) and test-size (32×32) to check whether
subgoal contribution differs between familiar and novel environments.

Usage:
    python scripts/phase2/eval_zero_subgoal.py                    # All 10 seeds
    python scripts/phase2/eval_zero_subgoal.py --seed 42          # Single seed
    python scripts/phase2/eval_zero_subgoal.py --dry-run           # Preview plan
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import warnings
from datetime import datetime
from pathlib import Path

import numpy as np
import torch

warnings.filterwarnings("ignore", category=DeprecationWarning)
warnings.filterwarnings("ignore", category=UserWarning, module="gym")

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

SEEDS = [42, 123, 456, 789, 1000, 2024, 2025, 2026, 3141, 9999]
EPISODES = 20  # Match existing eval protocol
SUFFIX = "rewdoor_deep"
GAME = "doorkey"

CODE_DIR = Path(__file__).parent.parent.parent
EXPERIMENTS_DIR = CODE_DIR / "experiments"


def get_model_path(seed: int) -> Path:
    exp_name = f"{GAME}_hdorl_{SUFFIX}_s{seed}"
    return EXPERIMENTS_DIR / exp_name / "final_model.zip"


# ---------------------------------------------------------------------------
# Environment construction (same as evaluate.py)
# ---------------------------------------------------------------------------

def make_doorkey_env(size: int):
    """Create a DoorKey environment with dual-obs wrapper."""
    import gymnasium as gym
    import minigrid  # noqa: F401
    from minigrid.envs.doorkey import DoorKeyEnv
    from hdorl.envs.reward_wrappers import PeriodicRewardWrapper
    from hdorl.envs.minigrid_dual_obs_wrapper import MiniGridDualObsWrapper

    env = DoorKeyEnv(size=size)
    env = gym.wrappers.TimeLimit(env, max_episode_steps=10 * size * size)
    env = PeriodicRewardWrapper(env)
    env = MiniGridDualObsWrapper(env)
    return env


# ---------------------------------------------------------------------------
# Subgoal zeroing hook
# ---------------------------------------------------------------------------

def patch_zero_subgoal(model):
    """Monkey-patch the HDORL extractor to zero the subgoal in forward().

    Replaces the extractor's forward() with a version that runs the Manager
    but replaces its output with zeros before concatenation. This preserves
    the gradient graph shape (same tensor dimensions) but removes all
    Manager information.
    """
    extractor = model.policy.features_extractor
    original_forward = extractor.forward

    def zeroed_forward(observations):
        global_obs = observations["global"].float()
        local_obs = observations["local"].float()

        # Manager runs but output is zeroed
        manager_conv = extractor.manager_cnn(global_obs)
        subgoal = extractor.manager_fc(manager_conv)
        subgoal = torch.zeros_like(subgoal)  # <-- THE INTERVENTION

        # Worker runs normally
        worker_conv = extractor.worker_cnn(local_obs)
        worker_features = extractor.worker_fc(worker_conv)

        combined = torch.cat([worker_features, subgoal], dim=-1)
        return extractor.combined_fc(combined)

    extractor.forward = zeroed_forward
    return original_forward  # Return so we can restore it


def restore_forward(model, original_forward):
    """Restore original forward() after zeroed evaluation."""
    model.policy.features_extractor.forward = original_forward


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------

def evaluate_episodes(model, env, episodes: int, progress=None, task_id=None) -> dict:
    """Run deterministic evaluation episodes."""
    rewards = []
    for _ in range(episodes):
        obs, _ = env.reset()
        ep_reward = 0.0
        done = False
        while not done:
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, terminated, truncated, _ = env.step(action)
            ep_reward += reward
            done = terminated or truncated
        rewards.append(ep_reward)
        if progress and task_id is not None:
            progress.advance(task_id)

    return {
        "mean": float(np.mean(rewards)),
        "std": float(np.std(rewards)),
        "rewards": rewards,
    }


def evaluate_seed(seed: int, episodes: int, device: str,
                  progress=None, task_id=None) -> dict | None:
    """Evaluate one seed: normal vs zeroed, on 16×16 and 32×32."""
    from stable_baselines3 import PPO

    model_path = get_model_path(seed)
    if not model_path.exists():
        print(f"  Seed {seed}: model not found at {model_path}")
        return None

    result = {"seed": seed}

    for size, label in [(16, "16x16"), (32, "32x32")]:
        env = make_doorkey_env(size)

        # Load fresh model for each size (obs space patching)
        model = PPO.load(str(model_path), device=device)
        model.observation_space = env.observation_space
        model.policy.observation_space = env.observation_space

        # --- Normal evaluation ---
        normal = evaluate_episodes(model, env, episodes, progress, task_id)

        # --- Zeroed subgoal evaluation ---
        original_fwd = patch_zero_subgoal(model)
        zeroed = evaluate_episodes(model, env, episodes, progress, task_id)
        restore_forward(model, original_fwd)

        env.close()

        # Compute difference
        diff = normal["mean"] - zeroed["mean"]
        pct_drop = (diff / normal["mean"] * 100) if abs(normal["mean"]) > 1e-8 else 0.0

        result[label] = {
            "normal": {"mean": normal["mean"], "std": normal["std"]},
            "zeroed": {"mean": zeroed["mean"], "std": zeroed["std"]},
            "diff": diff,
            "pct_drop": pct_drop,
        }

    return result


# ---------------------------------------------------------------------------
# Statistical analysis
# ---------------------------------------------------------------------------

def analyze_results(results: list[dict]):
    """Print statistical summary and run paired tests."""
    from scipy import stats

    print("\n" + "=" * 72)
    print("SUBGOAL-ZEROED ABLATION RESULTS")
    print("=" * 72)

    for size_label in ["16x16", "32x32"]:
        print(f"\n{'─' * 36}")
        print(f"  DoorKey {size_label}")
        print(f"{'─' * 36}")
        print(f"  {'Seed':>6}  {'Normal':>10}  {'Zeroed':>10}  {'Diff':>8}  {'Drop%':>7}")

        normal_means = []
        zeroed_means = []

        for r in results:
            d = r[size_label]
            n = d["normal"]["mean"]
            z = d["zeroed"]["mean"]
            diff = d["diff"]
            pct = d["pct_drop"]
            normal_means.append(n)
            zeroed_means.append(z)

            marker = " ***" if abs(pct) > 10 else " *" if abs(pct) > 5 else ""
            print(f"  {r['seed']:>6}  {n:>10.3f}  {z:>10.3f}  {diff:>+8.3f}  {pct:>+6.1f}%{marker}")

        normal_arr = np.array(normal_means)
        zeroed_arr = np.array(zeroed_means)

        print(f"\n  {'Mean':>6}  {normal_arr.mean():>10.3f}  {zeroed_arr.mean():>10.3f}  "
              f"{(normal_arr - zeroed_arr).mean():>+8.3f}  "
              f"{((normal_arr - zeroed_arr).mean() / normal_arr.mean() * 100 if abs(normal_arr.mean()) > 1e-8 else 0):>+6.1f}%")
        print(f"  {'Std':>6}  {normal_arr.std(ddof=1):>10.3f}  {zeroed_arr.std(ddof=1):>10.3f}")

        # Paired t-test (two-tailed: are they different?)
        if len(normal_means) >= 3:
            t_stat, p_two = stats.ttest_rel(normal_means, zeroed_means)
            wilcoxon_stat, wilcoxon_p = stats.wilcoxon(normal_means, zeroed_means)

            # Cohen's d for paired samples
            diffs = normal_arr - zeroed_arr
            d_z = diffs.mean() / diffs.std(ddof=1) if diffs.std(ddof=1) > 0 else 0

            print(f"\n  Paired t-test:  t={t_stat:.3f}, p={p_two:.4f} (two-tailed)")
            print(f"  Wilcoxon:       W={wilcoxon_stat:.1f}, p={wilcoxon_p:.4f} (two-tailed)")
            print(f"  Cohen's d_z:    {d_z:+.3f}", end="")
            if abs(d_z) < 0.2:
                print(" (negligible)")
            elif abs(d_z) < 0.5:
                print(" (small)")
            elif abs(d_z) < 0.8:
                print(" (medium)")
            else:
                print(" (large)")

            # Verdict — direction-aware
            if p_two < 0.05 and d_z > 0:
                print(f"\n  ✅ VERDICT: Subgoal HELPS — zeroing it significantly hurts performance (d={d_z:+.2f})")
            elif p_two < 0.05 and d_z < 0:
                print(f"\n  ⚠️  VERDICT: Subgoal HURTS — zeroing it significantly improves performance (d={d_z:+.2f})")
            elif p_two < 0.10:
                direction = "helps" if d_z > 0 else "hurts"
                print(f"\n  ⚠️  VERDICT: Marginal evidence subgoal {direction} (p<0.10, d={d_z:+.2f})")
            else:
                print(f"\n  ❌ VERDICT: No significant difference (p={p_two:.3f})")

    # Cross-size comparison
    print(f"\n{'=' * 72}")
    print("CROSS-SIZE COMPARISON")
    print("=" * 72)
    drops_16 = [r["16x16"]["pct_drop"] for r in results]
    drops_32 = [r["32x32"]["pct_drop"] for r in results]
    mean_16 = np.mean(drops_16)
    mean_32 = np.mean(drops_32)
    print(f"  Mean effect at 16×16: {mean_16:+.1f}%  (positive = subgoal helps)")
    print(f"  Mean effect at 32×32: {mean_32:+.1f}%  (positive = subgoal helps)")
    if mean_16 > 5 and mean_32 < -5:
        print("  → CRITICAL: Subgoal HELPS at training size but HURTS at novel size")
        print("    Manager learns size-specific representations that fail to generalize")
    elif mean_16 > 5 and mean_32 > 5:
        print("  → Subgoal helps at both sizes (hierarchy generalizes)")
    elif mean_16 < -5 and mean_32 < -5:
        print("  → Subgoal hurts at both sizes (hierarchy is counterproductive)")
    else:
        print("  → Mixed or negligible effect")


def save_results(results: list[dict], output_dir: Path):
    """Save results as JSON and markdown."""
    output_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    base = f"zero_subgoal_{ts}"

    # --- JSON (machine-readable) ---
    json_path = output_dir / f"{base}.json"
    with open(json_path, "w") as f:
        json.dump({"timestamp": ts, "results": results}, f, indent=2)

    # --- Markdown (human-readable) ---
    md_path = output_dir / f"{base}.md"
    lines = [
        "# Subgoal-Zeroed Ablation Results",
        f"\n**Date**: {datetime.now().strftime('%Y-%m-%d %H:%M')}",
        f"**Seeds**: {len(results)} | **Episodes**: {EPISODES}/condition",
        f"**Game**: DoorKey | **Suffix**: {SUFFIX}",
        "",
    ]

    for size_label in ["16x16", "32x32"]:
        lines.append(f"## DoorKey {size_label}")
        lines.append("")
        lines.append(f"| Seed | Normal | Zeroed | Diff | Drop% |")
        lines.append(f"|-----:|-------:|-------:|-----:|------:|")

        normal_means = []
        zeroed_means = []

        for r in results:
            d = r[size_label]
            n = d["normal"]["mean"]
            z = d["zeroed"]["mean"]
            normal_means.append(n)
            zeroed_means.append(z)
            lines.append(f"| {r['seed']} | {n:.3f} | {z:.3f} | {d['diff']:+.3f} | {d['pct_drop']:+.1f}% |")

        normal_arr = np.array(normal_means)
        zeroed_arr = np.array(zeroed_means)
        mean_diff = (normal_arr - zeroed_arr).mean()
        mean_drop = (mean_diff / normal_arr.mean() * 100) if abs(normal_arr.mean()) > 1e-8 else 0.0
        lines.append(f"| **Mean** | **{normal_arr.mean():.3f}** | **{zeroed_arr.mean():.3f}** | **{mean_diff:+.3f}** | **{mean_drop:+.1f}%** |")
        lines.append("")

        if len(normal_means) >= 3:
            from scipy import stats
            t_stat, p_two = stats.ttest_rel(normal_means, zeroed_means)
            diffs = normal_arr - zeroed_arr
            d_z = diffs.mean() / diffs.std(ddof=1) if diffs.std(ddof=1) > 0 else 0
            lines.append(f"- Paired t-test: t={t_stat:.3f}, p={p_two:.4f} (two-tailed)")
            lines.append(f"- Cohen's d_z: {d_z:+.3f}")

            if p_two < 0.05 and d_z > 0:
                lines.append("- **VERDICT: Subgoal HELPS — zeroing significantly hurts performance**")
            elif p_two < 0.05 and d_z < 0:
                lines.append("- **VERDICT: Subgoal HURTS — zeroing significantly improves performance**")
            elif p_two < 0.10:
                direction = "helps" if d_z > 0 else "hurts"
                lines.append(f"- **VERDICT: Marginal evidence subgoal {direction} (p<0.10)**")
            else:
                lines.append(f"- **VERDICT: No significant difference (p={p_two:.3f})**")
            lines.append("")

    # Cross-size
    drops_16 = [r["16x16"]["pct_drop"] for r in results]
    drops_32 = [r["32x32"]["pct_drop"] for r in results]
    lines.append("## Cross-Size Comparison")
    lines.append(f"- Mean drop at 16×16: {np.mean(drops_16):+.1f}%")
    lines.append(f"- Mean drop at 32×32: {np.mean(drops_32):+.1f}%")

    with open(md_path, "w") as f:
        f.write("\n".join(lines) + "\n")

    return json_path, md_path


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Subgoal-zeroed ablation: does the Worker use the Manager's subgoal?",
    )
    parser.add_argument("--seed", type=int, default=None,
                        help="Evaluate a single seed (default: all 10)")
    parser.add_argument("--episodes", type=int, default=EPISODES,
                        help=f"Episodes per condition (default: {EPISODES})")
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--dry-run", action="store_true",
                        help="Preview what would be evaluated")
    args = parser.parse_args()

    seeds = [args.seed] if args.seed else SEEDS

    # Dry run
    if args.dry_run:
        print("\nSubgoal-Zeroed Ablation — Dry Run\n")
        found = sum(1 for s in seeds if get_model_path(s).exists())
        print(f"  Models: {found}/{len(seeds)} found")
        print(f"  Conditions: 2 modes (normal/zeroed) × 2 sizes (16/32) × {args.episodes} eps")
        print(f"  Total episodes: {found * 4 * args.episodes}")
        for s in seeds:
            p = get_model_path(s)
            status = "✅" if p.exists() else "❌"
            print(f"  {status} Seed {s}: {p}")
        return

    # Run
    from rich.console import Console
    from rich.progress import (
        BarColumn, MofNCompleteColumn, Progress, SpinnerColumn,
        TextColumn, TimeElapsedColumn, TimeRemainingColumn,
    )

    console = Console()
    console.print(f"\n[bold]Subgoal-Zeroed Ablation[/bold] — {len(seeds)} seeds × 2 sizes × {args.episodes} episodes\n")

    available_seeds = [s for s in seeds if get_model_path(s).exists()]
    # 4 conditions per seed × episodes each
    total_episodes = len(available_seeds) * 4 * args.episodes

    results = []
    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        BarColumn(),
        MofNCompleteColumn(),
        TimeElapsedColumn(),
        TimeRemainingColumn(),
        console=console,
        refresh_per_second=4,
    ) as progress:
        task = progress.add_task(
            "[bold green]Evaluating", total=total_episodes
        )

        for seed in available_seeds:
            progress.update(task, description=f"[bold green]Seed {seed}")
            r = evaluate_seed(seed, args.episodes, args.device, progress, task)
            if r is not None:
                results.append(r)
                for label in ["16x16", "32x32"]:
                    d = r[label]
                    console.print(f"  s{seed} {label}: normal={d['normal']['mean']:.3f}, "
                                  f"zeroed={d['zeroed']['mean']:.3f}, "
                                  f"drop={d['pct_drop']:+.1f}%")

    if results:
        analyze_results(results)
        # Save to file
        output_dir = EXPERIMENTS_DIR / "phase2_evaluations"
        json_path, md_path = save_results(results, output_dir)
        console.print(f"\n[bold green]Results saved:[/bold green]")
        console.print(f"  {json_path}")
        console.print(f"  {md_path}")
    else:
        console.print("[red]No models found![/red]")


if __name__ == "__main__":
    main()
