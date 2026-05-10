#!/usr/bin/env python
"""
Analyze Phase 1 training results: aggregate metrics and generate plots.

Features:
    - Aggregates results across seeds
    - Generates learning curves (TensorBoard → matplotlib)
    - Computes statistical significance (t-tests)
    - Outputs summary tables and plots

Usage:
    python scripts/phase1/analyze_results.py                    # Analyze all completed experiments
    python scripts/phase1/analyze_results.py --game zelda       # Analyze specific game
    python scripts/phase1/analyze_results.py --plot             # Generate plots
    python scripts/phase1/analyze_results.py --quick            # Quick stats from results.md only
"""

import argparse
import os
import sys
from pathlib import Path
from datetime import datetime
import json
import re
from typing import Optional

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

# Configuration
GAMES = ["aliens", "zelda", "sokoban"]
MODELS = ["dorl", "hdorl"]
SEEDS = [42, 123, 456, 789, 1000]

# Paths
SCRIPT_DIR = Path(__file__).parent          # scripts/phase1/
CODE_DIR = SCRIPT_DIR.parent.parent          # code/
EXPERIMENTS_DIR = CODE_DIR / "experiments"
ANALYSIS_DIR = EXPERIMENTS_DIR / "analysis"


def get_exp_name(game: str, model: str, seed: int) -> str:
    """Generate consistent experiment name."""
    return f"{game}_{model}_s{seed}"


def parse_results_md(results_path: Path) -> dict:
    """Parse results.md file to extract metrics."""
    try:
        content = results_path.read_text()
        metrics = {}
        
        # Parse key-value pairs from markdown tables
        for line in content.split("\n"):
            if "|" in line and "---" not in line:
                parts = [p.strip() for p in line.split("|")]
                if len(parts) >= 3:
                    key = parts[1].lower().replace(" ", "_").replace("(", "").replace(")", "")
                    value = parts[2]
                    
                    # Try to parse as number
                    try:
                        if "." in value or "e" in value.lower():
                            metrics[key] = float(value.replace(",", ""))
                        else:
                            metrics[key] = int(value.replace(",", ""))
                    except ValueError:
                        metrics[key] = value
        
        return metrics
    except Exception as e:
        return {"error": str(e)}


def collect_experiment_results(games: Optional[list] = None, models: Optional[list] = None) -> dict:
    """Collect all experiment results organized by game and model."""
    games = games or GAMES
    models = models or MODELS
    
    results = {}
    
    for game in games:
        results[game] = {}
        for model in models:
            results[game][model] = {
                "seeds": {},
                "completed": 0,
                "failed": 0,
            }
            
            for seed in SEEDS:
                exp_name = get_exp_name(game, model, seed)
                exp_dir = EXPERIMENTS_DIR / exp_name
                results_path = exp_dir / "results.md"
                
                if results_path.exists():
                    metrics = parse_results_md(results_path)
                    if "error" not in metrics:
                        results[game][model]["seeds"][seed] = metrics
                        if metrics.get("status") == "Completed":
                            results[game][model]["completed"] += 1
                        else:
                            results[game][model]["failed"] += 1
                    else:
                        results[game][model]["failed"] += 1
    
    return results


def compute_aggregates(results: dict) -> dict:
    """Compute mean/std aggregates across seeds."""
    import numpy as np
    
    aggregates = {}
    
    for game, game_data in results.items():
        aggregates[game] = {}
        
        for model, model_data in game_data.items():
            seeds_data = model_data["seeds"]
            
            if not seeds_data:
                aggregates[game][model] = None
                continue
            
            # Collect numeric metrics across seeds
            metric_values = {}
            for seed, metrics in seeds_data.items():
                for key, value in metrics.items():
                    if isinstance(value, (int, float)) and key not in ["seed", "level", "timesteps"]:
                        if key not in metric_values:
                            metric_values[key] = []
                        metric_values[key].append(value)
            
            # Compute mean/std
            agg = {
                "n_seeds": len(seeds_data),
                "completed": model_data["completed"],
            }
            
            for key, values in metric_values.items():
                if len(values) > 0:
                    agg[f"{key}_mean"] = float(np.mean(values))
                    agg[f"{key}_std"] = float(np.std(values))
                    agg[f"{key}_min"] = float(np.min(values))
                    agg[f"{key}_max"] = float(np.max(values))
            
            aggregates[game][model] = agg
    
    return aggregates


def run_statistical_tests(results: dict) -> dict:
    """Run t-tests comparing DORL vs HDORL for each game."""
    from scipy import stats
    import numpy as np
    
    tests = {}
    
    for game, game_data in results.items():
        dorl_data = game_data.get("dorl", {}).get("seeds", {})
        hdorl_data = game_data.get("hdorl", {}).get("seeds", {})
        
        if len(dorl_data) < 2 or len(hdorl_data) < 2:
            tests[game] = {"error": "Not enough seeds for statistical test"}
            continue
        
        # Extract final rewards
        dorl_rewards = [m.get("final_reward_mean", 0) for m in dorl_data.values() if isinstance(m.get("final_reward_mean"), (int, float))]
        hdorl_rewards = [m.get("final_reward_mean", 0) for m in hdorl_data.values() if isinstance(m.get("final_reward_mean"), (int, float))]
        
        if len(dorl_rewards) < 2 or len(hdorl_rewards) < 2:
            tests[game] = {"error": "Not enough reward data for test"}
            continue
        
        # Two-sample t-test (Welch's — does not assume equal variance)
        t_stat, p_value = stats.ttest_ind(dorl_rewards, hdorl_rewards, equal_var=False)
        
        # Effect size (Cohen's d with pooled SD using Hedges-style denominator)
        n1, n2 = len(dorl_rewards), len(hdorl_rewards)
        pooled_std = np.sqrt(
            ((n1 - 1) * np.std(dorl_rewards, ddof=1)**2 + (n2 - 1) * np.std(hdorl_rewards, ddof=1)**2)
            / (n1 + n2 - 2)
        )
        cohens_d = (np.mean(hdorl_rewards) - np.mean(dorl_rewards)) / pooled_std if pooled_std > 0 else 0
        
        tests[game] = {
            "dorl_mean": float(np.mean(dorl_rewards)),
            "dorl_std": float(np.std(dorl_rewards)),
            "hdorl_mean": float(np.mean(hdorl_rewards)),
            "hdorl_std": float(np.std(hdorl_rewards)),
            "t_statistic": float(t_stat),
            "p_value": float(p_value),
            "cohens_d": float(cohens_d),
            "significant": bool(p_value < 0.05),
            "winner": "HDORL" if float(np.mean(hdorl_rewards)) > float(np.mean(dorl_rewards)) else "DORL",
        }
    
    return tests


def load_tensorboard_data(exp_dir: Path) -> dict | None:
    """Load learning curves from TensorBoard logs."""
    try:
        from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
        
        tb_dir = exp_dir / "tensorboard"
        if not tb_dir.exists():
            return None
        
        # Find the event file
        event_files = list(tb_dir.glob("events.out.tfevents.*"))
        if not event_files:
            # Check subdirectories
            event_files = list(tb_dir.glob("*/events.out.tfevents.*"))
        
        if not event_files:
            return None
        
        ea = EventAccumulator(str(event_files[0].parent))
        ea.Reload()
        
        data = {}
        for tag in ea.Tags()["scalars"]:
            events = ea.Scalars(tag)
            data[tag] = {
                "steps": [e.step for e in events],
                "values": [e.value for e in events],
            }
        
        return data
    except ImportError:
        return None
    except Exception as e:
        return {"error": str(e)}


def generate_learning_curves(results: dict, output_dir: Path, games: Optional[list] = None):
    """Generate learning curve plots from TensorBoard data."""
    try:
        import matplotlib.pyplot as plt
        import numpy as np
    except ImportError:
        print("matplotlib not installed, skipping plots")
        return
    
    games = games or list(results.keys())
    output_dir.mkdir(parents=True, exist_ok=True)
    
    for game in games:
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        
        for model in MODELS:
            # Collect curves from all seeds
            all_steps = []
            all_rewards = []
            
            for seed in SEEDS:
                exp_name = get_exp_name(game, model, seed)
                exp_dir = EXPERIMENTS_DIR / exp_name
                
                tb_data = load_tensorboard_data(exp_dir)
                if tb_data and "rollout/ep_rew_mean" in tb_data:
                    all_steps.append(tb_data["rollout/ep_rew_mean"]["steps"])
                    all_rewards.append(tb_data["rollout/ep_rew_mean"]["values"])
            
            if not all_rewards:
                continue
            
            # Interpolate to common x-axis
            max_steps = max(max(s) for s in all_steps)
            common_steps = np.linspace(0, max_steps, 100)
            
            interpolated = []
            for steps, rewards in zip(all_steps, all_rewards):
                interp_rewards = np.interp(common_steps, steps, rewards)
                interpolated.append(interp_rewards)
            
            interpolated = np.array(interpolated)
            mean_rewards = np.mean(interpolated, axis=0)
            std_rewards = np.std(interpolated, axis=0)
            
            # Plot with confidence band
            color = "blue" if model == "dorl" else "orange"
            label = model.upper()
            
            axes[0].plot(common_steps, mean_rewards, color=color, label=label)
            axes[0].fill_between(common_steps, mean_rewards - std_rewards, 
                                mean_rewards + std_rewards, color=color, alpha=0.2)
        
        axes[0].set_xlabel("Timesteps")
        axes[0].set_ylabel("Episode Reward (mean)")
        axes[0].set_title(f"{game.title()} - Learning Curves")
        axes[0].legend()
        axes[0].grid(True, alpha=0.3)
        
        # Bar chart comparing final performance
        dorl_data = results[game].get("dorl", {}).get("seeds", {})
        hdorl_data = results[game].get("hdorl", {}).get("seeds", {})
        
        dorl_rewards = [m.get("final_reward_mean", 0) for m in dorl_data.values() if isinstance(m.get("final_reward_mean"), (int, float))]
        hdorl_rewards = [m.get("final_reward_mean", 0) for m in hdorl_data.values() if isinstance(m.get("final_reward_mean"), (int, float))]
        
        if dorl_rewards and hdorl_rewards:
            x = [0, 1]
            heights = [np.mean(dorl_rewards), np.mean(hdorl_rewards)]
            errors = [np.std(dorl_rewards), np.std(hdorl_rewards)]
            colors = ["blue", "orange"]
            
            axes[1].bar(x, heights, yerr=errors, color=colors, capsize=5, alpha=0.7)
            axes[1].set_xticks(x)
            axes[1].set_xticklabels(["DORL", "HDORL"])
            axes[1].set_ylabel("Final Reward (mean ± std)")
            axes[1].set_title(f"{game.title()} - Final Performance")
            axes[1].grid(True, alpha=0.3, axis="y")
        
        plt.tight_layout()
        plot_path = output_dir / f"{game}_comparison.png"
        plt.savefig(plot_path, dpi=150)
        plt.close()
        print(f"  Saved: {plot_path}")


def print_summary(aggregates: dict, tests: Optional[dict] = None):
    """Print summary tables to console."""
    print("\n" + "=" * 70)
    print("EXPERIMENT RESULTS SUMMARY")
    print("=" * 70)
    
    for game, game_data in aggregates.items():
        print(f"\n### {game.upper()} ###")
        print("-" * 50)
        
        for model in MODELS:
            agg = game_data.get(model)
            if agg is None:
                print(f"  {model.upper()}: No data")
                continue
            
            reward_mean = agg.get("final_reward_mean_mean", "N/A")
            reward_std = agg.get("final_reward_mean_std", "N/A")
            n_seeds = agg.get("n_seeds", 0)
            
            if isinstance(reward_mean, float):
                print(f"  {model.upper()}: {reward_mean:.2f} ± {reward_std:.2f} (n={n_seeds})")
            else:
                print(f"  {model.upper()}: {reward_mean} (n={n_seeds})")
        
        if tests and game in tests and "error" not in tests[game]:
            t = tests[game]
            sig = "YES" if t["significant"] else "no"
            print(f"\n  Comparison: {t['winner']} wins (p={t['p_value']:.4f}, d={t['cohens_d']:.2f}, sig={sig})")
    
    print("\n" + "=" * 70)


def save_summary(aggregates: dict, tests: dict, output_dir: Path):
    """Save summary to files."""
    output_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    
    # JSON
    json_path = output_dir / f"analysis_{timestamp}.json"
    with open(json_path, "w") as f:
        json.dump({"aggregates": aggregates, "tests": tests}, f, indent=2)
    print(f"\nJSON results: {json_path}")
    
    # Markdown
    md_path = output_dir / f"analysis_{timestamp}.md"
    with open(md_path, "w") as f:
        f.write("# Phase 1 Training Analysis\n\n")
        f.write(f"**Generated**: {datetime.now().strftime('%Y-%m-%d %H:%M')}\n\n")
        
        f.write("## Final Performance Summary\n\n")
        f.write("| Game | Model | Reward (mean±std) | N Seeds | Better? |\n")
        f.write("|------|-------|-------------------|---------|----------|\n")
        
        for game in aggregates:
            for model in MODELS:
                agg = aggregates[game].get(model)
                if agg is None:
                    continue
                
                reward_mean = agg.get("final_reward_mean_mean", "N/A")
                reward_std = agg.get("final_reward_mean_std", 0)
                n_seeds = agg.get("n_seeds", 0)
                
                reward_str = f"{reward_mean:.2f} ± {reward_std:.2f}" if isinstance(reward_mean, float) else "N/A"
                
                winner = ""
                if tests and game in tests and "winner" in tests[game]:
                    if tests[game]["winner"].lower() == model:
                        winner = "✓" if tests[game]["significant"] else "(↑)"
                
                f.write(f"| {game} | {model.upper()} | {reward_str} | {n_seeds} | {winner} |\n")
        
        f.write("\n## Statistical Tests (HDORL vs DORL)\n\n")
        f.write("| Game | t-statistic | p-value | Cohen's d | Significant? | Winner |\n")
        f.write("|------|-------------|---------|-----------|--------------|--------|\n")
        
        for game, t in tests.items():
            if "error" in t:
                f.write(f"| {game} | - | - | - | {t['error']} | - |\n")
            else:
                sig = "Yes" if t["significant"] else "No"
                f.write(f"| {game} | {t['t_statistic']:.3f} | {t['p_value']:.4f} | {t['cohens_d']:.2f} | {sig} | {t['winner']} |\n")
        
        f.write("\n")
    
    print(f"Markdown report: {md_path}")


def main():
    parser = argparse.ArgumentParser(description="Analyze Phase 1 experiment results")
    parser.add_argument("--game", type=str, choices=GAMES, help="Analyze specific game only")
    parser.add_argument("--plot", action="store_true", help="Generate learning curve plots")
    parser.add_argument("--quick", action="store_true", help="Quick stats from results.md only (no TensorBoard)")
    parser.add_argument("--output-dir", type=str, default=str(ANALYSIS_DIR))
    
    args = parser.parse_args()
    
    games = [args.game] if args.game else GAMES
    
    print("Collecting experiment results...")
    results = collect_experiment_results(games=games)
    
    # Count completed
    total = sum(
        results[g][m]["completed"] + results[g][m]["failed"]
        for g in results for m in results[g]
    )
    completed = sum(results[g][m]["completed"] for g in results for m in results[g])
    print(f"Found {completed}/{total} completed experiments\n")
    
    if completed == 0:
        print("No completed experiments to analyze.")
        return
    
    print("Computing aggregates...")
    aggregates = compute_aggregates(results)
    
    print("Running statistical tests...")
    try:
        tests = run_statistical_tests(results)
    except ImportError:
        print("scipy not installed, skipping statistical tests")
        tests = {}
    
    # Print summary
    print_summary(aggregates, tests)
    
    # Save results
    output_dir = Path(args.output_dir)
    save_summary(aggregates, tests, output_dir)
    
    # Generate plots
    if args.plot and not args.quick:
        print("\nGenerating plots...")
        generate_learning_curves(results, output_dir, games)
    
    print("\nAnalysis complete!")


if __name__ == "__main__":
    main()
