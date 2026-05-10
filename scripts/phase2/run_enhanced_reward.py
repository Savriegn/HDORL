#!/usr/bin/env python
"""
Phase 2b-reward: Enhanced Reward + Deeper Network (DoorKey, ent_coef=0.01, fc_hidden_dim=256).

Uses enhanced PeriodicRewardWrapper with door-opening milestone (+0.5 key, +0.5 door).
Matching DORL's WaterPuzzle approach of rewarding both key pickup and door completion.

Runs 20 experiments: 2 models × 10 seeds × 10M steps.
Naming: doorkey_{model}_rewdoor_deep_s{seed}

Usage:
    python scripts/phase2/run_enhanced_reward.py --dry-run         # Preview
    python scripts/phase2/run_enhanced_reward.py                   # Run all 20
    python scripts/phase2/run_enhanced_reward.py --model hdorl     # Run only HDORL
    python scripts/phase2/run_enhanced_reward.py --group 1         # Run group 1/3
    python scripts/phase2/run_enhanced_reward.py --group 2         # Run group 2/3
    python scripts/phase2/run_enhanced_reward.py --group 3         # Run group 3/3

Triple-tab parallel:
    Tab 1: python scripts/phase2/run_enhanced_reward.py --group 1
    Tab 2: python scripts/phase2/run_enhanced_reward.py --group 2
    Tab 3: python scripts/phase2/run_enhanced_reward.py --group 3
"""

import argparse
import json
import math
import os
import subprocess
import sys
from datetime import datetime
from pathlib import Path

# Configuration
GAME = "doorkey"
ENT_COEF = 0.01
FC_HIDDEN_DIM = 256
MODELS = ["dorl", "hdorl"]
SEEDS = [42, 123, 456, 789, 1000, 2024, 2025, 2026, 3141, 9999]
TIMESTEPS = 10_000_000
NUM_GROUPS = 3

# Paths
SCRIPT_DIR = Path(__file__).parent
SCRIPTS_DIR = SCRIPT_DIR.parent
CODE_DIR = SCRIPTS_DIR.parent
EXPERIMENTS_DIR = CODE_DIR / "experiments"
RUN_LOG = EXPERIMENTS_DIR / "enhanced_reward_run_log.txt"
TRAIN_SCRIPT = SCRIPTS_DIR / "train_minigrid.py"


def get_exp_name(model: str, seed: int) -> str:
    return f"{GAME}_{model}_rewdoor_deep_s{seed}"


def is_completed(exp_name: str) -> bool:
    exp_dir = EXPERIMENTS_DIR / exp_name
    if not exp_dir.exists():
        return False
    progress_file = exp_dir / "progress.json"
    if progress_file.exists():
        try:
            data = json.loads(progress_file.read_text())
            return data.get("completed", False)
        except (json.JSONDecodeError, KeyError):
            pass
    if (exp_dir / "final_model.zip").exists():
        results_file = exp_dir / "results.md"
        if results_file.exists():
            return "| Status | Completed |" in results_file.read_text()
    return False


def log_message(message: str):
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    log_line = f"[{timestamp}] {message}"
    EXPERIMENTS_DIR.mkdir(exist_ok=True)
    with open(RUN_LOG, "a") as f:
        f.write(log_line + "\n")
    print(log_line)


def main():
    parser = argparse.ArgumentParser(
        description="Enhanced Reward + Deeper Network: DoorKey with door-opening milestone"
    )
    parser.add_argument("--dry-run", action="store_true", help="Preview without running")
    parser.add_argument("--model", choices=MODELS, help="Run only this model")
    parser.add_argument("--group", type=int, choices=[1, 2, 3],
                        help="Run only this group (for triple-tab parallel)")
    parser.add_argument("--timesteps", type=int, default=TIMESTEPS)
    args = parser.parse_args()

    models = [args.model] if args.model else MODELS

    # Build run list
    runs = []
    for model in models:
        for seed in SEEDS:
            exp_name = get_exp_name(model, seed)
            runs.append({"exp_name": exp_name, "model": model, "seed": seed})

    # Split into groups for parallel tabs
    if args.group:
        chunk_size = math.ceil(len(runs) / NUM_GROUPS)
        start = (args.group - 1) * chunk_size
        end = min(args.group * chunk_size, len(runs))
        runs = runs[start:end]

    completed = sum(1 for r in runs if is_completed(r["exp_name"]))
    pending = len(runs) - completed

    group_label = f" (group {args.group}/{NUM_GROUPS})" if args.group else ""
    log_message("=" * 60)
    log_message(f"Enhanced Reward + Deeper Network: {GAME}, ent_coef={ENT_COEF}, fc_hidden_dim={FC_HIDDEN_DIM}{group_label}")
    log_message(f"Reward: +0.5 key pickup, +0.5 door opening, terminal goal reward")
    log_message(f"Models: {models}, Seeds: {SEEDS}")
    log_message(f"Runs in this batch: {len(runs)} | Completed: {completed} | Pending: {pending}")
    log_message("=" * 60)

    if args.dry_run:
        for r in runs:
            status = "SKIP (done)" if is_completed(r["exp_name"]) else "WOULD RUN"
            log_message(f"  {status}: {r['exp_name']}")
        return

    if pending == 0:
        log_message("All experiments already completed!")
        return

    # Inhibit sleep
    inhibit_proc = None
    try:
        inhibit_proc = subprocess.Popen(
            ["systemd-inhibit", "--what=idle:sleep", "--who=EnhancedRewardAblation",
             "--why=Training enhanced reward ablation", "sleep", "infinity"],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )
    except FileNotFoundError:
        pass

    successes, failures = 0, 0

    try:
        for i, run_info in enumerate(runs):
            if is_completed(run_info["exp_name"]):
                log_message(f"SKIP {run_info['exp_name']} (already completed)")
                successes += 1
                continue

            log_message(f"\n--- Run {i+1}/{len(runs)}: {run_info['exp_name']} ---")

            cmd = [
                sys.executable, str(TRAIN_SCRIPT),
                "--game", GAME,
                "--model", run_info["model"],
                "--timesteps", str(args.timesteps),
                "--seed", str(run_info["seed"]),
                "--exp-name", run_info["exp_name"],
                "--device", "cuda",
                "--ent-coef", str(ENT_COEF),
                "--fc-hidden-dim", str(FC_HIDDEN_DIM),
            ]

            try:
                result = subprocess.run(cmd, cwd=str(CODE_DIR), timeout=86400)
                if result.returncode == 0:
                    log_message(f"DONE {run_info['exp_name']}")
                    successes += 1
                else:
                    log_message(f"FAILED {run_info['exp_name']} (exit code {result.returncode})")
                    failures += 1
            except subprocess.TimeoutExpired:
                log_message(f"TIMEOUT {run_info['exp_name']}")
                failures += 1
            except Exception as e:
                log_message(f"ERROR {run_info['exp_name']}: {e}")
                failures += 1

    except KeyboardInterrupt:
        log_message("\nInterrupted by user. Re-run to resume (completed runs are skipped).")

    finally:
        if inhibit_proc:
            inhibit_proc.terminate()
            inhibit_proc.wait()

        log_message(f"\n{'='*60}")
        log_message(f"Enhanced Reward + Deeper Network Summary")
        log_message(f"  Successes: {successes}")
        log_message(f"  Failures:  {failures}")
        log_message(f"  Remaining: {len(runs) - successes - failures}")
        log_message(f"{'='*60}")


if __name__ == "__main__":
    main()
