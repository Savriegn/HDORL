#!/usr/bin/env python
"""
Phase 2 Experiment Runner: Resumable, consistently named, and logged.

This script runs all Phase 2 experiments:
    3 games (obstacles, doorkey, multiroom) × 2 models (dorl, hdorl) × 10 seeds = 60 runs

Features:
    - Resumable: Skips completed runs on re-run
    - Consistent naming: obstacles_dorl_s42 format
    - Logged: run_log.txt tracks all progress
    - Sleep inhibit: Prevents system sleep during training
    - Parallel mode: Run all 3 games simultaneously (--parallel)

Usage:
    python scripts/phase2/run.py                       # Run all 60 experiments sequentially
    python scripts/phase2/run.py --parallel             # Run 3 games in parallel (3x faster)
    python scripts/phase2/run.py --dry-run             # Preview what would run
    python scripts/phase2/run.py --game obstacles      # Run only obstacles experiments
    python scripts/phase2/run.py --model hdorl         # Run only HDORL experiments
    python scripts/phase2/run.py --timesteps 100000    # Quick test (100K instead of 10M)
"""

import argparse
import os
import sys
import subprocess
import json
from pathlib import Path
from datetime import datetime

# Configuration
GAMES = ["obstacles", "doorkey", "multiroom"]
MODELS = ["dorl", "hdorl"]
SEEDS = [42, 123, 456, 789, 1000, 2024, 2025, 2026, 3141, 9999]
TIMESTEPS = 10_000_000

# Paths
SCRIPT_DIR = Path(__file__).parent          # scripts/phase2/
SCRIPTS_DIR = SCRIPT_DIR.parent              # scripts/
CODE_DIR = SCRIPTS_DIR.parent                # code/
EXPERIMENTS_DIR = CODE_DIR / "experiments"
RUN_LOG = EXPERIMENTS_DIR / "phase2_run_log.txt"
TRAIN_SCRIPT = SCRIPTS_DIR / "train_minigrid.py"


def get_exp_name(game: str, model: str, seed: int) -> str:
    return f"{game}_{model}_s{seed}"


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

    # Fallback: check for final model
    if (exp_dir / "final_model.zip").exists():
        results_file = exp_dir / "results.md"
        if results_file.exists():
            content = results_file.read_text()
            if "| Status | Completed |" in content:
                return True

    return False


def is_partial(exp_name: str) -> tuple:
    """Check if experiment has partial progress. Returns (is_partial, steps_completed)."""
    exp_dir = EXPERIMENTS_DIR / exp_name

    if not exp_dir.exists():
        return False, 0

    if is_completed(exp_name):
        return False, 0

    progress_file = exp_dir / "progress.json"
    if progress_file.exists():
        try:
            data = json.loads(progress_file.read_text())
            steps = data.get("steps_completed", 0)
            if steps > 0:
                return True, steps
        except (json.JSONDecodeError, KeyError):
            pass

    checkpoint_dir = exp_dir / "checkpoints"
    if checkpoint_dir.is_dir():
        import re
        checkpoints = sorted(
            [f for f in checkpoint_dir.iterdir() if f.suffix == ".zip"],
            key=lambda f: int(''.join(filter(str.isdigit, f.stem)) or '0'),
        )
        if checkpoints:
            match = re.search(r'(\d+)_steps', checkpoints[-1].name)
            if match:
                return True, int(match.group(1))

    return False, 0


def log_message(message: str, also_print: bool = True):
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    log_line = f"[{timestamp}] {message}"

    EXPERIMENTS_DIR.mkdir(exist_ok=True)

    with open(RUN_LOG, "a") as f:
        f.write(log_line + "\n")

    if also_print:
        print(log_line)


def generate_run_list(args) -> list:
    games = [args.game] if args.game else GAMES
    models = [args.model] if args.model else MODELS

    runs = []
    for game in games:
        for model in models:
            for seed in SEEDS:
                runs.append({
                    "exp_name": get_exp_name(game, model, seed),
                    "game": game,
                    "model": model,
                    "seed": seed,
                })

    if args.continue_from:
        try:
            start_idx = next(
                i for i, r in enumerate(runs)
                if r["exp_name"] == args.continue_from
            )
            runs = runs[start_idx:]
            log_message(f"Continuing from {args.continue_from} ({len(runs)} runs remaining)")
        except StopIteration:
            print(f"Error: '{args.continue_from}' not found in run list.")
            sys.exit(1)

    return runs


def run_experiment(exp_info: dict, timesteps: int, dry_run: bool = False, 
                   ent_coef: float = 0.0) -> bool:
    exp_name = exp_info["exp_name"]
    game = exp_info["game"]
    model = exp_info["model"]
    seed = exp_info["seed"]

    if is_completed(exp_name):
        log_message(f"SKIP {exp_name} (already completed)")
        return True

    partial, steps_done = is_partial(exp_name)

    cmd = [
        sys.executable,
        str(TRAIN_SCRIPT),
        "--game", game,
        "--model", model,
        "--timesteps", str(timesteps),
        "--seed", str(seed),
        "--exp-name", exp_name,
        "--device", "cuda",
        "--ent-coef", str(ent_coef),
    ]

    if partial:
        cmd.append("--resume")
        log_message(f"RESUME {exp_name} (from {steps_done:,}/{timesteps:,} steps)")
    else:
        log_message(f"START {exp_name}")

    if dry_run:
        log_message(f"  [DRY RUN] Would run: {' '.join(cmd)}")
        return True

    try:
        result = subprocess.run(
            cmd,
            cwd=str(CODE_DIR),
            timeout=86400,  # 24 hour timeout per run
        )

        if result.returncode == 0:
            log_message(f"DONE {exp_name}")
            return True
        else:
            log_message(f"FAILED {exp_name} (exit code {result.returncode})")
            return False

    except subprocess.TimeoutExpired:
        log_message(f"TIMEOUT {exp_name} (24h limit)")
        return False
    except Exception as e:
        log_message(f"ERROR {exp_name}: {e}")
        return False


def run_parallel(args):
    """Launch 3 game-specific runners as parallel subprocesses."""
    log_message("=" * 60)
    log_message("Phase 2 PARALLEL Runner (3 games simultaneously)")
    log_message("=" * 60)

    model_filter = ["--model", args.model] if args.model else []
    extra_args = []
    if args.timesteps != TIMESTEPS:
        extra_args += ["--timesteps", str(args.timesteps)]
    if args.ent_coef != 0.0:
        extra_args += ["--ent-coef", str(args.ent_coef)]

    # Count total remaining
    for game in GAMES:
        remaining = sum(
            1 for m in (MODELS if not args.model else [args.model])
            for s in SEEDS
            if not is_completed(get_exp_name(game, m, s))
        )
        log_message(f"  {game}: {remaining} runs remaining")

    if args.dry_run:
        log_message("\n[DRY RUN] Would launch 3 parallel processes:")
        for game in GAMES:
            cmd = [sys.executable, str(Path(__file__)), "--game", game] + model_filter + extra_args
            log_message(f"  {' '.join(cmd)}")
        return

    # Launch 3 parallel subprocesses (one per game)
    log_file_dir = EXPERIMENTS_DIR
    log_file_dir.mkdir(exist_ok=True)

    processes = {}
    log_files = {}
    for game in GAMES:
        cmd = [sys.executable, str(Path(__file__)), "--game", game] + model_filter + extra_args
        log_path = log_file_dir / f"phase2_{game}_output.log"
        log_f = open(log_path, "a")
        log_message(f"Launching {game} runner → log: {log_path}")
        proc = subprocess.Popen(
            cmd,
            cwd=str(CODE_DIR),
            stdout=log_f,
            stderr=subprocess.STDOUT,
        )
        processes[game] = proc
        log_files[game] = log_f

    log_message(f"\n{len(processes)} parallel game runners launched.")
    log_message("Monitor progress:")
    for game in GAMES:
        log_message(f"  tail -f experiments/phase2_{game}_output.log")
    log_message(f"  tail -f experiments/phase2_run_log.txt")

    # Wait for all to finish
    try:
        for game, proc in processes.items():
            proc.wait()
            log_files[game].close()
            if proc.returncode == 0:
                log_message(f"PARALLEL DONE: {game} runner completed successfully")
            else:
                log_message(f"PARALLEL FAILED: {game} runner exited with code {proc.returncode}")
    except KeyboardInterrupt:
        log_message("\nParallel runner interrupted — terminating all game runners...")
        for game, proc in processes.items():
            proc.terminate()
        for game, proc in processes.items():
            proc.wait()
            log_files[game].close()
        log_message("All runners terminated. Resume with: python scripts/phase2/run.py --parallel")

    log_message("=" * 60)
    log_message("Parallel run complete. Check individual logs for details.")
    log_message("=" * 60)


def main():
    parser = argparse.ArgumentParser(description="Phase 2 Experiment Runner (MiniGrid)")
    parser.add_argument("--dry-run", action="store_true",
                        help="Preview experiments without running")
    parser.add_argument("--parallel", action="store_true",
                        help="Run all 3 games in parallel (3x faster, requires --game to be unset)")
    parser.add_argument("--game", type=str, default=None,
                        choices=GAMES,
                        help="Run only this game")
    parser.add_argument("--model", type=str, default=None,
                        choices=MODELS,
                        help="Run only this model")
    parser.add_argument("--continue-from", type=str, default=None,
                        help="Resume from specific experiment (e.g., doorkey_hdorl_s456)")
    parser.add_argument("--timesteps", type=int, default=TIMESTEPS,
                        help=f"Timesteps per run (default: {TIMESTEPS:,})")
    parser.add_argument("--ent-coef", type=float, default=0.0,
                        help="Entropy coefficient for PPO (default: 0.0)")
    args = parser.parse_args()

    if args.parallel:
        if args.game:
            print("Error: --parallel runs all games simultaneously. Don't combine with --game.")
            sys.exit(1)
        if args.continue_from:
            print("Error: --parallel doesn't support --continue-from. Use --game + --continue-from instead.")
            sys.exit(1)
        run_parallel(args)
        return

    runs = generate_run_list(args)

    # Count status
    completed = sum(1 for r in runs if is_completed(r["exp_name"]))
    partial = sum(1 for r in runs if is_partial(r["exp_name"])[0])
    pending = len(runs) - completed - partial

    log_message("=" * 60)
    log_message("Phase 2 Experiment Runner (MiniGrid)")
    log_message("=" * 60)
    log_message(f"Total runs: {len(runs)}")
    log_message(f"  Completed: {completed}")
    log_message(f"  Partial:   {partial}")
    log_message(f"  Pending:   {pending}")
    log_message(f"Timesteps:   {args.timesteps:,}")
    log_message(f"Ent coef:    {args.ent_coef}")
    log_message("=" * 60)

    if completed == len(runs):
        log_message("All experiments already completed!")
        return

    # Try to inhibit sleep
    inhibit_proc = None
    try:
        inhibit_proc = subprocess.Popen(
            ["systemd-inhibit", "--what=idle:sleep", "--who=Phase2Runner",
             "--why=Training HDORL experiments", "sleep", "infinity"],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )
        log_message("Sleep inhibited for training duration")
    except FileNotFoundError:
        log_message("Warning: systemd-inhibit not available, system may sleep during training")

    # Run experiments
    successes = 0
    failures = 0

    try:
        for i, run_info in enumerate(runs):
            if is_completed(run_info["exp_name"]):
                successes += 1
                continue

            log_message(f"\n--- Run {i+1}/{len(runs)} ---")
            success = run_experiment(
                run_info,
                timesteps=args.timesteps,
                dry_run=args.dry_run,
                ent_coef=args.ent_coef,
            )

            if success:
                successes += 1
            else:
                failures += 1

    except KeyboardInterrupt:
        log_message("\n\nRunner interrupted by user")

    finally:
        if inhibit_proc:
            inhibit_proc.terminate()
            inhibit_proc.wait()

        log_message(f"\n{'='*60}")
        log_message(f"Phase 2 Run Summary")
        log_message(f"  Successes: {successes}")
        log_message(f"  Failures:  {failures}")
        log_message(f"  Remaining: {len(runs) - successes - failures}")
        log_message(f"{'='*60}")


if __name__ == "__main__":
    main()
