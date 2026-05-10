#!/usr/bin/env python
"""
Phase 1 Experiment Runner: Resumable, consistently named, and logged.

This script runs all Phase 1 experiments:
    3 games (aliens, zelda, sokoban) × 2 models (dorl, hdorl) × 5 seeds = 30 runs

Features:
    - Resumable: Skips completed runs on re-run
    - Consistent naming: aliens_dorl_s42 format
    - Logged: run_log.txt tracks all progress
    - Sleep inhibit: Prevents system sleep during training

Usage:
    python scripts/phase1/run.py                    # Run all 30 experiments
    python scripts/phase1/run.py --dry-run          # Preview what would run
    python scripts/phase1/run.py --game zelda       # Run only zelda experiments
    python scripts/phase1/run.py --model hdorl      # Run only HDORL experiments
    python scripts/phase1/run.py --continue-from zelda_hdorl_s456  # Resume from specific run
"""

import argparse
import os
import sys
import subprocess
import json
from pathlib import Path
from datetime import datetime
import time

# Configuration
GAMES = ["aliens", "zelda", "sokoban"]
MODELS = ["dorl", "hdorl"]
SEEDS = [42, 123, 456, 789, 1000]
TIMESTEPS = 1_000_000
TRAIN_LEVELS = [0, 1]

# Paths
SCRIPT_DIR = Path(__file__).parent          # scripts/phase1/
SCRIPTS_DIR = SCRIPT_DIR.parent              # scripts/
CODE_DIR = SCRIPTS_DIR.parent                # code/
EXPERIMENTS_DIR = CODE_DIR / "experiments"
RUN_LOG = EXPERIMENTS_DIR / "run_log.txt"


def _update_timesteps(value: int):
    """Update module-level TIMESTEPS (avoids SyntaxError with global in main)."""
    global TIMESTEPS
    TIMESTEPS = value


def get_exp_name(game: str, model: str, seed: int) -> str:
    """Generate consistent experiment name."""
    return f"{game}_{model}_s{seed}"


def is_completed(exp_name: str) -> bool:
    """Check if an experiment is already completed."""
    exp_dir = EXPERIMENTS_DIR / exp_name
    
    if not exp_dir.exists():
        return False
    
    # progress.json is the AUTHORITATIVE source of truth.
    # If it exists, trust it completely. This prevents stale files
    # (results.md, final_model.zip) from causing false positives
    # after an interrupted run.
    progress_file = exp_dir / "progress.json"
    if progress_file.exists():
        try:
            data = json.loads(progress_file.read_text())
            return data.get("completed", False)
        except (json.JSONDecodeError, KeyError):
            pass
    
    # Fallback for old experiments without progress.json
    results_file = exp_dir / "results.md"
    if not results_file.exists():
        return False
    
    # Check if results.md indicates completion
    try:
        content = results_file.read_text()
        if "| Status | Completed |" in content:
            return True
        # Also check for final model
        if (exp_dir / "final_model.zip").exists():
            return True
    except Exception:
        pass
    
    return False


def is_partial(exp_name: str) -> tuple[bool, int]:
    """Check if an experiment has partial progress (started but not finished).
    Returns (is_partial, steps_completed)."""
    exp_dir = EXPERIMENTS_DIR / exp_name
    
    if not exp_dir.exists():
        return False, 0
    
    if is_completed(exp_name):
        return False, 0
    
    # Check progress.json
    progress_file = exp_dir / "progress.json"
    if progress_file.exists():
        try:
            data = json.loads(progress_file.read_text())
            steps = data.get("steps_completed", 0)
            if steps > 0:
                return True, steps
        except (json.JSONDecodeError, KeyError):
            pass
    
    # Check for checkpoints
    checkpoint_dir = exp_dir / "checkpoints"
    if checkpoint_dir.is_dir():
        checkpoints = sorted(
            [f for f in checkpoint_dir.iterdir() if f.suffix == ".zip"],
            key=lambda f: int(''.join(filter(str.isdigit, f.stem)) or '0'),
        )
        if checkpoints:
            import re
            match = re.search(r'(\d+)_steps', checkpoints[-1].name)
            if match:
                return True, int(match.group(1))
    
    return False, 0


def log_message(message: str, also_print: bool = True):
    """Log a message to run_log.txt and optionally print it."""
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    log_line = f"[{timestamp}] {message}"
    
    # Ensure experiments directory exists
    EXPERIMENTS_DIR.mkdir(exist_ok=True)
    
    with open(RUN_LOG, "a") as f:
        f.write(log_line + "\n")
    
    if also_print:
        print(log_line)


def generate_run_list(args) -> list:
    """Generate list of experiments to run based on filters."""
    runs = []
    
    games = [args.game] if args.game else GAMES
    models = [args.model] if args.model else MODELS
    
    for game in games:
        for model in models:
            for seed in SEEDS:
                exp_name = get_exp_name(game, model, seed)
                runs.append({
                    "exp_name": exp_name,
                    "game": game,
                    "model": model,
                    "seed": seed,
                })
    
    # Handle --continue-from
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
            print("Available runs:", [r["exp_name"] for r in runs[:10]], "...")
            sys.exit(1)
    
    return runs


def run_experiment(exp_info: dict, dry_run: bool = False, have_inhibit: bool = False) -> bool:
    """Run a single experiment. Returns True if successful."""
    exp_name = exp_info["exp_name"]
    game = exp_info["game"]
    model = exp_info["model"]
    seed = exp_info["seed"]
    
    # Check if already completed
    if is_completed(exp_name):
        log_message(f"SKIP {exp_name} (already completed)")
        return True
    
    # Check if partially completed (can resume)
    partial, steps_done = is_partial(exp_name)
    
    # Build command
    cmd = [
        sys.executable,
        str(SCRIPTS_DIR / "train_gvgai.py"),
        "--game", game,
        "--train-levels", ",".join(str(l) for l in TRAIN_LEVELS),
        "--model", model,
        "--timesteps", str(TIMESTEPS),
        "--seed", str(seed),
        "--exp-name", exp_name,
    ]
    
    if partial:
        cmd.append("--resume")
        log_message(f"RESUME {exp_name}: {steps_done:,}/{TIMESTEPS:,} steps already done")
    
    if dry_run:
        resume_str = " (RESUME)" if partial else ""
        print(f"  [DRY RUN] Would run{resume_str}: {' '.join(cmd)}")
        return True
    
    if not partial:
        log_message(f"START {exp_name}: game={game}, model={model}, seed={seed}")
    start_time = time.time()
    
    try:
        # Use systemd-inhibit if available (prevents sleep)
        if have_inhibit:
            inhibit_cmd = ["systemd-inhibit", "--what=sleep:idle", 
                           "--who=HDORL Phase 1", f"--why={exp_name}"]
            full_cmd = inhibit_cmd + cmd
        else:
            full_cmd = cmd
        
        # Run the training
        result = subprocess.run(
            full_cmd,
            cwd=str(CODE_DIR),
            check=True,
        )
        
        duration = time.time() - start_time
        duration_str = f"{duration/3600:.2f}h" if duration > 3600 else f"{duration/60:.1f}min"
        log_message(f"DONE {exp_name} in {duration_str}")
        return True
        
    except subprocess.CalledProcessError as e:
        duration = time.time() - start_time
        log_message(f"FAIL {exp_name} after {duration/60:.1f}min: exit code {e.returncode}")
        return False
    except KeyboardInterrupt:
        log_message(f"INTERRUPTED {exp_name}")
        raise


def print_summary(runs: list):
    """Print a summary of the experiment plan."""
    completed = sum(1 for r in runs if is_completed(r["exp_name"]))
    pending = len(runs) - completed
    
    print("\n" + "=" * 60)
    print("PHASE 1 EXPERIMENT SUMMARY")
    print("=" * 60)
    print(f"Total runs:     {len(runs)}")
    print(f"Completed:      {completed}")
    print(f"Pending:        {pending}")
    print(f"Timesteps/run:  {TIMESTEPS:,}")
    print(f"Train levels:   {TRAIN_LEVELS}")
    print(f"Est. time/run:  ~12.6 hours (at 22 FPS)")
    print(f"Est. remaining: ~{pending * 12.6:.1f} hours ({pending * 12.6 / 24:.1f} days)")
    print("=" * 60)
    
    # Show status grid
    print("\nStatus by experiment:")
    print("-" * 60)
    for game in GAMES:
        for model in MODELS:
            status_line = f"  {game:8s} {model:5s}: "
            for seed in SEEDS:
                exp_name = get_exp_name(game, model, seed)
                if is_completed(exp_name):
                    status_line += "✓ "
                else:
                    partial, steps = is_partial(exp_name)
                    if partial:
                        pct = int(steps / TIMESTEPS * 100)
                        status_line += f"◐{pct:02d}"
                    else:
                        status_line += "○  "
            print(status_line)
    print("-" * 60)
    print("Legend: ✓ = completed, ◐XX = partial (XX%), ○ = not started")
    print()


def main():
    parser = argparse.ArgumentParser(
        description="Run Phase 1 experiments (resumable, logged)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
    python scripts/phase1/run.py                    # Run all 30 experiments
    python scripts/phase1/run.py --dry-run          # Preview what would run  
    python scripts/phase1/run.py --game zelda       # Run only zelda (10 runs)
    python scripts/phase1/run.py --model hdorl      # Run only HDORL (15 runs)
    python scripts/phase1/run.py --status           # Show completion status
        """
    )
    parser.add_argument("--game", type=str, choices=GAMES,
                        help="Run only this game")
    parser.add_argument("--model", type=str, choices=MODELS,
                        help="Run only this model")
    parser.add_argument("--continue-from", type=str, metavar="EXP_NAME",
                        help="Continue from specific experiment (e.g., zelda_hdorl_s456)")
    parser.add_argument("--dry-run", action="store_true",
                        help="Preview runs without executing")
    parser.add_argument("--status", action="store_true",
                        help="Show completion status and exit")
    parser.add_argument("--timesteps", type=int, default=TIMESTEPS,
                        help=f"Override timesteps per run (default: {TIMESTEPS:,})")
    
    args = parser.parse_args()
    
    # Update module-level timestep count if overridden
    _update_timesteps(args.timesteps)
    
    # Generate run list
    runs = generate_run_list(args)
    
    # Show summary
    print_summary(runs)
    
    if args.status:
        return
    
    if args.dry_run:
        print("DRY RUN - No experiments will be executed\n")
    
    # Filter to pending runs
    pending_runs = [r for r in runs if not is_completed(r["exp_name"])]
    
    if not pending_runs:
        print("All experiments already completed! 🎉")
        return
    
    print(f"Starting {len(pending_runs)} pending runs...\n")
    log_message(f"=== Phase 1 batch started: {len(pending_runs)} pending runs ===")
    
    # Check once if systemd-inhibit is available (avoid per-run subprocess)
    have_inhibit = False
    try:
        subprocess.run(["which", "systemd-inhibit"], check=True, capture_output=True)
        have_inhibit = True
    except (subprocess.CalledProcessError, FileNotFoundError):
        pass
    
    # Run experiments
    successful = 0
    failed = 0
    
    for i, run_info in enumerate(pending_runs, 1):
        print(f"\n[{i}/{len(pending_runs)}] {run_info['exp_name']}")
        print("-" * 40)
        
        try:
            if run_experiment(run_info, dry_run=args.dry_run, have_inhibit=have_inhibit):
                successful += 1
            else:
                failed += 1
        except KeyboardInterrupt:
            print("\n\nBatch interrupted by user.")
            log_message(f"=== Batch interrupted: {successful} completed, {failed} failed, {len(pending_runs) - i} skipped ===")
            break
    else:
        log_message(f"=== Phase 1 batch complete: {successful} successful, {failed} failed ===")
        print("\n" + "=" * 60)
        print(f"BATCH COMPLETE: {successful} successful, {failed} failed")
        print("=" * 60)


if __name__ == "__main__":
    main()
