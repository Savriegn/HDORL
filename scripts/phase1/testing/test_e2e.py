#!/usr/bin/env python
"""
Quick End-to-End Test: Train, Evaluate, Analyze in one run.

This validates the entire pipeline before committing to full 8-day runs.

Usage:
    python scripts/phase1/testing/test_e2e.py                      # 5k steps, zelda
    python scripts/phase1/testing/test_e2e.py --game aliens        # Different game
    python scripts/phase1/testing/test_e2e.py --timesteps 10000    # Longer runs
"""

import argparse
import subprocess
import sys
import os
from pathlib import Path
from datetime import datetime
import time
import shutil

SCRIPT_DIR = Path(__file__).parent              # scripts/phase1/testing/
PHASE1_DIR = SCRIPT_DIR.parent                   # scripts/phase1/
SCRIPTS_DIR = PHASE1_DIR.parent                  # scripts/
CODE_DIR = SCRIPTS_DIR.parent                    # code/
EXPERIMENTS_DIR = CODE_DIR / "experiments"


def run_cmd(cmd: list, description: str) -> bool:
    """Run a command and return success status."""
    print(f"\n{'='*60}")
    print(f"STEP: {description}")
    print(f"{'='*60}")
    print(f"Command: {' '.join(cmd)}\n")
    
    start = time.time()
    result = subprocess.run(cmd, cwd=str(CODE_DIR))
    duration = time.time() - start
    
    status = "✓ SUCCESS" if result.returncode == 0 else "✗ FAILED"
    print(f"\n{status} ({duration:.1f}s)")
    
    return result.returncode == 0


def main():
    parser = argparse.ArgumentParser(description="Quick end-to-end pipeline test")
    parser.add_argument("--game", type=str, default="zelda", 
                        help="Game to test (default: zelda)")
    parser.add_argument("--timesteps", type=int, default=5000,
                        help="Steps per model (default: 5000)")
    parser.add_argument("--n-envs", type=int, default=2,
                        help="Parallel envs for test training (default: 2, prod uses 8)")
    parser.add_argument("--seed", type=int, default=42,
                        help="Random seed (default: 42)")
    parser.add_argument("--skip-train", action="store_true",
                        help="Skip training (use existing models)")
    parser.add_argument("--clean", action="store_true",
                        help="Clean existing test results first")
    
    args = parser.parse_args()
    
    # Experiment names for this test
    dorl_exp = f"{args.game}_dorl_s{args.seed}"
    hdorl_exp = f"{args.game}_hdorl_s{args.seed}"
    
    print("\n" + "=" * 60)
    print("END-TO-END PIPELINE TEST")
    print("=" * 60)
    print(f"Game:       {args.game}")
    print(f"Timesteps:  {args.timesteps:,}")
    print(f"Seed:       {args.seed}")
    print(f"DORL exp:   {dorl_exp}")
    print(f"HDORL exp:  {hdorl_exp}")
    print("=" * 60)
    
    # Clean if requested
    if args.clean:
        for exp in [dorl_exp, hdorl_exp]:
            exp_dir = EXPERIMENTS_DIR / exp
            if exp_dir.exists():
                print(f"Cleaning {exp_dir}...")
                shutil.rmtree(exp_dir)
    
    start_total = time.time()
    
    # Step 1: Train DORL
    if not args.skip_train:
        success = run_cmd([
            sys.executable, str(SCRIPTS_DIR / "train_gvgai.py"),
            "--game", args.game,
            "--model", "dorl",
            "--train-levels", "0,1",
            "--timesteps", str(args.timesteps),
            "--n-envs", str(args.n_envs),
            "--seed", str(args.seed),
            "--exp-name", dorl_exp,
        ], f"Train DORL on {args.game} levels [0,1] ({args.timesteps:,} steps, {args.n_envs} envs)")
        
        if not success:
            print("\nTraining failed. Aborting.")
            sys.exit(1)
    
    # Step 2: Train HDORL
    if not args.skip_train:
        success = run_cmd([
            sys.executable, str(SCRIPTS_DIR / "train_gvgai.py"),
            "--game", args.game,
            "--model", "hdorl",
            "--train-levels", "0,1",
            "--timesteps", str(args.timesteps),            "--n-envs", str(args.n_envs),            "--seed", str(args.seed),
            "--exp-name", hdorl_exp,
        ], f"Train HDORL on {args.game} levels [0,1] ({args.timesteps:,} steps)")
        
        if not success:
            print("\nTraining failed. Aborting.")
            sys.exit(1)
    
    # Step 3: Evaluate both models
    success = run_cmd([
        sys.executable, str(PHASE1_DIR / "evaluate.py"),
        "--game", args.game,
        "--levels", "2",  # Test level 2 (train levels 0,1 always evaluated automatically)
        "--episodes", "10",  # Few episodes for speed
    ], f"Evaluate on train levels [0,1] + test level [2] (10 episodes each)")
    
    if not success:
        print("\nEvaluation failed, but continuing to analysis...")
    
    # Step 4: Analyze results
    success = run_cmd([
        sys.executable, str(PHASE1_DIR / "analyze_results.py"),
        "--game", args.game,
        "--quick",  # Skip tensorboard parsing for speed
    ], "Analyze training results")
    
    if not success:
        print("\nAnalysis failed.")
    
    # Summary
    total_time = time.time() - start_total
    
    print("\n" + "=" * 60)
    print("END-TO-END TEST COMPLETE")
    print("=" * 60)
    print(f"Total time: {total_time/60:.1f} minutes")
    print(f"\nResults saved in:")
    print(f"  Training: experiments/{dorl_exp}/, experiments/{hdorl_exp}/")
    print(f"  Evaluation: experiments/evaluations/")
    print(f"  Analysis: experiments/analysis/")
    print("\nTo view training summaries:")
    print(f"  cat experiments/{dorl_exp}/results.md")
    print(f"  cat experiments/{hdorl_exp}/results.md")
    print("=" * 60)


if __name__ == "__main__":
    main()
