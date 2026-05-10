#!/usr/bin/env python3
"""
Resume Functionality Test
=========================
Tests the pause/resume training pipeline to ensure:
  1. Fresh training creates checkpoints + progress.json
  2. --resume loads checkpoint and continues from where it left off
  3. Step counting is consistent across save/load
  4. Already-completed runs are detected and skipped
  5. --resume without checkpoints falls back to fresh start
  6. run.py's is_partial() correctly classifies experiment states

Usage:
    python scripts/phase1/testing/test_resume.py
    python scripts/phase1/testing/test_resume.py --keep   # Don't clean up after tests
"""

import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

# ── Path setup ──────────────────────────────────────────────
TESTING_DIR = Path(__file__).parent          # scripts/phase1/testing/
PHASE1_DIR = TESTING_DIR.parent              # scripts/phase1/
SCRIPTS_DIR = PHASE1_DIR.parent              # scripts/
CODE_DIR = SCRIPTS_DIR.parent                # code/
EXPERIMENTS_DIR = CODE_DIR / "experiments"

# Add code/ to path so we can import hdorl and phase1 helpers
sys.path.insert(0, str(CODE_DIR))
sys.path.insert(0, str(PHASE1_DIR))

PYTHON = sys.executable
TRAIN_SCRIPT = str(SCRIPTS_DIR / "train_gvgai.py")

# Test config — small enough to be fast, large enough to produce checkpoints
# CheckpointCallback saves every 5000 _on_step calls. With n_envs=2, that's every 10,000 timesteps.
# n_steps=2048 means rollout boundaries at multiples of 2048*2=4096 timesteps.
# We need >10,000 timesteps for at least 1 checkpoint → 3 rollouts = 12,288 timesteps.
INITIAL_TIMESTEPS = 12000  # Should produce 1+ checkpoints (save_freq=5000 × n_envs=2 ≈ 10k)
RESUME_TIMESTEPS = 24000   # Double — resume should only train the remaining ~12000
N_ENVS = 2
SEED = 99
EXP_NAME = "test_resume_e2e"

PASS = 0
FAIL = 0


def banner(text: str):
    print(f"\n{'=' * 60}")
    print(f"  {text}")
    print(f"{'=' * 60}\n")


def check(condition: bool, label: str) -> bool:
    global PASS, FAIL
    if condition:
        PASS += 1
        print(f"  ✓ {label}")
        return True
    else:
        FAIL += 1
        print(f"  ✗ {label}")
        return False


def run_train(timesteps: int, resume: bool = False, exp_name: str = EXP_NAME) -> subprocess.CompletedProcess:
    """Run train_gvgai.py and return the completed process."""
    cmd = [
        PYTHON, TRAIN_SCRIPT,
        "--game", "zelda",
        "--model", "dorl",
        "--train-levels", "0,1",
        "--timesteps", str(timesteps),
        "--n-envs", str(N_ENVS),
        "--seed", str(SEED),
        "--exp-name", exp_name,
    ]
    if resume:
        cmd.append("--resume")
    
    return subprocess.run(
        cmd,
        cwd=str(CODE_DIR),
        capture_output=True,
        text=True,
        timeout=300,
    )


def cleanup(exp_name: str = EXP_NAME):
    """Remove experiment directory."""
    exp_dir = EXPERIMENTS_DIR / exp_name
    if exp_dir.exists():
        shutil.rmtree(exp_dir)


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--keep", action="store_true", help="Keep test artifacts after run")
    args = parser.parse_args()
    
    banner("RESUME FUNCTIONALITY TEST")
    print(f"Train script:  {TRAIN_SCRIPT}")
    print(f"Experiments:   {EXPERIMENTS_DIR}")
    print(f"Exp name:      {EXP_NAME}")
    print(f"Initial steps: {INITIAL_TIMESTEPS:,}")
    print(f"Resume target: {RESUME_TIMESTEPS:,}")
    
    exp_dir = EXPERIMENTS_DIR / EXP_NAME
    
    # Clean slate
    cleanup()
    
    try:
        # ─────────────────────────────────────────────────────
        # TEST 1: Fresh training creates checkpoints + progress
        # ─────────────────────────────────────────────────────
        banner(f"TEST 1: Fresh training ({INITIAL_TIMESTEPS:,} steps)")
        
        t0 = time.time()
        result = run_train(INITIAL_TIMESTEPS)
        elapsed = time.time() - t0
        
        check(result.returncode == 0, f"Training exited cleanly (exit code {result.returncode})")
        if result.returncode != 0:
            print(f"  STDOUT: {result.stdout[-500:]}")
            print(f"  STDERR: {result.stderr[-500:]}")
            print("\n  Cannot continue without a successful initial training. Aborting.")
            return 1
        
        print(f"  Elapsed: {elapsed:.1f}s")
        
        # Check experiment directory was created
        check(exp_dir.exists(), f"Experiment directory created: {exp_dir.name}")
        
        # Check final_model exists
        final_model = exp_dir / "final_model.zip"
        check(final_model.exists(), "final_model.zip saved")
        
        # Check progress.json
        progress_file = exp_dir / "progress.json"
        check(progress_file.exists(), "progress.json created")
        
        if progress_file.exists():
            progress = json.loads(progress_file.read_text())
            steps_after_initial = progress.get("steps_completed", 0)
            
            check(steps_after_initial > 0, f"Steps recorded: {steps_after_initial:,}")
            check(
                steps_after_initial >= INITIAL_TIMESTEPS,
                f"Steps >= target ({steps_after_initial:,} >= {INITIAL_TIMESTEPS:,})"
            )
            check(progress.get("completed") == True, f"Marked as completed: {progress.get('completed')}")
            check(progress.get("resumed_from") is None, f"resumed_from is None (fresh run)")
            check(progress.get("total_target") == INITIAL_TIMESTEPS, f"total_target = {INITIAL_TIMESTEPS:,}")
        
        # Check checkpoints directory
        checkpoint_dir = exp_dir / "checkpoints"
        check(checkpoint_dir.exists(), "checkpoints/ directory created")
        
        if checkpoint_dir.exists():
            checkpoints = sorted(checkpoint_dir.glob("*.zip"))
            check(len(checkpoints) >= 1, f"At least 1 checkpoint saved ({len(checkpoints)} found)")
            if checkpoints:
                print(f"  Checkpoints: {[c.name for c in checkpoints]}")
        
        # Check results.md
        results_md = exp_dir / "results.md"
        check(results_md.exists(), "results.md created")
        
        # ─────────────────────────────────────────────────────
        # TEST 2: Resume training picks up from checkpoint
        # ─────────────────────────────────────────────────────
        banner(f"TEST 2: Resume training (target {RESUME_TIMESTEPS:,} steps)")
        
        # Record checkpoint state before resume
        initial_checkpoints = set(checkpoint_dir.glob("*.zip")) if checkpoint_dir.exists() else set()
        initial_model_mtime = final_model.stat().st_mtime if final_model.exists() else 0
        
        t0 = time.time()
        result = run_train(RESUME_TIMESTEPS, resume=True)
        elapsed = time.time() - t0
        
        check(result.returncode == 0, f"Resume exited cleanly (exit code {result.returncode})")
        if result.returncode != 0:
            print(f"  STDOUT: {result.stdout[-500:]}")
            print(f"  STDERR: {result.stderr[-500:]}")
        
        print(f"  Elapsed: {elapsed:.1f}s")
        
        # Verify it printed resume messages
        check("Resuming from checkpoint" in result.stdout, "Printed 'Resuming from checkpoint' banner")
        check(f"Steps completed:" in result.stdout, "Printed step progress status")
        
        # Check progress.json updated
        if progress_file.exists():
            progress = json.loads(progress_file.read_text())
            steps_after_resume = progress.get("steps_completed", 0)
            
            # Steps should be higher than initial (we trained more)
            check(
                steps_after_resume > steps_after_initial,
                f"More steps than initial ({steps_after_resume:,} > {steps_after_initial:,})"
            )
            # Steps should NOT be double-counted (old bug inflated to ~34k)
            # With 12k initial + 12k resume, total should be ~22k-24k, never >30k
            check(
                steps_after_resume < RESUME_TIMESTEPS * 1.5,
                f"No double-counting ({steps_after_resume:,} < {int(RESUME_TIMESTEPS * 1.5):,})"
            )
            check(progress.get("completed") == True, f"Still marked completed")
            check(progress.get("resumed_from") is not None, f"resumed_from is set: {progress.get('resumed_from')}")
            check(
                progress.get("total_target") == RESUME_TIMESTEPS,
                f"total_target updated to {RESUME_TIMESTEPS:,}"
            )
        
        # Model was re-saved
        check(
            final_model.stat().st_mtime > initial_model_mtime,
            "final_model.zip was updated (newer mtime)"
        )
        
        # More checkpoints may have been created
        if checkpoint_dir.exists():
            new_checkpoints = set(checkpoint_dir.glob("*.zip")) - initial_checkpoints
            print(f"  New checkpoints created during resume: {len(new_checkpoints)}")
        
        # ─────────────────────────────────────────────────────
        # TEST 3: Already-completed run is detected and skipped
        # ─────────────────────────────────────────────────────
        banner("TEST 3: Already-completed run (should skip)")
        
        # Run with same target — should say "Already completed" and exit immediately
        t0 = time.time()
        result = run_train(RESUME_TIMESTEPS, resume=True)
        elapsed = time.time() - t0
        
        check(result.returncode == 0, f"Exited cleanly (exit code {result.returncode})")
        check(
            "Already completed" in result.stdout,
            "Detected already-completed run"
        )
        check(elapsed < 30, f"Exited quickly ({elapsed:.1f}s < 30s)")
        
        # ─────────────────────────────────────────────────────
        # TEST 4: --resume with no checkpoints starts fresh
        # ─────────────────────────────────────────────────────
        banner("TEST 4: Resume with no prior run (fresh start)")
        
        fresh_exp = "test_resume_fresh"
        cleanup(fresh_exp)
        
        try:
            result = run_train(INITIAL_TIMESTEPS, resume=True, exp_name=fresh_exp)
            
            check(result.returncode == 0, f"Exited cleanly (exit code {result.returncode})")
            check(
                "No checkpoint found" in result.stdout,
                "Printed 'No checkpoint found' fallback message"
            )
            check(
                "Starting fresh" in result.stdout,
                "Printed 'Starting fresh' message"
            )
            
            # It should still have trained successfully
            fresh_dir = EXPERIMENTS_DIR / fresh_exp
            fresh_progress = fresh_dir / "progress.json"
            if fresh_progress.exists():
                data = json.loads(fresh_progress.read_text())
                check(
                    data.get("steps_completed", 0) >= INITIAL_TIMESTEPS,
                    f"Fresh-start training completed ({data.get('steps_completed', 0):,} steps)"
                )
        finally:
            if not args.keep:
                cleanup(fresh_exp)
        
        # ─────────────────────────────────────────────────────
        # TEST 5: run.py is_partial() detection
        # ─────────────────────────────────────────────────────
        banner("TEST 5: run.py is_partial() detection")
        
        try:
            from run import is_partial, is_completed
            
            # Our resumed experiment should be complete
            complete = is_completed(EXP_NAME)
            check(complete, f"is_completed('{EXP_NAME}') = True")
            
            partial, steps = is_partial(EXP_NAME)
            check(not partial, f"is_partial('{EXP_NAME}') = (False, ...) — fully complete")
            
            # A non-existent experiment should not be partial
            partial_none, steps_none = is_partial("nonexistent_experiment_xyz")
            check(not partial_none, f"is_partial('nonexistent') = (False, 0)")
            check(steps_none == 0, f"Steps for nonexistent = 0")
            
            # Simulate a partial experiment: corrupt progress.json to show incomplete
            partial_exp = "test_resume_partial_sim"
            partial_dir = EXPERIMENTS_DIR / partial_exp
            partial_dir.mkdir(parents=True, exist_ok=True)
            
            # Write a partial progress.json
            partial_progress = {
                "steps_completed": 500000,
                "total_target": 1000000,
                "completed": False,
                "last_updated": "2026-02-06T12:00:00",
                "resumed_from": None,
            }
            (partial_dir / "progress.json").write_text(json.dumps(partial_progress))
            
            # Create a fake checkpoint so is_partial returns True
            ckpt_dir = partial_dir / "checkpoints"
            ckpt_dir.mkdir(exist_ok=True)
            (ckpt_dir / "model_500000_steps.zip").write_text("fake")
            
            partial_sim, steps_sim = is_partial(partial_exp)
            check(partial_sim, f"is_partial(simulated) = True")
            check(steps_sim == 500000, f"Steps = 500,000 from simulated progress.json")
            
            complete_sim = is_completed(partial_exp)
            check(not complete_sim, f"is_completed(simulated) = False")
            
            # Clean up simulation
            shutil.rmtree(partial_dir)
            
        except ImportError as e:
            print(f"  ⚠ Could not import run.py functions: {e}")
            print(f"    Skipping is_partial/is_complete tests")
        
        # ─────────────────────────────────────────────────────
        # SUMMARY
        # ─────────────────────────────────────────────────────
        banner("RESULTS")
        total = PASS + FAIL
        print(f"  Passed: {PASS}/{total}")
        print(f"  Failed: {FAIL}/{total}")
        
        if FAIL == 0:
            print(f"\n{'=' * 60}")
            print(f"ALL RESUME TESTS PASSED ✓")
            print(f"{'=' * 60}")
            print(f"\nResume functionality is verified. Safe to run Phase 1.")
            return 0
        else:
            print(f"\n{'=' * 60}")
            print(f"{FAIL} TEST(S) FAILED ✗")
            print(f"{'=' * 60}")
            return 1
    
    finally:
        if not args.keep:
            cleanup()
            print(f"\nCleaned up test artifacts.")
        else:
            print(f"\nKept test artifacts in: {exp_dir}")


if __name__ == "__main__":
    sys.exit(main())
