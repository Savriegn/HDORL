#!/usr/bin/env python
"""
Train HDORL/DORL on real GVGAI games.

Usage:
    python scripts/train_gvgai.py --game zelda --timesteps 50000
    python scripts/train_gvgai.py --game aliens --model dorl --timesteps 100000
    python scripts/train_gvgai.py --game test --model hdorl --timesteps 1000  # Placeholder env
"""

import argparse
import os
import sys
import io
import contextlib
import warnings

# Suppress warnings before any imports
warnings.filterwarnings("ignore", category=DeprecationWarning)
warnings.filterwarnings("ignore", category=UserWarning, module="gym")
os.environ["GYM_IGNORE_DEPRECATION_WARNINGS"] = "1"
os.environ["PYTHONWARNINGS"] = "ignore"


@contextlib.contextmanager
def suppress_stdout_stderr():
    """Suppress stdout and stderr at the OS file-descriptor level.
    
    This catches ALL output including gym's deprecation message which
    bypasses Python's sys.stdout/stderr and writes directly via the
    logging module or C-level print.
    """
    # Save Python-level streams
    old_stdout, old_stderr = sys.stdout, sys.stderr
    # Save OS-level file descriptors
    old_stdout_fd = os.dup(1)
    old_stderr_fd = os.dup(2)
    # Redirect both levels to /dev/null
    devnull_fd = os.open(os.devnull, os.O_WRONLY)
    os.dup2(devnull_fd, 1)
    os.dup2(devnull_fd, 2)
    os.close(devnull_fd)
    sys.stdout = io.StringIO()
    sys.stderr = io.StringIO()
    try:
        yield
    finally:
        # Restore OS-level file descriptors
        os.dup2(old_stdout_fd, 1)
        os.dup2(old_stderr_fd, 2)
        os.close(old_stdout_fd)
        os.close(old_stderr_fd)
        # Restore Python-level streams
        sys.stdout = old_stdout
        sys.stderr = old_stderr


# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def parse_args():
    parser = argparse.ArgumentParser(description="Train on GVGAI")
    parser.add_argument("--game", type=str, default="zelda",
                        help="GVGAI game name (zelda, aliens, etc.) or 'test' for placeholder")
    parser.add_argument("--level", type=int, default=0,
                        help="Level number for single-level mode (0-4)")
    parser.add_argument("--train-levels", type=str, default=None,
                        help="Comma-separated training levels for multi-level mode (e.g., '0,1')")
    parser.add_argument("--model", type=str, default="dorl", choices=["hdorl", "dorl"],
                        help="Model architecture")
    parser.add_argument("--timesteps", type=int, default=50000,
                        help="Total training timesteps")
    parser.add_argument("--exp-name", type=str, default=None,
                        help="Experiment name (default: game_model_timestamp)")
    parser.add_argument("--seed", type=int, default=42,
                        help="Random seed")
    parser.add_argument("--device", type=str, default="cuda",
                        help="Device: cuda (default), cpu, or auto")
    parser.add_argument("--n-envs", type=int, default=8,
                        help="Number of parallel environments (default: 8, Table IV)")
    parser.add_argument("--resume", action="store_true",
                        help="Resume training from latest checkpoint (requires --exp-name)")
    parser.add_argument("--ent-coef", type=float, default=0.0,
                        help="Entropy coefficient for PPO (default: 0.0, DORL paper)")
    return parser.parse_args()


def main():
    args = parse_args()
    
    # Parse train levels
    train_levels = None
    if args.train_levels:
        train_levels = [int(l.strip()) for l in args.train_levels.split(",")]
    
    # Handle 'test' game option for placeholder environment
    game = None if args.game.lower() == "test" else args.game
    game_name = "test" if game is None else game
    
    # Import dependencies (suppress gym warning during import)
    print(f"Loading dependencies...", flush=True)
    import torch
    import numpy as np
    import json
    import time
    from datetime import datetime
    
    # Suppress gym deprecation warning during SB3/GVGAI imports
    with suppress_stdout_stderr():
        from stable_baselines3 import PPO
        from stable_baselines3.common.callbacks import CheckpointCallback
        from stable_baselines3.common.vec_env import SubprocVecEnv
        from stable_baselines3.common.monitor import Monitor
        from hdorl.envs import make_dual_obs_env
        from hdorl.models.feature_extractor import HDORLExtractor, DORLExtractor
        from hdorl.utils.callbacks import RichProgressCallback
    
    # Set seeds
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    
    # Experiment name
    if args.exp_name is None:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        args.exp_name = f"{game_name}_{args.model}_{timestamp}"
    
    exp_dir = os.path.join("experiments", args.exp_name)
    os.makedirs(exp_dir, exist_ok=True)
    
    # Track start time
    start_time = time.time()
    start_datetime = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    
    # Level display
    if train_levels:
        level_str = f"levels {train_levels} (multi-level)"
    else:
        level_str = f"level {args.level}"
    
    print("=" * 60)
    print("GVGAI Training")
    print("=" * 60)
    print(f"Game:       {game_name} ({level_str})")
    print(f"Model:      {args.model.upper()}")
    print(f"Timesteps:  {args.timesteps:,}")
    print(f"Device:     {args.device}")
    print(f"Exp Dir:    {exp_dir}")
    print("=" * 60)
    
    # Create environment
    print(f"\nCreating {game_name} environment...", flush=True)
    
    # Extract simple values for the closure — avoids capturing module-level
    # functions (make_dual_obs_env, Monitor) as closure variables, because
    # cloudpickle re-imports their modules when unpickling in the worker,
    # triggering gym's deprecation message BEFORE _init() code runs.
    _level = args.level
    _train_levels = train_levels
    
    def make_env(seed):
        def _init():
            # Permanently suppress all stdout/stderr in SubprocVecEnv workers.
            # GVGAI prints "Connecting to host..." and gym prints deprecation
            # warnings — both break the Rich progress bar's terminal control.
            # We redirect at the OS file-descriptor level (dup2) so even C
            # extensions, Java subprocesses, and direct write() calls are caught.
            import os as _os, sys as _sys, warnings as _w
            _w.filterwarnings("ignore")
            _os.environ["GYM_IGNORE_DEPRECATION_WARNINGS"] = "1"
            _os.environ["PYTHONWARNINGS"] = "ignore"
            _devnull_fd = _os.open(_os.devnull, _os.O_WRONLY)
            _os.dup2(_devnull_fd, 1)  # redirect fd 1 (stdout)
            _os.dup2(_devnull_fd, 2)  # redirect fd 2 (stderr)
            _os.close(_devnull_fd)
            _sys.stdout = open(_os.devnull, 'w')
            _sys.stderr = open(_os.devnull, 'w')
            
            # Import AFTER suppression so gym's deprecation message is silenced.
            # These must NOT be closure variables from the outer scope, otherwise
            # cloudpickle triggers their module imports during unpickling.
            from hdorl.envs import make_dual_obs_env as _make_env
            from stable_baselines3.common.monitor import Monitor as _Monitor
            
            env = _make_env(
                game, 
                level=_level,
                train_levels=_train_levels,
                rng_seed=seed,
            )
            env = _Monitor(env)  # Wrap for episode stats logging
            env.reset(seed=seed)  # Seed for reproducibility
            return env
        return _init
    
    n_envs = args.n_envs  # Table IV default: 8
    # Suppress fd-level output during SubprocVecEnv creation.
    # The forkserver process inherits the parent's silenced fds, so workers
    # that fork from it also start silenced — catching gym's deprecation
    # message which fires during module import in the worker process.
    with suppress_stdout_stderr():
        env = SubprocVecEnv([make_env(args.seed + i) for i in range(n_envs)])
    
    # Get observation space info
    obs = env.reset()
    print(f"Global obs shape: {obs['global'].shape}")
    print(f"Local obs shape: {obs['local'].shape}")
    
    # Choose feature extractor
    if args.model == "hdorl":
        extractor_class = HDORLExtractor
        extractor_kwargs = {"subgoal_dim": 64}
    else:
        extractor_class = DORLExtractor
        extractor_kwargs = {}
    
    # --- Resume from checkpoint logic ---
    resumed_from = None
    steps_completed = 0
    
    if args.resume:
        progress_file = os.path.join(exp_dir, "progress.json")
        checkpoint_dir = os.path.join(exp_dir, "checkpoints")
        
        # Find latest checkpoint
        latest_checkpoint = None
        if os.path.isdir(checkpoint_dir):
            checkpoints = sorted(
                [f for f in os.listdir(checkpoint_dir) if f.endswith(".zip")],
                key=lambda f: int(''.join(filter(str.isdigit, f)) or '0'),
            )
            if checkpoints:
                latest_checkpoint = os.path.join(checkpoint_dir, checkpoints[-1])
        
        # Also check progress.json for the most accurate step count
        already_completed = False
        if os.path.exists(progress_file):
            with open(progress_file) as f:
                progress_data = json.load(f)
                steps_completed = progress_data.get("steps_completed", 0)
                already_completed = progress_data.get("completed", False)
        elif latest_checkpoint:
            # Extract step count from checkpoint filename (model_XXXXX_steps.zip)
            import re
            match = re.search(r'(\d+)_steps', os.path.basename(latest_checkpoint))
            if match:
                steps_completed = int(match.group(1))
        
        if latest_checkpoint and steps_completed > 0:
            resumed_from = latest_checkpoint
            remaining_steps = args.timesteps - steps_completed
            # Skip if steps exceed target OR if progress.json says completed
            # (with same target). The completed flag handles edge cases where
            # checkpoint/progress gaps make steps_completed < target even though
            # learn() finished successfully.
            if remaining_steps <= 0 or (already_completed and progress_data.get("total_target") == args.timesteps):
                print(f"\nAlready completed {steps_completed:,}/{args.timesteps:,} steps. Nothing to do.")
                env.close()
                return
            print(f"\n--- Resuming from checkpoint ---")
            print(f"Checkpoint: {os.path.basename(latest_checkpoint)}")
            print(f"Steps completed: {steps_completed:,}/{args.timesteps:,}")
            print(f"Remaining: {remaining_steps:,} steps")
            print(f"-------------------------------")
        else:
            print("\nNo checkpoint found to resume from. Starting fresh.")
            args.resume = False
            steps_completed = 0  # Reset so progress.json doesn't inherit stale count
    
    # Log parameter counts for fairness verification
    print(f"\n--- Parameter Count ---")
    from gymnasium import spaces
    test_obs_space = spaces.Dict({
        "global": spaces.Box(low=0, high=255, shape=obs['global'].shape[1:], dtype=np.uint8),
        "local": spaces.Box(low=0, high=255, shape=obs['local'].shape[1:], dtype=np.uint8),
    })
    test_extractor = extractor_class(test_obs_space, **extractor_kwargs)
    extractor_params = sum(p.numel() for p in test_extractor.parameters())
    print(f"{args.model.upper()} extractor parameters: {extractor_params:,}")
    del test_extractor
    
    # Create PPO model (or load from checkpoint)
    print(f"\nCreating PPO model with {args.model.upper()} extractor...", flush=True)
    
    policy_kwargs = {
        "features_extractor_class": extractor_class,
        "features_extractor_kwargs": extractor_kwargs,
        "net_arch": [],  # No extra MLP layers — extractor output (64) feeds directly to action/value heads
    }
    
    if resumed_from:
        # Load model from checkpoint and attach new env
        model = PPO.load(
            resumed_from,
            env=env,
            device=args.device,
            # Override tensorboard log path to continue logging
            tensorboard_log=os.path.join(exp_dir, "tensorboard"),
        )
        remaining_timesteps = args.timesteps - steps_completed
        print(f"Model loaded from checkpoint. Training {remaining_timesteps:,} more steps.")
    else:
        model = PPO(
            "MultiInputPolicy",
            env,
            verbose=0,  # Suppress SB3 logging - use RichProgressCallback instead
            learning_rate=3e-4,   # Table IV
            n_steps=2048,         # Table IV (rollout length)
            batch_size=64,        # SB3 default (paper ref [22])
            n_epochs=10,          # SB3 default (paper ref [22])
            gamma=0.99,           # Table IV / SB3 default
            ent_coef=args.ent_coef,  # Default 0.0 (DORL paper), 0.01 for entropy ablation
            policy_kwargs=policy_kwargs,
            tensorboard_log=os.path.join(exp_dir, "tensorboard"),
            device=args.device,
            seed=args.seed,
        )
        remaining_timesteps = args.timesteps
    
    # Callbacks
    checkpoint_callback = CheckpointCallback(
        save_freq=5000,
        save_path=os.path.join(exp_dir, "checkpoints"),
        name_prefix="model",
    )
    
    # Rich progress bar with metrics
    progress_callback = RichProgressCallback(
        total_timesteps=remaining_timesteps,
        update_freq=1000,  # Update every 1000 steps
        already_completed=steps_completed,  # For resume: show overall progress
    )
    
    # Train
    print(f"\nStarting training for {remaining_timesteps:,} timesteps...\n", flush=True)
    
    try:
        model.learn(
            total_timesteps=remaining_timesteps,
            callback=[checkpoint_callback, progress_callback],
            progress_bar=False,  # Use RichProgressCallback instead
            reset_num_timesteps=not args.resume,  # Keep step counter when resuming
        )
        training_completed = True
    except KeyboardInterrupt:
        print("\n\nTraining interrupted by user")
        training_completed = False
    finally:
        # Calculate duration
        end_time = time.time()
        duration_sec = end_time - start_time
        duration_str = f"{duration_sec/3600:.2f} hours" if duration_sec > 3600 else f"{duration_sec/60:.1f} min"
        
        # Only save final_model.zip on successful completion.
        # Interrupted runs keep their checkpoints for resume.
        if training_completed:
            model_path = os.path.join(exp_dir, "final_model")
            model.save(model_path)
            print(f"\nModel saved to: {model_path}")
        else:
            # Remove any stale final_model.zip from a previous attempt
            stale_final = os.path.join(exp_dir, "final_model.zip")
            if os.path.exists(stale_final):
                os.remove(stale_final)
                print(f"\nRemoved stale final_model.zip (training was interrupted)")
        
        # Get final metrics from progress callback
        final_reward = progress_callback.ep_rew_mean if hasattr(progress_callback, 'ep_rew_mean') else "N/A"
        final_success = f"{progress_callback.success_rate:.1%}" if hasattr(progress_callback, 'success_rate') else "N/A"
        avg_fps = f"{progress_callback.fps:.1f}" if hasattr(progress_callback, 'fps') else "N/A"
        
        # Total steps: model.num_timesteps is the authoritative count.
        # - Fresh (reset_num_timesteps=True): counts from 0 → session total
        # - Resume (reset_num_timesteps=False): global total including checkpoint steps
        # Use max with prior steps_completed to handle edge case where progress.json
        # tracked more steps than the latest checkpoint contained.
        total_steps = max(steps_completed, model.num_timesteps)
        
        # Save progress.json (for resume tracking)
        progress_file = os.path.join(exp_dir, "progress.json")
        progress_data = {
            "steps_completed": total_steps,
            "total_target": args.timesteps,
            # If learn() finished without error, all requested remaining_timesteps
            # were trained. Trust the completion flag regardless of exact step count,
            # since SB3 rounds to rollout boundaries and checkpoint/progress gaps
            # can make total_steps slightly below target.
            "completed": training_completed,
            "last_updated": datetime.now().isoformat(),
            "resumed_from": resumed_from,
        }
        with open(progress_file, "w") as f:
            json.dump(progress_data, f, indent=2)
        
        # Save results summary
        results_path = os.path.join(exp_dir, "results.md")
        with open(results_path, "w") as f:
            f.write(f"# Experiment Results: {args.exp_name}\n\n")
            f.write(f"## Configuration\n\n")
            f.write(f"| Parameter | Value |\n")
            f.write(f"|-----------|-------|\n")
            f.write(f"| Game | {game_name} |\n")
            f.write(f"| Training Levels | {train_levels if train_levels else [args.level]} |\n")
            f.write(f"| Model | {args.model.upper()} |\n")
            f.write(f"| Timesteps | {args.timesteps:,} |\n")
            f.write(f"| Seed | {args.seed} |\n")
            f.write(f"| Device | {args.device} |\n")
            f.write(f"| Parameters | {extractor_params:,} |\n")
            f.write(f"\n## Hyperparameters\n\n")
            f.write(f"| Parameter | Value |\n")
            f.write(f"|-----------|-------|\n")
            f.write(f"| Learning Rate | 3e-4 |\n")
            f.write(f"| N Steps | 2048 |\n")
            f.write(f"| Batch Size | 64 |\n")
            f.write(f"| N Epochs | 10 |\n")
            f.write(f"| Gamma | 0.99 |\n")
            f.write(f"| GAE Lambda | 0.95 |\n")
            f.write(f"| Clip Range | 0.2 |\n")
            f.write(f"| Entropy Coef | {args.ent_coef} |\n")
            f.write(f"| Net Arch | [] (no extra MLP) |\n")
            f.write(f"\n## Results\n\n")
            f.write(f"| Metric | Value |\n")
            f.write(f"|--------|-------|\n")
            f.write(f"| Status | {'Completed' if training_completed else 'Interrupted'} |\n")
            f.write(f"| Total Steps | {total_steps:,} |\n")
            f.write(f"| Duration | {duration_str} |\n")
            f.write(f"| Avg FPS | {avg_fps} |\n")
            f.write(f"| Final Reward (mean) | {final_reward} |\n")
            f.write(f"| Final Success Rate | {final_success} |\n")
            f.write(f"\n## Observations\n\n")
            f.write(f"- Global shape: {obs['global'].shape}\n")
            f.write(f"- Local shape: {obs['local'].shape}\n")
            f.write(f"\n## Timestamps\n\n")
            f.write(f"- Started: {start_datetime}\n")
            f.write(f"- Ended: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write(f"\n## Files\n\n")
            f.write(f"- Model: `final_model.zip`\n")
            f.write(f"- Checkpoints: `checkpoints/`\n")
            f.write(f"- TensorBoard: `tensorboard/`\n")
        
        print(f"Results saved to: {results_path}")
    
    env.close()
    print("\nTraining complete!")


if __name__ == "__main__":
    main()
