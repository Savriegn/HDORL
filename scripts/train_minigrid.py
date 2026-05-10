#!/usr/bin/env python
"""
Train HDORL/DORL on MiniGrid environments (Phase 2).

Usage:
    python scripts/train_minigrid.py --game obstacles --model hdorl --timesteps 10000000
    python scripts/train_minigrid.py --game doorkey --model dorl --seed 42
    python scripts/train_minigrid.py --game multiroom --model hdorl --timesteps 100000  # Quick test

Games:
    obstacles  → MiniGrid-Dynamic-Obstacles-6x6-v0  (dense reward via wrapper)
    doorkey    → MiniGrid-DoorKey-16x16-v0          (periodic reward via wrapper)
    multiroom  → MiniGrid-MultiRoom-N6-v0           (sparse, default reward)
"""

import argparse
import os
import sys

# Suppress gym deprecation notices in main process (emitted via print to stderr by gym_notices)
import contextlib as _ctxlib
with open(os.devnull, 'w') as _devnull, _ctxlib.redirect_stderr(_devnull):
    import gym  # noqa: F401 — pre-import to suppress notices before any transitive import

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# Game configurations: short name → MiniGrid env ID + reward type
GAME_CONFIGS = {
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


def parse_args():
    parser = argparse.ArgumentParser(description="Train HDORL/DORL on MiniGrid (Phase 2)")
    parser.add_argument("--game", type=str, required=True,
                        choices=list(GAME_CONFIGS.keys()),
                        help="Game: obstacles (dense), doorkey (periodic), multiroom (sparse)")
    parser.add_argument("--model", type=str, default="dorl", choices=["hdorl", "dorl"],
                        help="Model architecture")
    parser.add_argument("--timesteps", type=int, default=10_000_000,
                        help="Total training timesteps (default: 10M)")
    parser.add_argument("--exp-name", type=str, default=None,
                        help="Experiment name (default: {game}_{model}_s{seed})")
    parser.add_argument("--seed", type=int, default=42,
                        help="Random seed")
    parser.add_argument("--device", type=str, default="cuda",
                        help="Device: cuda (default), cpu, or auto")
    parser.add_argument("--n-envs", type=int, default=8,
                        help="Number of parallel environments (default: 8)")
    parser.add_argument("--resume", action="store_true",
                        help="Resume training from latest checkpoint")
    parser.add_argument("--ent-coef", type=float, default=0.0,
                        help="Entropy coefficient for PPO (default: 0.0)")
    parser.add_argument("--fc-hidden-dim", type=int, default=0,
                        help="Hidden dim for deeper combined FC head (0=shallow, default: 0)")
    return parser.parse_args()


def main():
    args = parse_args()
    game_config = GAME_CONFIGS[args.game]
    env_id = game_config["env_id"]
    reward_type = game_config["reward_type"]

    # Import dependencies
    print("Loading dependencies...", flush=True)
    import torch
    import numpy as np
    import json
    import time
    from datetime import datetime
    from stable_baselines3 import PPO
    from stable_baselines3.common.callbacks import CheckpointCallback
    from stable_baselines3.common.vec_env import SubprocVecEnv
    from hdorl.models.minigrid_feature_extractor import (
        MiniGridHDORLExtractor, MiniGridDORLExtractor,
    )
    from hdorl.utils.callbacks import RichProgressCallback

    # Set seeds
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    # Experiment name
    if args.exp_name is None:
        args.exp_name = f"{args.game}_{args.model}_s{args.seed}"

    exp_dir = os.path.join("experiments", args.exp_name)
    os.makedirs(exp_dir, exist_ok=True)

    start_time = time.time()
    start_datetime = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    print("=" * 60)
    print("MiniGrid Training (Phase 2)")
    print("=" * 60)
    print(f"Game:       {args.game} ({env_id})")
    print(f"Reward:     {reward_type}")
    print(f"Model:      {args.model.upper()}")
    print(f"Timesteps:  {args.timesteps:,}")
    print(f"Seed:       {args.seed}")
    print(f"Device:     {args.device}")
    print(f"Exp Dir:    {exp_dir}")
    print("=" * 60)

    # Create vectorized environment
    # Each SubprocVecEnv worker imports minigrid in its own process
    _env_id = env_id
    _reward_type = reward_type

    def make_env(seed):
        def _init():
            import sys, os
            # Suppress gym deprecation notices (emitted via print to stderr by gym_notices, not warnings module)
            _stderr = sys.stderr
            sys.stderr = open(os.devnull, 'w')
            import minigrid  # noqa: F401 — registers envs in worker process
            sys.stderr.close()
            sys.stderr = _stderr

            from hdorl.envs.minigrid_dual_obs_wrapper import make_minigrid_dual_obs_env
            from stable_baselines3.common.monitor import Monitor as _Monitor

            env = make_minigrid_dual_obs_env(_env_id, reward_type=_reward_type)
            env = _Monitor(env)
            env.reset(seed=seed)
            return env
        return _init

    n_envs = args.n_envs
    print(f"\nCreating {n_envs} parallel {args.game} environments...", flush=True)
    env = SubprocVecEnv([make_env(args.seed + i) for i in range(n_envs)])

    # Get observation space info
    obs = env.reset()
    print(f"Global obs shape: {obs['global'].shape}")
    print(f"Local obs shape:  {obs['local'].shape}")

    # Choose feature extractor
    if args.model == "hdorl":
        extractor_class = MiniGridHDORLExtractor
        extractor_kwargs = {"subgoal_dim": 64}
    else:
        extractor_class = MiniGridDORLExtractor
        extractor_kwargs = {}

    if args.fc_hidden_dim > 0:
        extractor_kwargs["fc_hidden_dim"] = args.fc_hidden_dim

    # --- Resume from checkpoint logic ---
    resumed_from = None
    steps_completed = 0

    if args.resume:
        progress_file = os.path.join(exp_dir, "progress.json")
        checkpoint_dir = os.path.join(exp_dir, "checkpoints")

        # Check progress.json first for completion status
        already_completed = False
        progress_data = {}
        if os.path.exists(progress_file):
            with open(progress_file) as f:
                progress_data = json.load(f)
                steps_completed = progress_data.get("steps_completed", 0)
                already_completed = progress_data.get("completed", False)

        if already_completed and progress_data.get("total_target") == args.timesteps:
            print(f"\nAlready completed {steps_completed:,}/{args.timesteps:,} steps. Nothing to do.")
            env.close()
            return

        # Find latest checkpoint (intermediate or final)
        latest_checkpoint = None
        final_model = os.path.join(exp_dir, "final_model.zip")
        if os.path.isdir(checkpoint_dir):
            checkpoints = sorted(
                [f for f in os.listdir(checkpoint_dir) if f.endswith(".zip")],
                key=lambda f: int(''.join(filter(str.isdigit, f)) or '0'),
            )
            if checkpoints:
                latest_checkpoint = os.path.join(checkpoint_dir, checkpoints[-1])

        # Fall back to final_model.zip if no intermediate checkpoints
        if latest_checkpoint is None and os.path.exists(final_model):
            latest_checkpoint = final_model

        # Infer steps from checkpoint filename if progress.json was absent
        if steps_completed == 0 and latest_checkpoint and latest_checkpoint != final_model:
            import re
            match = re.search(r'(\d+)_steps', os.path.basename(latest_checkpoint))
            if match:
                steps_completed = int(match.group(1))

        if latest_checkpoint and steps_completed > 0:
            resumed_from = latest_checkpoint
            remaining_steps = args.timesteps - steps_completed
            if remaining_steps <= 0:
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
            steps_completed = 0

    # Log parameter counts for fairness verification
    print(f"\n--- Parameter Count ---")
    from gymnasium import spaces
    test_obs_space = spaces.Dict({
        "global": spaces.Box(low=0, high=1, shape=obs['global'].shape[1:], dtype=np.float32),
        "local": spaces.Box(low=0, high=1, shape=obs['local'].shape[1:], dtype=np.float32),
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
        "net_arch": [],  # No extra MLP — extractor output feeds directly to action/value heads
    }

    if resumed_from:
        model = PPO.load(
            resumed_from,
            env=env,
            device=args.device,
            tensorboard_log=os.path.join(exp_dir, "tensorboard"),
        )
        remaining_timesteps = args.timesteps - steps_completed
        print(f"Model loaded from checkpoint. Training {remaining_timesteps:,} more steps.")
    else:
        model = PPO(
            "MultiInputPolicy",
            env,
            verbose=0,
            learning_rate=3e-4,
            n_steps=2048,
            batch_size=64,
            n_epochs=10,
            gamma=0.99,
            ent_coef=args.ent_coef,
            policy_kwargs=policy_kwargs,
            tensorboard_log=os.path.join(exp_dir, "tensorboard"),
            device=args.device,
            seed=args.seed,
        )
        remaining_timesteps = args.timesteps

    # Callbacks
    # save_freq is in terms of _on_step calls (1 call = n_envs timesteps)
    checkpoint_callback = CheckpointCallback(
        save_freq=max(remaining_timesteps // 20 // n_envs, 1),  # ~20 checkpoints
        save_path=os.path.join(exp_dir, "checkpoints"),
        name_prefix="model",
    )

    progress_callback = RichProgressCallback(
        total_timesteps=remaining_timesteps,
        update_freq=5000,
        already_completed=steps_completed,
    )

    # Train
    print(f"\nStarting training for {remaining_timesteps:,} timesteps...\n", flush=True)

    try:
        model.learn(
            total_timesteps=remaining_timesteps,
            callback=[checkpoint_callback, progress_callback],
            progress_bar=False,
            reset_num_timesteps=not args.resume,
        )
        training_completed = True
    except KeyboardInterrupt:
        print("\n\nTraining interrupted by user")
        training_completed = False
    finally:
        end_time = time.time()
        duration_sec = end_time - start_time
        duration_str = f"{duration_sec/3600:.2f} hours" if duration_sec > 3600 else f"{duration_sec/60:.1f} min"

        if training_completed:
            model_path = os.path.join(exp_dir, "final_model")
            model.save(model_path)
            print(f"\nModel saved to: {model_path}")
        else:
            stale_final = os.path.join(exp_dir, "final_model.zip")
            if os.path.exists(stale_final):
                os.remove(stale_final)

        # Final metrics
        final_reward = progress_callback.ep_rew_mean if hasattr(progress_callback, 'ep_rew_mean') else "N/A"
        final_success = f"{progress_callback.success_rate:.1%}" if hasattr(progress_callback, 'success_rate') else "N/A"
        avg_fps = f"{progress_callback.fps:.1f}" if hasattr(progress_callback, 'fps') else "N/A"

        total_steps = max(steps_completed, model.num_timesteps)

        # Save progress.json
        progress_file = os.path.join(exp_dir, "progress.json")
        progress_data = {
            "steps_completed": total_steps,
            "total_target": args.timesteps,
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
            f.write(f"| Game | {args.game} ({env_id}) |\n")
            f.write(f"| Reward Type | {reward_type} |\n")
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
