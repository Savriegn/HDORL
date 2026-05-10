"""MiniGrid vectorized FPS benchmark + GPU acceleration test."""
import gymnasium as gym
import numpy as np
import time
import minigrid
from minigrid.wrappers import FullyObsWrapper, ImgObsWrapper
from stable_baselines3.common.vec_env import SubprocVecEnv, DummyVecEnv


def make_img_env(env_name, seed):
    """Create env returning only image obs (no dict/mission)."""
    def _init():
        env = FullyObsWrapper(gym.make(env_name))
        env = ImgObsWrapper(env)
        env.reset(seed=seed)
        return env
    return _init


if __name__ == "__main__":
    env_name = "MiniGrid-DoorKey-8x8-v0"
    
    # --- DummyVecEnv (sequential, same process) ---
    print("=" * 60)
    print("DummyVecEnv (8 envs, sequential)")
    print("=" * 60)
    vec_env = DummyVecEnv([make_img_env(env_name, i) for i in range(8)])
    obs = vec_env.reset()
    print(f"  Obs shape: {obs.shape}, dtype: {obs.dtype}")
    
    n_steps = 10000
    start = time.perf_counter()
    for i in range(n_steps):
        actions = [vec_env.action_space.sample() for _ in range(8)]
        obs, rewards, dones, infos = vec_env.step(actions)
    elapsed = time.perf_counter() - start
    total = n_steps * 8
    dummy_fps = total / elapsed
    print(f"  {dummy_fps:.0f} FPS ({elapsed:.2f}s for {total} steps)")
    vec_env.close()
    
    # --- SubprocVecEnv (parallel processes) ---
    print("\n" + "=" * 60)
    print("SubprocVecEnv (8 envs, parallel)")
    print("=" * 60)
    vec_env = SubprocVecEnv([make_img_env(env_name, i) for i in range(8)])
    obs = vec_env.reset()
    
    start = time.perf_counter()
    for i in range(n_steps):
        actions = [vec_env.action_space.sample() for _ in range(8)]
        obs, rewards, dones, infos = vec_env.step(actions)
    elapsed = time.perf_counter() - start
    total = n_steps * 8
    subproc_fps = total / elapsed
    print(f"  {subproc_fps:.0f} FPS ({elapsed:.2f}s for {total} steps)")
    vec_env.close()
    
    best_fps = max(dummy_fps, subproc_fps)
    
    # --- Time estimates ---
    print(f"\n{'=' * 60}")
    print("TIME ESTIMATES (env stepping only)")
    print(f"{'=' * 60}")
    print(f"  MiniGrid vectorized: ~{best_fps:.0f} FPS")
    for target in [1_000_000, 5_000_000, 10_000_000]:
        hours = target / best_fps / 3600
        print(f"    {target/1e6:.0f}M steps = {hours:.2f}h ({hours*60:.0f} min)")
    
    print(f"\n  GVGAI vectorized: ~44 FPS")
    for target in [1_000_000, 5_000_000, 10_000_000]:
        hours = target / 44 / 3600
        print(f"    {target/1e6:.0f}M steps = {hours:.1f}h")
    
    # --- GPU acceleration test ---
    print(f"\n{'=' * 60}")
    print("GPU ACCELERATION TEST (PPO training)")
    print(f"{'=' * 60}")
    
    import torch
    print(f"  PyTorch: {torch.__version__}")
    print(f"  CUDA available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"  GPU: {torch.cuda.get_device_name(0)}")
        print(f"  VRAM: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
    
    from stable_baselines3 import PPO
    from stable_baselines3.common.vec_env import VecTransposeImage
    from gymnasium.wrappers import FlattenObservation
    
    # MiniGrid obs is 8x8x3 (symbolic, not pixels) — too small for CnnPolicy
    # Use MlpPolicy with flattened obs (192 features) — matches real use case
    def make_flat_env(env_name, seed):
        def _init():
            env = FullyObsWrapper(gym.make(env_name))
            env = ImgObsWrapper(env)
            env = FlattenObservation(env)
            env.reset(seed=seed)
            return env
        return _init
    
    vec_env = SubprocVecEnv([make_flat_env(env_name, i) for i in range(8)])
    
    # CPU training
    print("\n  Training PPO/MlpPolicy on CPU (2048 steps)...")
    model_cpu = PPO("MlpPolicy", vec_env, n_steps=256, batch_size=64, 
                     n_epochs=4, verbose=0, device="cpu")
    start = time.perf_counter()
    model_cpu.learn(total_timesteps=2048)
    cpu_time = time.perf_counter() - start
    cpu_fps = 2048 / cpu_time
    print(f"    CPU: {cpu_fps:.0f} FPS ({cpu_time:.2f}s)")
    del model_cpu
    
    if torch.cuda.is_available():
        # GPU warmup
        print(f"\n  Training PPO/MlpPolicy on GPU (2048 steps, warmup)...")
        model_gpu = PPO("MlpPolicy", vec_env, n_steps=256, batch_size=64,
                         n_epochs=4, verbose=0, device="cuda")
        model_gpu.learn(total_timesteps=2048)  # warmup
        
        # GPU timed run
        print(f"  Training PPO on GPU (20480 steps, timed)...")
        start = time.perf_counter()
        model_gpu.learn(total_timesteps=20480)
        gpu_time = time.perf_counter() - start
        gpu_fps = 20480 / gpu_time
        print(f"    GPU: {gpu_fps:.0f} FPS ({gpu_time:.2f}s)")
        
        # Longer sustained run
        print(f"\n  Training PPO on GPU (102400 steps, sustained)...")
        model_gpu2 = PPO("MlpPolicy", vec_env, n_steps=256, batch_size=64,
                          n_epochs=4, verbose=0, device="cuda")
        model_gpu2.learn(total_timesteps=2048)  # warmup
        start = time.perf_counter()
        model_gpu2.learn(total_timesteps=102400)
        gpu_time2 = time.perf_counter() - start
        sustained_fps = 102400 / gpu_time2
        print(f"    GPU sustained: {sustained_fps:.0f} FPS ({gpu_time2:.2f}s)")
        
        print(f"\n  === SUMMARY ===")
        print(f"    CPU PPO:  {cpu_fps:.0f} FPS")
        print(f"    GPU PPO:  {sustained_fps:.0f} FPS")
        print(f"    Speedup:  {sustained_fps/cpu_fps:.1f}x")
        
        # Project experiment time with GPU training
        print(f"\n  === EXPERIMENT TIME (GPU PPO, 10 seeds each) ===")
        for target in [1_000_000, 5_000_000, 10_000_000]:
            hours_per = target / sustained_fps / 3600
            total_hours = hours_per * 10
            print(f"    {target/1e6:.0f}M steps: {hours_per:.2f}h/seed × 10 seeds = {total_hours:.1f}h total")
        
        del model_gpu, model_gpu2
    
    vec_env.close()
    print("\nDone.")
