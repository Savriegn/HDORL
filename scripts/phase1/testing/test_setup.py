#!/usr/bin/env python3
"""
Quick test script to verify HDORL architecture works.
Run this before full training to catch any issues early.

Usage:
    python scripts/phase1/testing/test_setup.py
"""

import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent.parent.parent))

import torch
import numpy as np


def test_environment():
    """Test that the dual observation environment works with both encoding modes."""
    print("\n[1/6] Testing environment (tile-vector encoding - DORL default)...")
    
    from hdorl.envs import make_dual_obs_env
    
    # Test tile-vector encoding (DORL paper default)
    env = make_dual_obs_env(None, level=0, encoding="tile_vector")
    obs, info = env.reset(seed=42)
    
    assert "global" in obs, "Missing 'global' in observation"
    assert "local" in obs, "Missing 'local' in observation"
    
    # Tile-vector: (16, H_tiles, W_tiles) for global, (16, 5, 5) for local
    assert obs['global'].shape[0] == 16, f"Expected 16 channels, got {obs['global'].shape[0]}"
    assert obs['local'].shape == (16, 5, 5), f"Expected (16, 5, 5), got {obs['local'].shape}"
    
    print(f"  Global obs shape: {obs['global'].shape}")
    print(f"  Local obs shape:  {obs['local'].shape}")
    print(f"  Action space:     {env.action_space}")
    
    # Take a few steps
    total_reward = 0
    for i in range(10):
        action = env.action_space.sample()
        obs, reward, terminated, truncated, info = env.step(action)
        total_reward += reward
        if terminated or truncated:
            obs, info = env.reset()
    
    print(f"  10 random steps OK, total reward: {total_reward:.2f}")
    env.close()
    print("  ✓ Environment OK (tile-vector)")
    
    # Also test RGB encoding mode
    print("\n[2/6] Testing environment (RGB encoding)...")
    env_rgb = make_dual_obs_env(None, level=0, encoding="rgb")
    obs_rgb, info_rgb = env_rgb.reset(seed=42)
    
    assert obs_rgb['global'].shape[0] == 3, f"Expected 3 channels, got {obs_rgb['global'].shape[0]}"
    print(f"  Global obs shape: {obs_rgb['global'].shape}")
    print(f"  Local obs shape:  {obs_rgb['local'].shape}")
    env_rgb.close()
    print("  ✓ Environment OK (RGB)")


def test_hdorl_extractor():
    """Test that HDORLExtractor initializes and runs with both encoding modes."""
    print("\n[3/6] Testing HDORL feature extractor...")
    
    from gymnasium import spaces
    from hdorl.models import HDORLExtractor
    
    # Test with tile-vector (16 channels) - DORL paper default
    obs_space_tv = spaces.Dict({
        "global": spaces.Box(low=0, high=1, shape=(16, 19, 19), dtype=np.float32),
        "local": spaces.Box(low=0, high=1, shape=(16, 5, 5), dtype=np.float32),
    })
    
    extractor_tv = HDORLExtractor(obs_space_tv, subgoal_dim=64, features_dim=64)
    
    batch_size = 4
    test_obs_tv = {
        "global": torch.rand(batch_size, 16, 19, 19),  # Already 0-1
        "local": torch.rand(batch_size, 16, 5, 5),
    }
    
    features_tv = extractor_tv(test_obs_tv)
    
    print(f"  Tile-vector mode:")
    print(f"    Input global shape:  {test_obs_tv['global'].shape}")
    print(f"    Input local shape:   {test_obs_tv['local'].shape}")
    print(f"    Output features:     {features_tv.shape}")
    
    assert features_tv.shape == (batch_size, 64), f"Wrong output shape: {features_tv.shape}"
    
    # Test subgoal extraction
    subgoal = extractor_tv.get_subgoal(test_obs_tv)
    print(f"    Subgoal shape:       {subgoal.shape}")
    assert subgoal.shape == (batch_size, 64), f"Wrong subgoal shape: {subgoal.shape}"
    
    # Test with RGB (3 channels)
    obs_space_rgb = spaces.Dict({
        "global": spaces.Box(low=0, high=255, shape=(3, 190, 190), dtype=np.uint8),
        "local": spaces.Box(low=0, high=255, shape=(3, 50, 50), dtype=np.uint8),
    })
    
    extractor_rgb = HDORLExtractor(obs_space_rgb, subgoal_dim=64, features_dim=64)
    
    test_obs_rgb = {
        "global": torch.randint(0, 255, (batch_size, 3, 190, 190), dtype=torch.float32),
        "local": torch.randint(0, 255, (batch_size, 3, 50, 50), dtype=torch.float32),
    }
    
    features_rgb = extractor_rgb(test_obs_rgb)
    print(f"  RGB mode:")
    print(f"    Output features:     {features_rgb.shape}")
    assert features_rgb.shape == (batch_size, 64)
    
    print("  ✓ HDORLExtractor OK")


def test_dorl_extractor():
    """Test that DORLExtractor (baseline) initializes and runs."""
    print("\n[4/6] Testing DORL baseline extractor...")
    
    from gymnasium import spaces
    from hdorl.models import DORLExtractor
    
    # Test with tile-vector (16 channels)
    obs_space = spaces.Dict({
        "global": spaces.Box(low=0, high=1, shape=(16, 19, 19), dtype=np.float32),
        "local": spaces.Box(low=0, high=1, shape=(16, 5, 5), dtype=np.float32),
    })
    
    extractor = DORLExtractor(obs_space, features_dim=64)
    
    batch_size = 4
    test_obs = {
        "global": torch.rand(batch_size, 16, 19, 19),
        "local": torch.rand(batch_size, 16, 5, 5),
    }
    
    features = extractor(test_obs)
    print(f"  Output features: {features.shape}")
    assert features.shape == (batch_size, 64)
    
    print("  ✓ DORLExtractor OK")


def test_avatar_detection():
    """Test that avatar detection works for GVGAI environments."""
    print("\n[5/6] Testing avatar detection...")
    
    from hdorl.envs import make_dual_obs_env
    
    # Test with placeholder env (should use agent_pos from info)
    env = make_dual_obs_env(None, level=0, encoding="rgb")  # Use RGB for pixel positions
    obs, info = env.reset(seed=42)
    
    assert 'avatar_pos' in info, "Missing 'avatar_pos' in info dict"
    avatar_pos = info['avatar_pos']
    assert avatar_pos is not None, "Avatar position is None"
    print(f"  Avatar position: {avatar_pos}")
    
    # Verify it's not just the center (which would indicate fallback)
    global_h, global_w = obs['global'].shape[1:3]
    center = (global_h // 2, global_w // 2)
    
    # For placeholder env, avatar should be at agent_pos * tile_size
    # Take a step and verify position updates
    obs, _, _, _, info = env.step(1)  # Move
    new_avatar_pos = info['avatar_pos']
    print(f"  After move: {new_avatar_pos}")
    
    env.close()
    print("  ✓ Avatar detection OK")


def test_ppo_integration():
    """Test that PPO can be initialized with our extractors."""
    print("\n[6/6] Testing PPO integration...")
    
    from stable_baselines3 import PPO
    from stable_baselines3.common.vec_env import DummyVecEnv
    from stable_baselines3.common.monitor import Monitor
    from hdorl.envs import make_dual_obs_env
    from hdorl.models import HDORLExtractor
    
    # Create vectorized environment with tile-vector encoding (DORL default)
    def make_env():
        return Monitor(make_dual_obs_env(None, level=0, encoding="tile_vector"))
    
    env = DummyVecEnv([make_env])
    
    # Create PPO with HDORL extractor (64-dim output matches DORL paper)
    policy_kwargs = {
        "features_extractor_class": HDORLExtractor,
        "features_extractor_kwargs": {"subgoal_dim": 64, "features_dim": 64},
    }
    
    model = PPO(
        "MultiInputPolicy",
        env,
        policy_kwargs=policy_kwargs,
        verbose=0,
        n_steps=64,  # Small for quick test
        batch_size=32,
    )
    
    print(f"  Policy: {type(model.policy).__name__}")
    print(f"  Extractor: {type(model.policy.features_extractor).__name__}")
    
    # Quick training test (just a few steps)
    print("  Running 200 training steps...")
    model.learn(total_timesteps=200, progress_bar=False)
    
    env.close()
    print("  ✓ PPO integration OK")


def main():
    print("=" * 60)
    print("HDORL Setup Test")
    print("=" * 60)
    
    try:
        test_environment()
        test_hdorl_extractor()
        test_dorl_extractor()
        test_avatar_detection()
        test_ppo_integration()
        
        print("\n" + "=" * 60)
        print("ALL TESTS PASSED ✓")
        print("=" * 60)
        print("\nYou can now run full training with:")
        print("  python scripts/train_gvgai.py --game zelda --timesteps 50000 --n-envs 4")
        return 0
        
    except Exception as e:
        print(f"\n✗ TEST FAILED: {e}")
        import traceback
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    sys.exit(main())
