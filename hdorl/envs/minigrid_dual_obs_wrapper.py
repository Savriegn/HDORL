"""
Dual Observation Wrapper for MiniGrid

Provides both global (full grid) and local (agent-view partial) observations
for hierarchical processing in HDORL/DORL.

Global: Full grid with agent visible (absolute coordinates, top-down)
Local: Agent-centric partial obs (ego-centric, directional, 7×7)

Both observations are one-hot encoded:
- Object type: 11 classes (unseen, empty, wall, floor, door, key, ball, box, goal, lava, agent)
- Color: 6 classes (red, green, blue, purple, yellow, grey)
- State: 3 classes (open, closed, locked)
- Total: 20 channels per cell

Output format: {"global": (20, W, H), "local": (20, 7, 7)} float32 in [0, 1]

Reference: MiniGrid 3.0.0 (Farama Foundation), OneHotPartialObsWrapper encoding scheme.
"""

import numpy as np
import gymnasium as gym
from gymnasium import spaces

# MiniGrid encoding dimensions (from minigrid.core.constants)
NUM_OBJECT_TYPES = 11  # unseen(0)..agent(10)
NUM_COLORS = 6         # red(0)..grey(5)
NUM_STATES = 3         # open(0), closed(1), locked(2)
NUM_ONE_HOT_CHANNELS = NUM_OBJECT_TYPES + NUM_COLORS + NUM_STATES  # 20

# Agent encoding constants (from minigrid.core.constants)
OBJECT_IDX_AGENT = 10
COLOR_IDX_RED = 0


def one_hot_encode(img):
    """Convert MiniGrid compact encoding (H, W, 3) to one-hot (20, H, W).

    Input: (H, W, 3) uint8 array where channels are [object_type, color, state]
    Output: (20, H, W) float32 binary array

    Channel layout: [obj_0..obj_10, color_0..color_5, state_0..state_2]
    """
    h, w = img.shape[:2]
    encoded = np.zeros((NUM_ONE_HOT_CHANNELS, h, w), dtype=np.float32)

    # Object type (input channel 0 → output channels 0-10)
    for i in range(NUM_OBJECT_TYPES):
        encoded[i] = (img[:, :, 0] == i)

    # Color (input channel 1 → output channels 11-16)
    for i in range(NUM_COLORS):
        encoded[NUM_OBJECT_TYPES + i] = (img[:, :, 1] == i)

    # State (input channel 2 → output channels 17-19)
    for i in range(NUM_STATES):
        encoded[NUM_OBJECT_TYPES + NUM_COLORS + i] = (img[:, :, 2] == i)

    return encoded


class MiniGridDualObsWrapper(gym.ObservationWrapper):
    """
    Wraps a MiniGrid environment to provide dual observations.

    Global: Full grid observation (all cells visible, absolute coordinates).
            The agent is drawn on the grid at its current position.
    Local:  Partial observation (ego-centric, rotated to agent's facing
            direction, 7×7 grid with limited visibility).

    Both are one-hot encoded to (20, H, W) float32.

    This is the MiniGrid analog of Phase 1's DualObservationWrapper for GVGAI,
    providing the same {"global", "local"} dict observation space that the
    HDORL/DORL feature extractors expect.
    """

    def __init__(self, env):
        super().__init__(env)

        grid_w = env.unwrapped.width
        grid_h = env.unwrapped.height
        view_size = env.unwrapped.agent_view_size  # typically 7

        self.observation_space = spaces.Dict({
            "global": spaces.Box(
                0.0, 1.0,
                (NUM_ONE_HOT_CHANNELS, grid_w, grid_h),
                dtype=np.float32,
            ),
            "local": spaces.Box(
                0.0, 1.0,
                (NUM_ONE_HOT_CHANNELS, view_size, view_size),
                dtype=np.float32,
            ),
        })

    def observation(self, obs):
        # Local: agent-centric partial observation from MiniGrid
        local_img = obs["image"]  # (view_size, view_size, 3)

        # Global: full grid (grid.encode() excludes agent — add manually)
        full_grid = self.unwrapped.grid.encode()  # (width, height, 3)
        agent_pos = self.unwrapped.agent_pos
        full_grid[agent_pos[0]][agent_pos[1]] = np.array([
            OBJECT_IDX_AGENT,
            COLOR_IDX_RED,
            0,  # state=0 (direction is implicit in ego-centric local obs)
        ])

        return {
            "global": one_hot_encode(full_grid),
            "local": one_hot_encode(local_img),
        }

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        # Add success indicator for SB3 logging (goal reached = terminated with positive reward)
        info['is_success'] = terminated and reward > 0
        return self.observation(obs), reward, terminated, truncated, info


def make_minigrid_dual_obs_env(env_id, reward_type="sparse"):
    """Factory: create MiniGrid env with dual observations and reward shaping.

    Args:
        env_id: MiniGrid environment ID
            (e.g., "MiniGrid-DoorKey-16x16-v0")
        reward_type: "dense", "periodic", or "sparse"
            - "dense": DenseRewardWrapper (step bonus + collision penalty)
            - "periodic": PeriodicRewardWrapper (key pickup milestone)
            - "sparse": no wrapper (default MiniGrid terminal reward)

    Returns:
        Wrapped MiniGrid env with Dict obs space {"global", "local"}
    """
    import minigrid  # noqa: F401 — registers MiniGrid envs with Gymnasium

    env = gym.make(env_id)

    # Apply reward shaping wrapper (before observation wrapper)
    if reward_type == "dense":
        from hdorl.envs.reward_wrappers import DenseRewardWrapper
        env = DenseRewardWrapper(env)
    elif reward_type == "periodic":
        from hdorl.envs.reward_wrappers import PeriodicRewardWrapper
        env = PeriodicRewardWrapper(env)

    # Apply dual observation wrapper
    env = MiniGridDualObsWrapper(env)

    return env


__all__ = ["MiniGridDualObsWrapper", "make_minigrid_dual_obs_env", "one_hot_encode"]
