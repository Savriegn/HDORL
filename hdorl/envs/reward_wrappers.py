"""
Reward Shaping Wrappers for MiniGrid Phase 2

Transforms MiniGrid's default sparse terminal reward into dense or periodic
reward signals, matching the reward-density spectrum from Phase 1 (GVGAI):

| Phase 1 (GVGAI) | Reward Type | Phase 2 (MiniGrid) | Wrapper            |
|------------------|------------|--------------------|--------------------|
| Aliens           | Dense      | Dynamic-Obstacles  | DenseRewardWrapper |
| Zelda            | Periodic   | DoorKey            | PeriodicRewardWrapper |
| Sokoban          | Sparse     | MultiRoom          | (none)             |

MiniGrid default reward: 1 - 0.9 * (step_count / max_steps), terminal only.
"""

import gymnasium as gym


class DenseRewardWrapper(gym.Wrapper):
    """Add per-step reward signal for dense feedback.

    Designed for Dynamic-Obstacles to mirror Aliens' dense reward structure:
    - Non-terminal steps: +0.01 (survival bonus)
    - Goal reached: original positive reward (unchanged)
    - Obstacle collision (terminated, reward=0): -1.0
    - Timeout (truncated): 0

    The agent receives a reward signal every step, making learning signal
    dense rather than sparse.
    """

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        info["base_reward"] = reward

        if not terminated and not truncated:
            # Surviving step — small positive signal
            reward = 0.01
        elif terminated and reward <= 0:
            # Obstacle collision — negative penalty
            reward = -1.0
        # else: goal reached (reward > 0) — keep original MiniGrid reward

        return obs, reward, terminated, truncated, info


class PeriodicRewardWrapper(gym.Wrapper):
    """Add milestone rewards for key pickup and door opening.

    Designed for DoorKey to mirror Zelda's periodic reward structure
    and DORL's WaterPuzzle milestone rewards (key +5, door +10):
    - Key pickup: +0.5 (first time only)
    - Door opening: +0.5 (first time only)
    - Goal reached: original terminal reward (unchanged)

    This creates periodic reward bursts at meaningful milestones,
    similar to Zelda's +1 key / +2 enemy / +1 goal pattern.
    """

    def __init__(self, env):
        super().__init__(env)
        self._has_key = False
        self._door_opened = False

    def reset(self, **kwargs):
        self._has_key = False
        self._door_opened = False
        return self.env.reset(**kwargs)

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        info["base_reward"] = reward

        # Detect first key pickup
        if not self._has_key:
            carrying = self.unwrapped.carrying
            if carrying is not None and carrying.type == "key":
                self._has_key = True
                reward += 0.5

        # Detect first door opening
        if not self._door_opened:
            grid = self.unwrapped.grid
            for obj in grid.grid:
                if obj is not None and obj.type == "door" and obj.is_open:
                    self._door_opened = True
                    reward += 0.5
                    break

        return obs, reward, terminated, truncated, info


__all__ = ["DenseRewardWrapper", "PeriodicRewardWrapper"]
