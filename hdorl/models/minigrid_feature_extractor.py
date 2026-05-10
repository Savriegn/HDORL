"""
MiniGrid Feature Extractors for HDORL/DORL (Phase 2)

Adapted from Phase 1 (GVGAI) extractors for MiniGrid's smaller grid observations.

Key differences from Phase 1:
- Smaller kernels (k=3 vs k=4) — MiniGrid grids are 6-25 cells vs GVGAI's ~190px
- Padding=1 on global CNN to preserve spatial info in small grids
- 20-channel one-hot input (vs 16-channel tile-vector)
- AdaptiveAvgPool2d(4) instead of (7) — proportionate for smaller inputs

Architecture preserves the same structural relationship as Phase 1:
- HDORL: Manager→Subgoal(64)→Worker (hierarchical communication)
- DORL: Global∥Local→Concat (parallel baseline, no hierarchy)

Parameter fairness: HDORL ≈ DORL (+0.8% parameters, same as Phase 1's +0.4%).
"""

import torch
import torch.nn as nn
from gymnasium import spaces
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor
from typing import Dict


class MiniGridHDORLExtractor(BaseFeaturesExtractor):
    """
    Hierarchical Dual-Observation Feature Extractor for MiniGrid.

    Architecture:
        Global → Manager CNN [32,k=3,p=1] → [64,k=3,p=1] → AdaptivePool(4) → FC(256) → Subgoal(64)
                                                                                             ↓
        Local  → Worker CNN [32,k=3] → Flatten → FC(256) ─────────────────────────[concat]
                                                                                             ↓
                                                                                     FC(320→64) → Features

    The Manager processes the global grid to produce a 64-dim subgoal that
    conditions the Worker's processing of local observations. This is the
    hierarchical communication mechanism under investigation.

    Args:
        observation_space: Dict space with 'global' and 'local' keys
        subgoal_dim: Manager's subgoal output dimension (default: 64)
        features_dim: Final output dimension (default: 64, matching Phase 1)
        adaptive_pool_size: Spatial size after adaptive pooling (default: 4)
    """

    def __init__(
        self,
        observation_space: spaces.Dict,
        subgoal_dim: int = 64,
        features_dim: int = 64,
        adaptive_pool_size: int = 4,
        fc_hidden_dim: int = 0,
    ):
        super().__init__(observation_space, features_dim=features_dim)

        self.subgoal_dim = subgoal_dim

        global_shape = observation_space["global"].shape  # (20, W, H)
        local_shape = observation_space["local"].shape    # (20, 7, 7)

        # ============== MANAGER NETWORK ==============
        # Global observation → subgoal vector
        # padding=1 preserves spatial dimensions for small grids (6×6 min)
        self.manager_cnn = nn.Sequential(
            nn.Conv2d(global_shape[0], 32, kernel_size=3, stride=1, padding=1),
            nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=3, stride=1, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((adaptive_pool_size, adaptive_pool_size)),
            nn.Flatten(),
        )

        manager_flat_size = 64 * adaptive_pool_size * adaptive_pool_size  # 1024

        self.manager_fc = nn.Sequential(
            nn.Linear(manager_flat_size, 256),
            nn.ReLU(),
            nn.Linear(256, subgoal_dim),  # → 64-dim subgoal
        )

        # ============== WORKER NETWORK ==============
        # Local observation → features (conditioned by subgoal)
        self.worker_cnn = nn.Sequential(
            nn.Conv2d(local_shape[0], 32, kernel_size=3, stride=1),  # 7×7 → 5×5
            nn.ReLU(),
            nn.Flatten(),
        )

        # Compute flattened size dynamically (handles any view_size)
        with torch.no_grad():
            sample = torch.zeros(1, *local_shape)
            worker_flat_size = self.worker_cnn(sample).shape[1]

        self.worker_fc = nn.Sequential(
            nn.Linear(worker_flat_size, 256),
            nn.ReLU(),
        )

        # ============== COMBINATION ==============
        # worker_features(256) + subgoal(64) → features(64)
        combined_input_dim = 256 + subgoal_dim  # 320
        if fc_hidden_dim > 0:
            self.combined_fc = nn.Sequential(
                nn.Linear(combined_input_dim, fc_hidden_dim),
                nn.ReLU(),
                nn.Linear(fc_hidden_dim, features_dim),
                nn.ReLU(),
            )
        else:
            self.combined_fc = nn.Sequential(
                nn.Linear(combined_input_dim, features_dim),  # 320 → 64
                nn.ReLU(),
            )

    def forward(self, observations: Dict[str, torch.Tensor]) -> torch.Tensor:
        global_obs = observations["global"].float()
        local_obs = observations["local"].float()

        # Manager: global → subgoal
        manager_conv = self.manager_cnn(global_obs)
        subgoal = self.manager_fc(manager_conv)

        # Worker: local → features
        worker_conv = self.worker_cnn(local_obs)
        worker_features = self.worker_fc(worker_conv)

        # Concatenation: worker features + subgoal → output
        combined = torch.cat([worker_features, subgoal], dim=-1)
        return self.combined_fc(combined)

    def get_subgoal(self, observations: Dict[str, torch.Tensor]) -> torch.Tensor:
        """Extract subgoal vector for visualization/analysis (Phase 2c)."""
        global_obs = observations["global"].float()
        manager_conv = self.manager_cnn(global_obs)
        return self.manager_fc(manager_conv)


class MiniGridDORLExtractor(BaseFeaturesExtractor):
    """
    DORL Baseline Feature Extractor for MiniGrid.

    Architecture:
        Global → CNN [32,k=3,p=1] → [64,k=3,p=1] → AdaptivePool(4) → FC(256) ─┐
                                                                                  ├→ Concat(512) → FC(64)
        Local  → CNN [32,k=3] → Flatten → FC(256) ───────────────────────────────┘

    Parallel processing (no hierarchy): global and local branches produce
    256-dim features each, concatenated then projected to 64 dimensions.
    This is the baseline that HDORL aims to improve upon.
    """

    def __init__(
        self,
        observation_space: spaces.Dict,
        features_dim: int = 64,
        adaptive_pool_size: int = 4,
        fc_hidden_dim: int = 0,
    ):
        super().__init__(observation_space, features_dim=features_dim)

        global_shape = observation_space["global"].shape
        local_shape = observation_space["local"].shape

        # Global CNN (same architecture as HDORL Manager, minus subgoal projection)
        self.global_cnn = nn.Sequential(
            nn.Conv2d(global_shape[0], 32, kernel_size=3, stride=1, padding=1),
            nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=3, stride=1, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((adaptive_pool_size, adaptive_pool_size)),
            nn.Flatten(),
        )

        global_flat_size = 64 * adaptive_pool_size * adaptive_pool_size

        self.global_fc = nn.Sequential(
            nn.Linear(global_flat_size, 256),
            nn.ReLU(),
        )

        # Local CNN (same as HDORL Worker)
        self.local_cnn = nn.Sequential(
            nn.Conv2d(local_shape[0], 32, kernel_size=3, stride=1),
            nn.ReLU(),
            nn.Flatten(),
        )

        with torch.no_grad():
            sample = torch.zeros(1, *local_shape)
            local_flat_size = self.local_cnn(sample).shape[1]

        self.local_fc = nn.Sequential(
            nn.Linear(local_flat_size, 256),
            nn.ReLU(),
        )

        # Combined: global(256) + local(256) → 64
        if fc_hidden_dim > 0:
            self.combined_fc = nn.Sequential(
                nn.Linear(512, fc_hidden_dim),
                nn.ReLU(),
                nn.Linear(fc_hidden_dim, features_dim),
                nn.ReLU(),
            )
        else:
            self.combined_fc = nn.Sequential(
                nn.Linear(512, features_dim),
                nn.ReLU(),
            )

    def forward(self, observations: Dict[str, torch.Tensor]) -> torch.Tensor:
        global_obs = observations["global"].float()
        local_obs = observations["local"].float()

        # Global branch
        global_conv = self.global_cnn(global_obs)
        global_features = self.global_fc(global_conv)

        # Local branch
        local_conv = self.local_cnn(local_obs)
        local_features = self.local_fc(local_conv)

        # Parallel concatenation → output
        combined = torch.cat([global_features, local_features], dim=-1)
        return self.combined_fc(combined)


__all__ = ["MiniGridHDORLExtractor", "MiniGridDORLExtractor"]
