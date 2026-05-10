"""
HDORL Feature Extractor

Hierarchical Dual-Observation feature extractor for Stable-Baselines3.
Implements the Manager-Worker architecture where:
- Manager: Processes global observation → outputs subgoal
- Worker: Processes local observation + subgoal → features for policy

Reference: Extends DORL (Hu et al., 2023) with hierarchical processing.
"""

import torch
import torch.nn as nn
from gymnasium import spaces
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor
from typing import Dict


class HDORLExtractor(BaseFeaturesExtractor):
    """
    Hierarchical Dual-Observation Feature Extractor.
    
    Architecture (using DORL-consistent CNN structures):
        Global Obs → Manager CNN [32,k=4,s=3] → [64,k=3,s=2] → AdaptivePool → FC(256) → Subgoal (64-dim)
                                                                                             ↓
        Local Obs  → Worker CNN [32,k=3,s=1] → Flatten → FC(256) ─────────────────────[concat]
                                                                                             ↓
                                                                                     FC(320→64) → Features
    
    Note: Uses AdaptiveAvgPool2d to handle variable-sized global observations
    following DORL (Hu et al., 2023) where global size = (2h-10) × (2w-10).
    
    Args:
        observation_space: Dict space with 'global' and 'local' keys
        subgoal_dim: Dimension of Manager's subgoal output (default: 64)
        features_dim: Final output dimension (default: 64, matching DORL)
        adaptive_pool_size: Spatial size after adaptive pooling (default: 7)
    """
    
    def __init__(
        self, 
        observation_space: spaces.Dict,
        subgoal_dim: int = 64,
        features_dim: int = 64,  # Match DORL output dim
        adaptive_pool_size: int = 7,
    ):
        super().__init__(observation_space, features_dim=features_dim)
        
        self.subgoal_dim = subgoal_dim
        
        # Extract observation shapes
        # Expected format: (C, H, W) for images
        global_shape = observation_space["global"].shape
        local_shape = observation_space["local"].shape
        
        # ============== MANAGER NETWORK ==============
        # Processes global observation → subgoal
        # Uses DORL Conv-G architecture: [32,k=4,s=3] → [64,k=3,s=2]
        self.manager_cnn = nn.Sequential(
            nn.Conv2d(global_shape[0], 32, kernel_size=4, stride=3),  # DORL: k=4, s=3
            nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=3, stride=2),  # DORL: k=3, s=2
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((adaptive_pool_size, adaptive_pool_size)),  # Handle variable input
            nn.Flatten(),
        )
        
        # Fixed flattened size after adaptive pooling
        manager_flat_size = 64 * adaptive_pool_size * adaptive_pool_size
        
        self.manager_fc = nn.Sequential(
            nn.Linear(manager_flat_size, 256),
            nn.ReLU(),
            nn.Linear(256, subgoal_dim),  # Output: subgoal vector
        )
        
        # ============== WORKER NETWORK ==============
        # Uses DORL Conv-L architecture: single layer [32,k=3,s=1]
        self.worker_cnn = nn.Sequential(
            nn.Conv2d(local_shape[0], 32, kernel_size=3, stride=1),  # DORL: single layer
            nn.ReLU(),
            nn.Flatten(),
        )
        
        # Calculate flattened size after CNN (local is fixed size 50×50)
        with torch.no_grad():
            sample = torch.zeros(1, *local_shape)
            worker_flat_size = self.worker_cnn(sample).shape[1]
        
        # Worker FC: local features → 256-dim (matching DORL branch)
        self.worker_fc = nn.Sequential(
            nn.Linear(worker_flat_size, 256),
            nn.ReLU(),
        )
        
        # Combined FC: local_features(256) + subgoal(64) → 64
        # Mirrors DORL's "512 × 64" but with 320 input (hierarchical difference)
        # SB3's action_net handles 64 → #actions (linear, no activation).
        self.combined_fc = nn.Sequential(
            nn.Linear(256 + subgoal_dim, features_dim),  # 320 → 64
            nn.ReLU(),
        )
        
        # Store encoding info for proper normalization
        # RGB: 3 channels, uint8 [0-255] -> normalize
        # Tile-vector: 16 channels, float32 [0-1] -> already normalized
        self._is_tile_vector = global_shape[0] == 16
        
        # Store sizes for debugging
        self._manager_flat_size = manager_flat_size
        self._worker_flat_size = worker_flat_size
        self._adaptive_pool_size = adaptive_pool_size
    
    def forward(self, observations: Dict[str, torch.Tensor]) -> torch.Tensor:
        """
        Forward pass through HDORL architecture.
        
        Args:
            observations: Dict with 'global' and 'local' tensors
            
        Returns:
            features: Tensor of shape (batch, features_dim)
        """
        global_obs = observations["global"].float()
        local_obs = observations["local"].float()
        
        # Normalize RGB observations from [0, 255] to [0, 1]
        # Tile-vector observations are already in [0, 1]
        if not self._is_tile_vector:
            global_obs = global_obs / 255.0
            local_obs = local_obs / 255.0
        
        # Manager: global → subgoal
        manager_conv = self.manager_cnn(global_obs)
        subgoal = self.manager_fc(manager_conv)
        
        # Worker: local → features
        worker_conv = self.worker_cnn(local_obs)
        worker_features = self.worker_fc(worker_conv)
        
        # CONCATENATION: combine worker features with subgoal
        combined = torch.cat([worker_features, subgoal], dim=-1)
        
        # Final features for policy/value heads
        return self.combined_fc(combined)
    
    def get_subgoal(self, observations: Dict[str, torch.Tensor]) -> torch.Tensor:
        """
        Extract just the subgoal (for visualization/analysis).
        
        Args:
            observations: Dict with 'global' tensor
            
        Returns:
            subgoal: Tensor of shape (batch, subgoal_dim)
        """
        global_obs = observations["global"].float()
        if not self._is_tile_vector:
            global_obs = global_obs / 255.0
        manager_conv = self.manager_cnn(global_obs)
        return self.manager_fc(manager_conv)


class DORLExtractor(BaseFeaturesExtractor):
    """
    DORL Baseline Feature Extractor (Hu et al., 2023).
    
    Simultaneous processing: Global and Local are processed in parallel
    then concatenated (no hierarchy).
    
    Architecture (matching paper exactly):
        Global Obs → Conv-G [32,k=4,s=3] → [64,k=3,s=2] → AdaptivePool → Flatten → FC(256) ─┐
                                                                                             ├→ Concat(512) → FC(64)
        Local Obs  → Conv-L [32,k=3,s=1] → Flatten → FC(256) ────────────────────────────────┘
    
    Note: Uses AdaptiveAvgPool2d to handle variable-sized global observations
    following DORL where global size = (2h-10) × (2w-10).
    
    This is the baseline that HDORL aims to improve upon.
    """
    
    def __init__(
        self,
        observation_space: spaces.Dict,
        features_dim: int = 64,  # DORL outputs 64-dim features before action head
        adaptive_pool_size: int = 7,
    ):
        super().__init__(observation_space, features_dim=features_dim)
        
        global_shape = observation_space["global"].shape
        local_shape = observation_space["local"].shape
        
        # Global CNN-G (2 conv layers, DORL paper: [32,k=4,s=3] → [64,k=3,s=2])
        self.global_cnn = nn.Sequential(
            nn.Conv2d(global_shape[0], 32, kernel_size=4, stride=3),  # DORL: k=4, s=3
            nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=3, stride=2),  # DORL: k=3, s=2
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((adaptive_pool_size, adaptive_pool_size)),  # Handle variable input
            nn.Flatten(),
        )
        
        # Local CNN-L (1 conv layer only! DORL paper: [32,k=3,s=1])
        self.local_cnn = nn.Sequential(
            nn.Conv2d(local_shape[0], 32, kernel_size=3, stride=1),  # DORL: single layer, k=3, s=1
            nn.ReLU(),
            nn.Flatten(),
        )
        
        # Fixed flattened size for global (after adaptive pooling)
        global_flat = 64 * adaptive_pool_size * adaptive_pool_size
        
        # Calculate flattened size for local (fixed 50×50 input, single conv layer)
        with torch.no_grad():
            local_flat = self.local_cnn(torch.zeros(1, *local_shape)).shape[1]
        
        # Per-branch FC layers (DORL: each branch → FC(256))
        self.global_fc = nn.Sequential(
            nn.Linear(global_flat, 256),
            nn.ReLU(),
        )
        self.local_fc = nn.Sequential(
            nn.Linear(local_flat, 256),
            nn.ReLU(),
        )
        
        # Combined FC (DORL paper: "512 × 64 → 64 × #actions")
        # The extractor handles 512 → 64 (with ReLU).
        # SB3's action_net handles 64 → #actions (linear, no activation).
        self.fc = nn.Sequential(
            nn.Linear(256 + 256, features_dim),  # 512 → 64
            nn.ReLU(),
        )
        
        self._adaptive_pool_size = adaptive_pool_size
        
        # Store encoding info for proper normalization
        # RGB: 3 channels, uint8 [0-255] -> normalize
        # Tile-vector: 16 channels, float32 [0-1] -> already normalized
        self._is_tile_vector = global_shape[0] == 16
    
    def forward(self, observations: Dict[str, torch.Tensor]) -> torch.Tensor:
        """
        Forward pass - SIMULTANEOUS processing (no hierarchy).
        """
        global_obs = observations["global"].float()
        local_obs = observations["local"].float()
        
        # Normalize RGB observations from [0, 255] to [0, 1]
        # Tile-vector observations are already in [0, 1]
        if not self._is_tile_vector:
            global_obs = global_obs / 255.0
            local_obs = local_obs / 255.0
        
        # Process both observations through CNNs
        global_conv = self.global_cnn(global_obs)
        local_conv = self.local_cnn(local_obs)
        
        # Per-branch FC layers
        global_features = self.global_fc(global_conv)
        local_features = self.local_fc(local_conv)
        
        # Concatenate and process together (no hierarchy!)
        combined = torch.cat([global_features, local_features], dim=-1)
        
        return self.fc(combined)


# For easy import
__all__ = ["HDORLExtractor", "DORLExtractor"]
