"""
Dual Observation Wrapper for GVGAI

Extracts global and local observations from GVGAI games,
following the methodology from DORL (Hu et al., 2023).

Global: Full game map (avatar-centered)
Local: 5x5 tile window around avatar

Supports two encoding modes:
- RGB: Raw pixel values (3 channels)
- Tile-vector: One-hot tile classification (max 16 classes, per DORL paper)
"""

import warnings

import numpy as np
import gymnasium as gym
from gymnasium import spaces
from typing import Tuple, Dict, Any, Optional, List
from PIL import Image


class TileVectorEncoder:
    """
    Tile-vector encoder following DORL (Hu et al., 2023) specification.
    
    Converts RGB tiles to one-hot vectors by:
    1. Building a tile dictionary from observed tiles
    2. For each tile: sample pixels → compute reference vector
    3. Match to closest dictionary entry (Manhattan distance)
    4. Output one-hot encoding (max 16 tile types)
    
    Reference vector computation (per DORL paper):
    - Sample 5 pixels from row 4 (indices 0,2,4,6,8 with stride 2)
    - Sample 5 pixels from column 5 (indices 0,2,4,6,8 with stride 2)  
    - For each pixel: average RGB channels → single grayscale value
    - Result: 10-element reference vector
    """
    
    def __init__(self, tile_size: int = 10, max_tile_types: int = 16):
        self.tile_size = tile_size
        self.max_tile_types = max_tile_types
        self.tile_dictionary: Dict[int, np.ndarray] = {}  # tile_id → reference_vector
        self._next_tile_id = 0
        self._match_threshold = 30.0  # Manhattan distance threshold for new tile
    
    def compute_reference_vector(self, tile: np.ndarray) -> np.ndarray:
        """
        Compute 10-element reference vector from a tile.
        
        Following DORL paper:
        - Sample 5 pixels from row 4 (stride=2): cols 0,2,4,6,8
        - Sample 5 pixels from column 5 (stride=2): rows 0,2,4,6,8
        - Average RGB for each pixel
        
        Args:
            tile: RGB tile of shape (tile_size, tile_size, 3)
            
        Returns:
            10-element reference vector
        """
        assert tile.shape == (self.tile_size, self.tile_size, 3), \
            f"Expected tile shape ({self.tile_size}, {self.tile_size}, 3), got {tile.shape}"
        
        # Sample from row 4 (5 pixels at stride 2)
        row_samples = tile[4, 0:10:2, :]  # indices 0,2,4,6,8 → shape (5, 3)
        
        # Sample from column 5 (5 pixels at stride 2)
        col_samples = tile[0:10:2, 5, :]  # indices 0,2,4,6,8 → shape (5, 3)
        
        # Average RGB channels for each sample
        row_avg = np.mean(row_samples.astype(np.float32), axis=1)  # (5,)
        col_avg = np.mean(col_samples.astype(np.float32), axis=1)  # (5,)
        
        # Concatenate to form 10-element reference vector
        return np.concatenate([row_avg, col_avg])
    
    def match_tile(self, tile: np.ndarray) -> int:
        """
        Match a tile to the dictionary, adding new entry if needed.
        
        Args:
            tile: RGB tile of shape (tile_size, tile_size, 3)
            
        Returns:
            Tile ID (0 to max_tile_types-1)
        """
        ref_vec = self.compute_reference_vector(tile)
        
        # Find closest match in dictionary
        best_match_id = None
        best_distance = float('inf')
        
        for tile_id, dict_vec in self.tile_dictionary.items():
            distance = np.sum(np.abs(ref_vec - dict_vec))  # Manhattan distance
            if distance < best_distance:
                best_distance = distance
                best_match_id = tile_id
        
        # If close enough match found, use it
        if best_match_id is not None and best_distance < self._match_threshold:
            return best_match_id
        
        # Otherwise, add new tile type (if space available)
        if self._next_tile_id < self.max_tile_types:
            new_id = self._next_tile_id
            self.tile_dictionary[new_id] = ref_vec
            self._next_tile_id += 1
            return new_id
        else:
            # Dictionary full - return closest match
            return best_match_id if best_match_id is not None else 0
    
    def encode_observation(self, obs: np.ndarray) -> np.ndarray:
        """
        Encode an RGB observation to tile-vector format.
        
        Args:
            obs: RGB observation of shape (H, W, 3)
            
        Returns:
            One-hot encoded tiles of shape (max_tile_types, H//tile_size, W//tile_size)
        """
        h, w = obs.shape[:2]
        tiles_h = h // self.tile_size
        tiles_w = w // self.tile_size
        
        # Initialize output (one-hot format: channels first)
        encoded = np.zeros((self.max_tile_types, tiles_h, tiles_w), dtype=np.float32)
        
        for ty in range(tiles_h):
            for tx in range(tiles_w):
                # Extract tile
                y_start = ty * self.tile_size
                x_start = tx * self.tile_size
                tile = obs[y_start:y_start+self.tile_size, 
                          x_start:x_start+self.tile_size]
                
                # Handle edge tiles that might be smaller
                if tile.shape[0] < self.tile_size or tile.shape[1] < self.tile_size:
                    # Pad with zeros
                    padded = np.zeros((self.tile_size, self.tile_size, 3), dtype=obs.dtype)
                    padded[:tile.shape[0], :tile.shape[1]] = tile
                    tile = padded
                
                # Match and encode
                tile_id = self.match_tile(tile)
                encoded[tile_id, ty, tx] = 1.0
        
        return encoded
    
    def reset(self):
        """Reset the encoder (clear dictionary for new game/level)."""
        self.tile_dictionary.clear()
        self._next_tile_id = 0


class DualObservationWrapper(gym.Wrapper):
    """
    Wraps a GVGAI environment to provide dual observations.
    
    Following DORL (Hu et al., 2023) specification:
    - Global: Avatar-centered view of size (2h - tile_size) × (2w - tile_size)
              where h, w are original screen dimensions. The entire game screen
              is always visible regardless of avatar position.
    - Local: 5×5 tile window around avatar (50×50 pixels)
    
    Observation format (depends on encoding mode):
        RGB mode:
            {
                "global": np.array of shape (3, H_g, W_g)
                "local": np.array of shape (3, 50, 50)
            }
        Tile-vector mode (DORL paper):
            {
                "global": np.array of shape (16, H_g//10, W_g//10) - one-hot tiles
                "local": np.array of shape (16, 5, 5) - one-hot tiles
            }
    
    Args:
        env: GVGAI gym environment
        local_size: Size of local window in tiles (default: 5 = 5x5)
        tile_size: Pixels per tile for encoding (default: 10)
        encoding: Observation encoding mode - "rgb" or "tile_vector" (default: "tile_vector")
        
    Reference: Hu et al. (2023) "RL with Dual-Observation for GVGAI"
    """
    
    def __init__(
        self,
        env: gym.Env,
        local_size: int = 5,
        tile_size: int = 10,
        encoding: str = "tile_vector",  # "rgb" or "tile_vector"
    ):
        super().__init__(env)
        
        self.local_size = local_size
        self.tile_size = tile_size
        self.half_local = local_size // 2
        self.encoding = encoding
        
        # Initialize tile encoder if using tile-vector mode
        self._tile_encoder = None
        if encoding == "tile_vector":
            self._tile_encoder = TileVectorEncoder(tile_size=tile_size, max_tile_types=16)
        
        # Cache for avatar position (will be updated from info dict)
        self._avatar_pos = None
        self._last_info = {}
        self._last_raw_obs = None  # For render() support
        
        # IMPORTANT: For GVGAI, observation_space isn't accurate until reset().
        # Do an initial reset to get actual screen dimensions.
        initial_obs, initial_info = env.reset()
        self._last_info = initial_info
        self._initial_obs = initial_obs  # Cache for first reset() call
        self._needs_initial_obs = True
        
        # Get actual screen dimensions from the observation
        if initial_obs.ndim == 3:
            self._screen_height = initial_obs.shape[0]
            self._screen_width = initial_obs.shape[1]
        else:
            self._screen_height = initial_obs.shape[0]
            self._screen_width = initial_obs.shape[1]
        
        # DORL spec: global_size = (2h - tile_size) × (2w - tile_size)
        self._global_height = 2 * self._screen_height - tile_size
        self._global_width = 2 * self._screen_width - tile_size
        
        # Local observation size (in pixels) - fixed at 50×50 per DORL
        local_pixels = local_size * tile_size  # 5 * 10 = 50
        
        # Set observation space based on encoding mode
        if encoding == "tile_vector":
            # Tile-vector: one-hot encoding with 16 channels
            n_channels = 16
            global_tiles_h = self._global_height // tile_size
            global_tiles_w = self._global_width // tile_size
            
            self.observation_space = spaces.Dict({
                "global": spaces.Box(
                    low=0, high=1,
                    shape=(n_channels, global_tiles_h, global_tiles_w),
                    dtype=np.float32
                ),
                "local": spaces.Box(
                    low=0, high=1,
                    shape=(n_channels, local_size, local_size),  # 5×5 tiles
                    dtype=np.float32
                ),
            })
        else:
            # RGB: 3 channels, pixel resolution
            n_channels = 3
            self.observation_space = spaces.Dict({
                "global": spaces.Box(
                    low=0, high=255,
                    shape=(n_channels, self._global_height, self._global_width),
                    dtype=np.uint8
                ),
                "local": spaces.Box(
                    low=0, high=255,
                    shape=(n_channels, local_pixels, local_pixels),
                    dtype=np.uint8
                ),
            })
    
    def reset(
        self, 
        seed: Optional[int] = None, 
        options: Optional[Dict] = None
    ) -> Tuple[Dict[str, np.ndarray], Dict]:
        """Reset environment and return dual observations."""
        # On first reset after __init__, use cached observation
        if self._needs_initial_obs:
            self._needs_initial_obs = False
            obs = self._initial_obs
            info = self._last_info
            self._initial_obs = None  # Free memory
        else:
            obs, info = self.env.reset(seed=seed, options=options)
            self._last_info = info
        
        self._last_raw_obs = obs.copy()  # Cache for render()
        dual_obs = self._get_dual_obs(obs)
        # Add avatar position to info for debugging/analysis
        info['avatar_pos'] = self._avatar_pos
        info['global_obs_shape'] = (self._global_height, self._global_width)
        return dual_obs, info
    
    def step(
        self, 
        action: int
    ) -> Tuple[Dict[str, np.ndarray], float, bool, bool, Dict]:
        """Take action and return dual observations."""
        obs, reward, terminated, truncated, info = self.env.step(action)
        self._last_info = info
        self._last_raw_obs = obs.copy()  # Cache for render()
        dual_obs = self._get_dual_obs(obs)
        # Add avatar position to info for debugging/analysis
        info['avatar_pos'] = self._avatar_pos
        return dual_obs, reward, terminated, truncated, info
    
    def render(self):
        """Return the last raw observation as an RGB frame for visualization."""
        return self._last_raw_obs
    
    def _get_dual_obs(self, obs: np.ndarray) -> Dict[str, np.ndarray]:
        """
        Extract global and local observations from raw observation.
        
        Args:
            obs: Raw observation from GVGAI (H, W, C)
            
        Returns:
            Dict with 'global' and 'local' observations
            - RGB mode: (C, H, W) format with uint8 values
            - Tile-vector mode: (16, H_tiles, W_tiles) format with float32 one-hot
        """
        # Find avatar position (implementation depends on GVGAI version)
        avatar_pos = self._find_avatar(obs)
        
        # Extract RGB observations first (always needed for tile extraction)
        global_rgb = self._extract_global_rgb(obs)
        local_rgb = self._extract_local_rgb(obs, avatar_pos)
        
        if self.encoding == "tile_vector":
            # Convert RGB to tile-vector one-hot encoding
            # Global: transpose from (C,H,W) to (H,W,C) for encoding
            global_hwc = np.transpose(global_rgb, (1, 2, 0))
            global_encoded = self._tile_encoder.encode_observation(global_hwc)
            
            # Local: transpose from (C,H,W) to (H,W,C) for encoding
            local_hwc = np.transpose(local_rgb, (1, 2, 0))
            local_encoded = self._tile_encoder.encode_observation(local_hwc)
            
            return {
                "global": global_encoded,
                "local": local_encoded,
            }
        else:
            # RGB mode - return as-is
            return {
                "global": global_rgb,
                "local": local_rgb,
            }
    
    def _find_avatar(self, obs: np.ndarray) -> Tuple[int, int]:
        """
        Find avatar position in the observation.
        
        Uses multiple detection methods in order of reliability:
        1. GVGAI state API (most reliable if available)
        2. SimpleGridEnv agent_pos (for placeholder env)
        3. Color-based detection (finds distinct sprite)
        4. Screen center (last resort with warning)
        
        Args:
            obs: Raw observation (H, W, C)
            
        Returns:
            (row, col) position of avatar center in pixels
        """
        # Method 1: GVGAI state API (via info dict from GVGAIGymnasiumWrapper)
        avatar_pos = self._last_info.get('avatar_pixel_pos')
        if avatar_pos is not None:
            # GVGAI returns (x, y) in pixels, we need (row, col) = (y, x)
            x, y = avatar_pos
            self._avatar_pos = (int(y), int(x))
            return self._avatar_pos
        
        # Method 2: SimpleGridEnv agent_pos (for placeholder env)
        agent_pos = self._last_info.get('agent_pos')
        if agent_pos is not None:
            # SimpleGridEnv uses 10px tiles, agent_pos is [row, col]
            row, col = agent_pos
            pixel_row = row * 10 + 5  # Center of tile
            pixel_col = col * 10 + 5
            self._avatar_pos = (pixel_row, pixel_col)
            return self._avatar_pos
        
        # Method 3: Color-based avatar detection
        detected_pos = self._detect_avatar_by_color(obs)
        if detected_pos is not None:
            self._avatar_pos = detected_pos
            return self._avatar_pos
        
        # Method 4: Final fallback - screen center (WARN!)
        warnings.warn(
            "Avatar position not found by any method! Using screen center. "
            "Local observations will NOT be avatar-centered.",
            RuntimeWarning
        )
        h, w = obs.shape[:2]
        self._avatar_pos = (h // 2, w // 2)
        return self._avatar_pos
    
    def _detect_avatar_by_color(self, obs: np.ndarray) -> Optional[Tuple[int, int]]:
        """
        Detect avatar position using color-based heuristics.
        
        GVGAI avatars are typically distinct colored sprites that stand out
        from the background. This method finds bright/saturated regions
        that are likely to be the player avatar.
        
        Args:
            obs: Raw observation (H, W, C) in RGB format
            
        Returns:
            (row, col) of detected avatar, or None if detection fails
        """
        if obs.ndim != 3 or obs.shape[2] < 3:
            return None
        
        h, w = obs.shape[:2]
        
        # Convert to float for calculations
        obs_float = obs.astype(np.float32)
        
        # Method A: Find bright green pixels (common avatar color in GVGAI)
        # Link in zelda, player in many games is green
        r, g, b = obs_float[:,:,0], obs_float[:,:,1], obs_float[:,:,2]
        
        # Green detection: high green, lower red and blue
        green_score = g - 0.5 * (r + b)
        green_mask = (green_score > 30) & (g > 100)
        
        if np.any(green_mask):
            # Find center of mass of green pixels
            rows, cols = np.where(green_mask)
            if len(rows) > 0:
                center_row = int(np.mean(rows))
                center_col = int(np.mean(cols))
                return (center_row, center_col)
        
        # Method B: Find brightest non-background region
        # Calculate brightness and saturation
        brightness = np.mean(obs_float, axis=2)
        
        # Find background color (mode of corner pixels)
        corners = [obs[0,0], obs[0,w-1], obs[h-1,0], obs[h-1,w-1]]
        bg_color = np.median(corners, axis=0)
        
        # Find pixels that differ significantly from background
        diff_from_bg = np.sqrt(np.sum((obs_float - bg_color) ** 2, axis=2))
        
        # Threshold: pixels that are different from background AND bright
        distinct_mask = (diff_from_bg > 50) & (brightness > 80)
        
        if np.any(distinct_mask):
            rows, cols = np.where(distinct_mask)
            if len(rows) > 5:  # Need at least a few pixels to be confident
                center_row = int(np.mean(rows))
                center_col = int(np.mean(cols))
                return (center_row, center_col)
        
        # Method C: Find the most colorful (saturated) region
        # Saturation = (max - min) / max
        max_channel = np.max(obs_float, axis=2)
        min_channel = np.min(obs_float, axis=2)
        saturation = np.where(max_channel > 0, 
                              (max_channel - min_channel) / (max_channel + 1e-6), 
                              0)
        
        # Find highly saturated pixels (colorful sprites)
        saturated_mask = (saturation > 0.3) & (max_channel > 50)
        
        if np.any(saturated_mask):
            rows, cols = np.where(saturated_mask)
            if len(rows) > 5:
                center_row = int(np.mean(rows))
                center_col = int(np.mean(cols))
                return (center_row, center_col)
        
        # No confident detection
        return None
    
    def _extract_global_rgb(self, obs: np.ndarray) -> np.ndarray:
        """
        Extract global RGB observation following DORL (Hu et al., 2023).
        
        Creates an avatar-centered view of size (2h - tile_size) × (2w - tile_size)
        where h, w are the original screen dimensions. The original game screen
        is embedded in this larger canvas such that the avatar is always at the
        center, ensuring the entire screen is always visible.
        
        Args:
            obs: Raw observation (H, W, C), where H = screen height, W = screen width
            
        Returns:
            Global observation in (C, H_g, W_g) format where:
            - H_g = 2*H - tile_size
            - W_g = 2*W - tile_size
            - Avatar is at center of the canvas
        """
        # Ensure we have (H, W, C) format
        if obs.ndim == 2:
            obs = np.stack([obs] * 3, axis=-1)
        
        h, w = obs.shape[:2]
        n_channels = obs.shape[2] if obs.ndim == 3 else 3
        
        # Keep only 3 channels (RGB)
        if n_channels == 4:
            obs = obs[:, :, :3]
            n_channels = 3
        
        # DORL global size: (2h - tile_size) × (2w - tile_size)
        global_h = 2 * h - self.tile_size
        global_w = 2 * w - self.tile_size
        
        # Create empty canvas (fill with black/background)
        global_obs = np.zeros((global_h, global_w, n_channels), dtype=np.uint8)
        
        # Get avatar position in screen coordinates
        avatar_row, avatar_col = self._avatar_pos if self._avatar_pos else (h // 2, w // 2)
        
        # Calculate where to place the screen on the canvas so avatar is centered
        # Canvas center is at (global_h // 2, global_w // 2)
        # Avatar should be at canvas center, so screen offset is:
        # screen_top_left_on_canvas = canvas_center - avatar_pos_in_screen
        canvas_center_row = global_h // 2
        canvas_center_col = global_w // 2
        
        screen_top = canvas_center_row - avatar_row
        screen_left = canvas_center_col - avatar_col
        
        # Place the screen on the canvas
        # Handle boundary clipping if screen extends outside canvas (shouldn't happen with proper sizing)
        src_top = max(0, -screen_top)
        src_left = max(0, -screen_left)
        dst_top = max(0, screen_top)
        dst_left = max(0, screen_left)
        
        copy_h = min(h - src_top, global_h - dst_top)
        copy_w = min(w - src_left, global_w - dst_left)
        
        if copy_h > 0 and copy_w > 0:
            global_obs[dst_top:dst_top+copy_h, dst_left:dst_left+copy_w] = \
                obs[src_top:src_top+copy_h, src_left:src_left+copy_w]
        
        # Convert to channel-first format for PyTorch (C, H, W)
        global_obs = np.transpose(global_obs, (2, 0, 1))
            
        return global_obs.astype(np.uint8)
    
    def _extract_local_rgb(
        self, 
        obs: np.ndarray, 
        avatar_pos: Tuple[int, int]
    ) -> np.ndarray:
        """
        Extract local RGB observation window around avatar.
        
        Args:
            obs: Raw observation (H, W, C)
            avatar_pos: (row, col) of avatar center
            
        Returns:
            Local observation in (C, H, W) format
        """
        # Handle grayscale observations
        if obs.ndim == 2:
            obs = np.stack([obs] * 3, axis=-1)
        
        h, w = obs.shape[:2]
        row, col = avatar_pos
        
        # Calculate local window bounds (in pixels)
        half_window = (self.local_size * self.tile_size) // 2
        
        top = max(0, row - half_window)
        bottom = min(h, row + half_window)
        left = max(0, col - half_window)
        right = min(w, col + half_window)
        
        # Extract window
        local = obs[top:bottom, left:right]
        
        # Ensure exact target size using PIL resize (handles edge cases)
        target_size = self.local_size * self.tile_size
        
        # Pad if avatar is near edge (crop is smaller than target)
        # Keep avatar centered by padding on the clipped side
        if local.shape[0] < target_size or local.shape[1] < target_size:
            padded = np.zeros((target_size, target_size, obs.shape[2]), dtype=obs.dtype)
            # Calculate which side was clipped and pad accordingly
            # This keeps the avatar at the center of the local view
            pad_top = half_window - (row - top)  # How much was clipped from top
            pad_left = half_window - (col - left)  # How much was clipped from left
            # Ensure non-negative (in case of rounding)
            pad_top = max(0, pad_top)
            pad_left = max(0, pad_left)
            padded[pad_top:pad_top+local.shape[0], 
                   pad_left:pad_left+local.shape[1]] = local
            local = padded
        
        # Resize to exact target size using PIL for consistent dimensions
        local_img = Image.fromarray(local.astype(np.uint8))
        local_img = local_img.resize((target_size, target_size), Image.Resampling.BILINEAR)
        local = np.array(local_img)
        
        # Convert to channel-first format
        if local.ndim == 3 and local.shape[-1] in [1, 3, 4]:
            local = np.transpose(local, (2, 0, 1))
            
        return local.astype(np.uint8)


def make_dual_obs_env(
    game: str,
    level: int = 0,
    train_levels: Optional[List[int]] = None,
    local_size: int = 5,
    version: str = "v0",
    encoding: str = "tile_vector",
    rng_seed: Optional[int] = None,
) -> DualObservationWrapper:
    """
    Factory function to create GVGAI environment with dual observations.
    
    Args:
        game: GVGAI game name (e.g., "aliens", "zelda") or None for placeholder env
        level: Level number for single-level mode (0-4, used if train_levels is None)
        train_levels: List of levels to randomly alternate per episode (e.g., [0, 1]).
                      When provided, overrides `level` and uses DORL multi-level protocol.
        local_size: Size of local window in tiles
        version: Gym version string
        encoding: Observation encoding - "rgb" or "tile_vector" (default: "tile_vector")
        rng_seed: Seed for level selection RNG (only used with train_levels)
        
    Returns:
        Wrapped environment with dual observations
        
    Example:
        # Single level (evaluation)
        env = make_dual_obs_env("aliens", level=0, encoding="tile_vector")
        
        # Multi-level training (DORL protocol)
        env = make_dual_obs_env("aliens", train_levels=[0, 1])
        
        obs, info = env.reset()
        # obs = {"global": ..., "local": ...}
    """
    # Explicitly use placeholder if game is None
    if game is None:
        print("Using placeholder SimpleGridEnv for testing")
        env = _create_placeholder_env()
        return DualObservationWrapper(env, local_size=local_size, encoding=encoding)
    
    try:
        if train_levels is not None and len(train_levels) > 1:
            # Multi-level mode: randomly alternate between levels each episode
            env = MultiLevelGVGAIWrapper(game, train_levels, rng_seed=rng_seed)
            print(f"Using GVGAI environment: {game} levels {train_levels} (random alternation)")
        else:
            # Single-level mode (for evaluation or single-level training)
            from gym_gvgai.envs import GVGAI_Env
            use_level = train_levels[0] if train_levels else level
            # GVGAI_Env(game, level, version) — level selects lvl file, version selects game dir
            gvgai_env = GVGAI_Env(game, use_level, 0)
            env = GVGAIGymnasiumWrapper(gvgai_env)
            print(f"Using GVGAI environment: {game} level {use_level}")
        
    except ImportError:
        # Fallback for testing without GVGAI
        print("Warning: gvgai not installed, using placeholder environment")
        env = _create_placeholder_env()
    
    return DualObservationWrapper(env, local_size=local_size, encoding=encoding)


class GVGAIGymnasiumWrapper(gym.Env):
    """
    Wraps the original GVGAI (old gym API) to Gymnasium API.
    
    Converts:
    - reset() -> (obs, info)
    - step() -> (obs, reward, terminated, truncated, info)
    """
    
    def __init__(self, gvgai_env):
        super().__init__()
        self.gvgai_env = gvgai_env
        
        # Convert old gym action space to gymnasium space
        old_action_space = gvgai_env.action_space
        self.action_space = spaces.Discrete(old_action_space.n)
        
        # GVGAI returns (H, W, C) images  
        orig_shape = (110, 300, 4)  # Typical GVGAI shape, will update on first obs
        self.observation_space = spaces.Box(
            low=0, high=255, 
            shape=orig_shape,
            dtype=np.uint8
        )
        
        self._max_steps = 2000
        self._step_count = 0
        self._last_obs = None  # For render() support
    
    def reset(self, seed=None, options=None):
        if seed is not None:
            np.random.seed(seed)
        
        obs = self.gvgai_env.reset()
        self._step_count = 0
        
        # Convert RGBA to RGB if needed
        if obs.shape[-1] == 4:
            obs = obs[:, :, :3]
        
        # Update observation space to match actual observation shape
        if obs.shape != self.observation_space.shape:
            self.observation_space = spaces.Box(
                low=0, high=255, 
                shape=obs.shape,
                dtype=np.uint8
            )
        
        # Get avatar position from GVGAI state API
        info = self._get_state_info()
        
        obs_out = obs.astype(np.uint8)
        self._last_obs = obs_out.copy()  # Cache for render()
        return obs_out, info
    
    def step(self, action):
        self._step_count += 1
        
        # Old API returns (obs, reward, done, info)
        obs, reward, done, info = self.gvgai_env.step(action)
        
        # Convert RGBA to RGB if needed
        if hasattr(obs, 'shape') and obs.shape[-1] == 4:
            obs = obs[:, :, :3]
        
        # Convert to new API: terminated vs truncated
        # terminated = episode ended by game rules (win or lose)
        # truncated = episode cut short by time limit (not game over)
        terminated = done
        truncated = (not done) and (self._step_count >= self._max_steps)
        
        # Add success indicator for SB3 logging
        info['is_success'] = info.get('winner') == 'PLAYER_WINS'
        
        # Add avatar position from GVGAI state API
        state_info = self._get_state_info()
        info.update(state_info)
        
        obs_out = obs.astype(np.uint8)
        self._last_obs = obs_out.copy()  # Cache for render()
        return obs_out, float(reward), terminated, truncated, info
    
    def close(self):
        self.gvgai_env.close()
    
    def render(self):
        """Return the last observation as an RGB frame."""
        return self._last_obs
    
    def _cache_obs(self, obs):
        """Cache observation for render()."""
        self._last_obs = obs.copy() if obs is not None else None
    
    def _get_state_info(self) -> Dict[str, Any]:
        """
        Extract useful state information from GVGAI.
        
        Returns:
            Dict with avatar_pixel_pos and other state info
        """
        info = {}
        try:
            # Access GVGAI state observation
            sso = self.gvgai_env.GVGAI.sso
            if sso is not None and hasattr(sso, 'avatarPosition'):
                # avatarPosition is [x, y] in pixels (may be empty list initially)
                avatar_pos = sso.avatarPosition
                if avatar_pos is not None and len(avatar_pos) >= 2:
                    info['avatar_pixel_pos'] = (avatar_pos[0], avatar_pos[1])
                
                # Also grab other useful state info
                if hasattr(sso, 'gameScore'):
                    info['game_score'] = sso.gameScore
                if hasattr(sso, 'gameTick'):
                    info['game_tick'] = sso.gameTick
                if hasattr(sso, 'isAvatarAlive'):
                    info['avatar_alive'] = sso.isAvatarAlive
        except (AttributeError, TypeError):
            # State API not available
            pass
        
        return info


class MultiLevelGVGAIWrapper(gym.Env):
    """
    Wraps GVGAI to randomly alternate between training levels on each reset.
    
    Following DORL (Hu et al., 2023): training uses 2 levels (0 and 1)
    randomly alternated each episode. Since GVGAI_Env bakes in the level
    at construction time, this wrapper creates a fresh env on each reset()
    when the chosen level differs from the current one.
    
    Args:
        game: GVGAI game name (e.g., "zelda")
        levels: List of levels to alternate between (e.g., [0, 1])
        rng_seed: Optional seed for the level selection RNG
    """
    
    metadata = {"render_modes": ["rgb_array"]}
    
    def __init__(self, game: str, levels: List[int], rng_seed: Optional[int] = None):
        super().__init__()
        self.game = game
        self.levels = levels
        self._rng = np.random.default_rng(rng_seed)
        self._current_level: Optional[int] = None
        self._current_env: Optional[GVGAIGymnasiumWrapper] = None
        
        # Create initial env on first level to establish action/obs spaces
        self._create_env(levels[0])
        self.action_space = self._current_env.action_space
        self.observation_space = self._current_env.observation_space
    
    def _create_env(self, level: int):
        """Create a new GVGAI env for the given level."""
        if self._current_env is not None:
            try:
                self._current_env.close()
            except Exception:
                pass
        
        from gym_gvgai.envs import GVGAI_Env
        gvgai_env = GVGAI_Env(self.game, level, 0)
        self._current_env = GVGAIGymnasiumWrapper(gvgai_env)
        self._current_level = level
    
    def reset(self, seed=None, options=None):
        """Reset with a randomly chosen level."""
        level = int(self._rng.choice(self.levels))
        
        # Only recreate env if level changed (optimization)
        if level != self._current_level:
            self._create_env(level)
        
        obs, info = self._current_env.reset(seed=seed, options=options)
        info["level"] = self._current_level
        
        # Update obs space in case GVGAI returns different shape
        self.observation_space = self._current_env.observation_space
        return obs, info
    
    def step(self, action):
        obs, reward, terminated, truncated, info = self._current_env.step(action)
        info["level"] = self._current_level
        return obs, reward, terminated, truncated, info
    
    def close(self):
        if self._current_env is not None:
            try:
                self._current_env.close()
            except Exception:
                pass
    
    def render(self):
        if self._current_env is not None:
            return self._current_env.render()
        return None


def _create_placeholder_env(grid_size: int = 10):
    """
    Create a simple grid navigation environment for testing without GVGAI.
    
    A 10x10 grid where agent (green) must reach goal (red).
    This provides meaningful learning signal to verify HDORL works.
    """
    
    class SimpleGridEnv(gym.Env):
        """
        Simple grid world for testing HDORL architecture.
        
        - Agent (green square) starts at random position
        - Goal (red square) at random position
        - Agent receives reward based on distance to goal
        - Episode ends when agent reaches goal or max steps
        """
        metadata = {"render_modes": ["rgb_array"]}
        
        def __init__(self, size: int = 10, max_steps: int = 100, render_mode: str = "rgb_array"):
            super().__init__()
            self.size = size
            self.max_steps = max_steps
            self.render_mode = render_mode
            self.pixel_size = 10  # Each grid cell = 10x10 pixels
            
            # Image observation: (H, W, C) format
            img_size = size * self.pixel_size
            self.observation_space = spaces.Box(
                low=0, high=255, 
                shape=(img_size, img_size, 3), 
                dtype=np.uint8
            )
            
            # 5 discrete actions: noop, up, down, left, right
            self.action_space = spaces.Discrete(5)
            
            # State
            self.agent_pos = None
            self.goal_pos = None
            self.steps = 0
            self._np_random = None
        
        def reset(self, seed=None, options=None):
            super().reset(seed=seed)
            if seed is not None:
                self._np_random = np.random.default_rng(seed)
            elif self._np_random is None:
                self._np_random = np.random.default_rng()
            # else: keep existing _np_random for deterministic episode resets
            
            # Random start and goal positions (not same)
            self.agent_pos = [
                self._np_random.integers(0, self.size),
                self._np_random.integers(0, self.size)
            ]
            self.goal_pos = [
                self._np_random.integers(0, self.size),
                self._np_random.integers(0, self.size)
            ]
            while self.goal_pos == self.agent_pos:
                self.goal_pos = [
                    self._np_random.integers(0, self.size),
                    self._np_random.integers(0, self.size)
                ]
            
            self.steps = 0
            return self._get_obs(), {"agent_pos": self.agent_pos, "goal_pos": self.goal_pos}
        
        def step(self, action):
            self.steps += 1
            
            # Execute action: 0=noop, 1=up, 2=down, 3=left, 4=right
            if action == 1 and self.agent_pos[0] > 0:  # up
                self.agent_pos[0] -= 1
            elif action == 2 and self.agent_pos[0] < self.size - 1:  # down
                self.agent_pos[0] += 1
            elif action == 3 and self.agent_pos[1] > 0:  # left
                self.agent_pos[1] -= 1
            elif action == 4 and self.agent_pos[1] < self.size - 1:  # right
                self.agent_pos[1] += 1
            
            # Check if reached goal
            reached_goal = (self.agent_pos == self.goal_pos)
            
            # Reward: +10 for reaching goal, -0.1 per step (encourages efficiency)
            if reached_goal:
                reward = 10.0
            else:
                # Small negative reward per step + distance-based shaping
                dist = abs(self.agent_pos[0] - self.goal_pos[0]) + abs(self.agent_pos[1] - self.goal_pos[1])
                reward = -0.1 - 0.01 * dist
            
            # Episode termination
            terminated = reached_goal
            truncated = (self.steps >= self.max_steps)
            
            info = {
                "agent_pos": self.agent_pos.copy(),
                "goal_pos": self.goal_pos.copy(),
                "reached_goal": reached_goal,
            }
            
            return self._get_obs(), reward, terminated, truncated, info
        
        def _get_obs(self):
            """Render grid as RGB image."""
            img_size = self.size * self.pixel_size
            obs = np.zeros((img_size, img_size, 3), dtype=np.uint8)
            
            # Fill with dark gray background
            obs[:] = [40, 40, 40]
            
            # Draw grid lines (only interior lines, skip boundary)
            for i in range(1, self.size):
                idx = i * self.pixel_size
                if idx < img_size:
                    obs[idx, :] = [60, 60, 60]
                    obs[:, idx] = [60, 60, 60]
            
            # Draw goal (red)
            gy, gx = self.goal_pos
            obs[gy*self.pixel_size:(gy+1)*self.pixel_size,
                gx*self.pixel_size:(gx+1)*self.pixel_size] = [255, 0, 0]
            
            # Draw agent (green) - draw on top of goal if overlapping
            ay, ax = self.agent_pos
            obs[ay*self.pixel_size:(ay+1)*self.pixel_size,
                ax*self.pixel_size:(ax+1)*self.pixel_size] = [0, 255, 0]
            
            return obs
        
        def render(self):
            if self.render_mode == "rgb_array":
                return self._get_obs()
    
    return SimpleGridEnv(size=grid_size)


# Export
__all__ = ["DualObservationWrapper", "make_dual_obs_env", "GVGAIGymnasiumWrapper", "MultiLevelGVGAIWrapper", "TileVectorEncoder"]
