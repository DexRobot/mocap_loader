"""Asynchronous trajectory buffer for RL environments.

This module provides efficient management of persistent trajectory buffers
for parallel RL environments, enabling asynchronous trajectory replacement
and GPU-only access patterns.
"""

from typing import Dict, Optional, Tuple, Any

import torch
from torch import Tensor

from .dataset import HandTrajectoryDataset


class RLTrajectoryBuffer:
    """Manages a persistent buffer of trajectories for RL environments.
    
    Keeps N trajectories in GPU memory, replacing them individually as environments
    complete their episodes. Designed for efficient use with parallel simulators
    like Isaac Gym.
    
    Key features:
    - Persistent GPU memory allocation for all trajectories
    - Individual trajectory replacement (not batch-synchronous)
    - Efficient GPU-only indexing for current timesteps
    - Automatic handling of done environments
    """
    
    # Field configuration: name -> (dimensions, dtype)
    FIELD_CONFIGS = {
        'mano_rotations': {'dims': (15, 3), 'dtype': torch.float32},  # 15 joints × 3 axis-angle parameters
        'mano_shape': {'dims': 10, 'dtype': torch.float32},
        'mano_translation': {'dims': 3, 'dtype': torch.float32},
        'mano_global_rotation': {'dims': 3, 'dtype': torch.float32},
        'object_pose': {'dims': 6, 'dtype': torch.float32},  # Position + axis-angle
        'attention_mask': {'dims': None, 'dtype': torch.float32},  # 1D, no feature dim
        # Metadata fields (1D tensors, no trajectory dimension)
        'metadata_operator_id': {'dims': None, 'dtype': torch.long},
        'metadata_object_id': {'dims': None, 'dtype': torch.long},
        'metadata_manipulation_id': {'dims': None, 'dtype': torch.long},
        'metadata_trajectory_length': {'dims': None, 'dtype': torch.long},
        'metadata_fps': {'dims': None, 'dtype': torch.float32},  # Frame rate in Hz
        'metadata_time_offset': {'dims': None, 'dtype': torch.float32},  # Time offset for active loading
    }
    
    def __init__(
        self, 
        dataset: HandTrajectoryDataset,
        num_envs: int,
        max_trajectory_length: Optional[int] = None,
        device: str = "cuda",
        verbose: bool = False
    ):
        """Initialize the RL trajectory buffer.
        
        Args:
            dataset: HandTrajectoryDataset instance to sample trajectories from
            num_envs: Number of parallel environments
            max_trajectory_length: Maximum trajectory length for buffer allocation.
                If None, uses dataset.max_sequence_length
            device: Device for trajectory buffers (typically "cuda")
            verbose: Whether to print initialization info
        """
        self.dataset = dataset
        self.num_envs = num_envs
        self.max_length = max_trajectory_length or dataset.max_sequence_length
        self.device = device
        self.verbose = verbose
        self.field_configs = self.FIELD_CONFIGS.copy()
        
        if verbose:
            print(f"Initializing RLTrajectoryBuffer:")
            print(f"  - Num environments: {num_envs}")
            print(f"  - Max trajectory length: {self.max_length}")
            print(f"  - Device: {device}")
            print(f"  - Available trajectories: {len(dataset)}")
        
        # Initialize all buffers using field configuration
        self.buffers = {}
        self._init_buffers()
        
        # Track actual lengths and current positions
        self.trajectory_lengths = torch.zeros(
            num_envs, dtype=torch.long, device=device
        )
        self.current_timesteps = torch.zeros(
            num_envs, dtype=torch.long, device=device
        )
        
        # Track trajectory IDs for debugging/analysis
        self.trajectory_ids = [""] * num_envs
        
        # Initialize with random trajectories
        self.reset_envs(torch.arange(num_envs))
    
    @property
    def mano_rotations_shape(self) -> Tuple[int, int]:
        """Get the shape of mano rotations parameters."""
        return self.field_configs['mano_rotations']['dims']
    
    @property
    def hand_pose_dim(self) -> int:
        """Get the flattened dimension of hand pose (mano_rotations).
        
        Returns:
            int: 45 (15 joints × 3 axis-angle parameters)
        """
        shape = self.mano_rotations_shape
        return shape[0] * shape[1]  # 15 * 3 = 45
    
    def _init_buffers(self):
        """Initialize all trajectory buffers based on field configuration."""
        for field_name, config in self.field_configs.items():
            dims = config['dims']
            dtype = config['dtype']
            
            # Precompute shape based on field type
            if field_name.startswith('metadata_'):
                # Metadata fields are 1D (one value per environment)
                shape = (self.num_envs,)
            elif dims is None:
                # 2D fields without feature dimension (e.g., attention_mask)
                # These are special fields that need trajectory dimension but no feature dimension
                shape = (self.num_envs, self.max_length)
            elif isinstance(dims, tuple):
                # Multi-dimensional features (e.g., mano_rotations: [15, 3])
                shape = (self.num_envs, self.max_length) + dims
            else:
                # Single dimension features
                shape = (self.num_envs, self.max_length, dims)
            
            self.buffers[field_name] = torch.zeros(
                shape, device=self.device, dtype=dtype
            )
    
    def reset_envs(self, env_ids: Tensor):
        """Load new trajectories for specified environments.
        
        This is the key difference from DataLoader - we only replace specific
        environment trajectories, not the entire batch.
        
        Args:
            env_ids: Tensor of environment indices to reset
        """
        if len(env_ids) == 0:
            return
        
        env_ids_cpu = env_ids.cpu()
        
        # Sample new trajectory indices
        traj_indices = torch.randint(
            0, len(self.dataset), (len(env_ids),), dtype=torch.long
        )
        
        if self.verbose and len(env_ids) > 10:
            print(f"Resetting {len(env_ids)} environments...")
        
        # Get metadata batch for the selected trajectories
        metadata_batch = self.dataset.get_metadata_batch(traj_indices)
        
        # Batch load trajectories
        trajectories = []
        for i, traj_idx in enumerate(traj_indices):
            traj_data = self.dataset[traj_idx.item()]
            trajectories.append(traj_data)
            # Store trajectory ID for tracking
            self.trajectory_ids[env_ids_cpu[i].item()] = traj_data.get(
                'trajectory_id', f'traj_{traj_idx.item()}'
            )
        
        # Find max length in this batch for efficient copying
        batch_max_len = max(
            min(traj['sequence_length'], self.max_length) 
            for traj in trajectories
        )
        
        # Prepare batch tensors on CPU first using field configuration
        batch_data = {}
        for field_name, config in self.field_configs.items():
            # Skip metadata fields - they're handled separately
            if field_name.startswith('metadata_'):
                continue
                
            dims = config['dims']
            dtype = config['dtype']
            
            if dims is None:
                # 2D fields without feature dimension (e.g., attention_mask)
                batch_data[field_name] = torch.zeros(
                    (len(env_ids), batch_max_len), dtype=dtype
                )
            elif isinstance(dims, tuple):
                # Multi-dimensional features (e.g., mano_rotations: [15, 3])
                batch_data[field_name] = torch.zeros(
                    (len(env_ids), batch_max_len) + dims, dtype=dtype
                )
            else:
                # Single dimension features
                batch_data[field_name] = torch.zeros(
                    (len(env_ids), batch_max_len, dims), dtype=dtype
                )
        
        batch_lengths = torch.zeros(len(env_ids), dtype=torch.long)
        
        # Fill batch tensors
        for i, traj in enumerate(trajectories):
            length = min(traj['sequence_length'], self.max_length)
            
            # Copy trajectory data for each field
            for field_name in self.field_configs.keys():
                # Skip metadata fields
                if field_name.startswith('metadata_'):
                    continue
                # Standard field copy - data format must be consistent
                traj_data = traj[field_name][:length]
                
                # Validate expected shapes - fail fast on unexpected data
                if field_name == 'object_pose':
                    if traj_data.shape[-1] != 6:
                        raise RuntimeError(
                            f"object_pose must be 6D (position + axis-angle). "
                            f"Got shape {traj_data.shape}."
                        )
                
                batch_data[field_name][i, :length] = traj_data
            
            batch_lengths[i] = length
        
        # Clear buffers for environments being reset
        for field_name in self.field_configs.keys():
            if not field_name.startswith('metadata_'):
                self.buffers[field_name][env_ids] = 0
        
        # Single vectorized copy to GPU buffers for trajectory data
        for field_name in self.field_configs.keys():
            if not field_name.startswith('metadata_'):
                self.buffers[field_name][env_ids, :batch_max_len] = batch_data[field_name].to(self.device)
        
        # Update metadata buffers
        self.buffers['metadata_operator_id'][env_ids] = metadata_batch['operator_ids'].to(self.device)
        self.buffers['metadata_object_id'][env_ids] = metadata_batch['object_ids'].to(self.device)
        self.buffers['metadata_manipulation_id'][env_ids] = metadata_batch['manipulation_ids'].to(self.device)
        self.buffers['metadata_trajectory_length'][env_ids] = metadata_batch['trajectory_lengths'].to(self.device)
        self.buffers['metadata_fps'][env_ids] = metadata_batch['fps_values'].to(self.device)
        self.buffers['metadata_time_offset'][env_ids] = metadata_batch['time_offsets'].to(self.device)
        
        # Reset tracking (vectorized)
        self.trajectory_lengths[env_ids] = batch_lengths.to(self.device)
        self.current_timesteps[env_ids] = 0
    
    def get_current_observations(self, include_metadata: bool = False) -> Dict[str, Tensor]:
        """Get current timestep observations for all environments.
        
        This uses efficient GPU indexing with no CPU-GPU transfer.
        
        Args:
            include_metadata: If True, include metadata fields in the observations.
                Default is False for efficiency in tight training loops.
        
        Returns:
            Dictionary containing current observations for all environments:
            - mano_rotations: [N, 15, 3] MANO joint rotations (15 joints × 3 axis-angle)
            - mano_shape: [N, 10] MANO shape parameters
            - mano_translation: [N, 3] Global translation
            - mano_global_rotation: [N, 3] Global rotation
            - object_pose: [N, 6] Object pose (position + axis-angle)
            - attention_mask: [N] Binary mask for valid data
            
            If include_metadata is True, also includes:
            - metadata_operator_id: [N] Operator IDs
            - metadata_object_id: [N] Object IDs
            - metadata_manipulation_id: [N] Manipulation type IDs
            - metadata_trajectory_length: [N] Original trajectory lengths
            - metadata_fps: [N] Frame rates in Hz
            - metadata_time_offset: [N] Time offsets in seconds
        """
        # Create gather indices
        env_indices = torch.arange(self.num_envs, device=self.device)
        time_indices = self.current_timesteps
        
        # Efficient GPU gather using field configuration
        current_obs = {}
        for field_name in self.field_configs.keys():
            if field_name.startswith('metadata_'):
                # Only include metadata if requested
                if include_metadata:
                    # Metadata fields are 1D, only indexed by environment
                    current_obs[field_name] = self.buffers[field_name][env_indices]
            else:
                # Trajectory fields are indexed by both environment and time
                current_obs[field_name] = self.buffers[field_name][env_indices, time_indices]
        
        return current_obs
    
    def get_current_metadata(self) -> Dict[str, Tensor]:
        """Get metadata for all environments.
        
        This provides efficient access to trajectory metadata without including
        time-varying observation data. Useful after resets or for logging.
        
        Returns:
            Dictionary containing metadata for all environments:
            - operator_id: [N] Operator IDs for current trajectories
            - object_id: [N] Object IDs for current trajectories
            - manipulation_id: [N] Manipulation type IDs
            - trajectory_length: [N] Original trajectory lengths
            - fps: [N] Frame rates in Hz (typically 100 Hz)
            - time_offset: [N] Time offsets in seconds for active loading
        """
        metadata = {}
        env_indices = torch.arange(self.num_envs, device=self.device)
        
        # Only return metadata fields (without 'metadata_' prefix for cleaner API)
        for field_name in self.field_configs.keys():
            if field_name.startswith('metadata_'):
                # Remove 'metadata_' prefix for cleaner return keys
                clean_name = field_name.replace('metadata_', '')
                metadata[clean_name] = self.buffers[field_name][env_indices]
        
        return metadata
    
    def get_observations_at_timestep(self, timestep: int, include_metadata: bool = False) -> Dict[str, Tensor]:
        """Get observations at a specific timestep for all environments.
        
        Args:
            timestep: The timestep index to retrieve
            include_metadata: If True, include metadata fields in the observations.
                Default is False for consistency with step() method.
            
        Returns:
            Dictionary containing observations at the specified timestep
        """
        # Clamp timestep to valid range for each environment
        clamped_timesteps = torch.clamp(
            torch.full((self.num_envs,), timestep, device=self.device, dtype=torch.long),
            max=self.trajectory_lengths - 1
        )
        
        env_indices = torch.arange(self.num_envs, device=self.device)
        
        result = {}
        for field_name in self.field_configs.keys():
            if field_name.startswith('metadata_'):
                # Only include metadata if requested
                if include_metadata:
                    # Metadata fields are 1D, only indexed by environment
                    result[field_name] = self.buffers[field_name][env_indices]
            else:
                # Trajectory fields are indexed by both environment and time
                result[field_name] = self.buffers[field_name][env_indices, clamped_timesteps]
        
        return result
    
    def step(self, auto_reset: bool = True) -> Tuple[Dict[str, Tensor], Tensor]:
        """Advance timesteps and optionally handle resets.
        
        Args:
            auto_reset: If True, automatically reset done environments.
                If False, done environments stay at their final timestep.
        
        Returns:
            Tuple of:
            - Current observations dictionary (without metadata for efficiency)
            - Done mask indicating which environments finished their trajectories
        
        Note:
            Metadata is not included in observations for efficiency. Use 
            get_current_metadata() to access metadata when needed (e.g., after resets).
        """
        # Get current observations before stepping (without metadata for efficiency)
        obs = self.get_current_observations(include_metadata=False)
        
        # Advance timesteps
        self.current_timesteps += 1
        
        # Check which envs are done
        done_mask = self.current_timesteps >= self.trajectory_lengths
        
        if auto_reset and done_mask.any():
            # Asynchronously reset done environments
            done_envs = torch.where(done_mask)[0]
            self.reset_envs(done_envs)
        elif not auto_reset:
            # Clamp timesteps to trajectory length
            self.current_timesteps = torch.minimum(
                self.current_timesteps, 
                self.trajectory_lengths - 1
            )
        
        return obs, done_mask
    
    def get_trajectory_window(
        self, 
        window_size: int, 
        centered: bool = False,
        include_metadata: bool = False
    ) -> Dict[str, Tensor]:
        """Get a window of observations around current timesteps.
        
        Useful for models that need temporal context. This implementation is fully
        vectorized and handles padding/masking correctly.
        
        Args:
            window_size: Size of the observation window
            centered: If True, window is centered on current timestep.
                If False, window includes past observations only.
            include_metadata: If True, include metadata fields in the observations.
                Default is False for consistency with step() method.
        
        Returns:
            Dictionary with windowed observations:
            - Each value has shape [N, window_size, ...] 
            - Padded with zeros where data is unavailable
            - attention_mask indicates valid vs padded data
            
            If include_metadata is True, also includes metadata fields
            (shape [N] since metadata doesn't vary with time).
        """
        # Calculate window offsets
        if centered:
            half_window = window_size // 2
            start_offset = -half_window
            end_offset = window_size - half_window
        else:
            start_offset = -(window_size - 1)
            end_offset = 1
        
        # Create window indices for all environments
        env_indices = torch.arange(self.num_envs, device=self.device)
        current_t = self.current_timesteps
        
        # Calculate start and end indices for each environment
        start_indices = torch.clamp(current_t + start_offset, min=0)
        end_indices = torch.clamp(
            current_t + end_offset, 
            max=self.trajectory_lengths
        )
        
        # Initialize window data
        window_data = {}
        for field_name, config in self.field_configs.items():
            dims = config['dims']
            dtype = config['dtype']
            
            if field_name.startswith('metadata_'):
                # Only include metadata if requested
                if include_metadata:
                    # Metadata fields are 1D (no window dimension)
                    window_data[field_name] = torch.zeros(
                        (self.num_envs,), device=self.device, dtype=dtype
                    )
            elif dims is None:
                # 2D fields without feature dimension (e.g., attention_mask)
                window_data[field_name] = torch.zeros(
                    (self.num_envs, window_size), device=self.device, dtype=dtype
                )
            elif isinstance(dims, tuple):
                # Multi-dimensional features (e.g., mano_rotations: [15, 3])
                window_data[field_name] = torch.zeros(
                    (self.num_envs, window_size) + dims, device=self.device, dtype=dtype
                )
            else:
                # Single dimension features
                window_data[field_name] = torch.zeros(
                    (self.num_envs, window_size, dims), device=self.device, dtype=dtype
                )
        
        # Vectorized window extraction
        for env_idx in range(self.num_envs):
            start_t = start_indices[env_idx].item()
            end_t = end_indices[env_idx].item()
            actual_window = end_t - start_t
            
            if actual_window > 0:
                # Calculate where to place in output window
                if centered:
                    # Center the data in the window
                    current_pos = current_t[env_idx].item()
                    out_start = max(0, half_window - (current_pos - start_t))
                else:
                    # Right-align the data (most recent at the end)
                    out_start = window_size - actual_window
                out_end = out_start + actual_window
                
                # Copy data for all fields
                for field_name in self.field_configs.keys():
                    if field_name.startswith('metadata_'):
                        # Only include metadata if requested
                        if include_metadata:
                            # Metadata fields are constant per environment, just copy the value
                            window_data[field_name][env_idx] = self.buffers[field_name][env_idx]
                    else:
                        # Trajectory fields need windowing
                        window_data[field_name][env_idx, out_start:out_end] = \
                            self.buffers[field_name][env_idx, start_t:end_t]
        
        return window_data
    
    def get_stats(self) -> Dict[str, float]:
        """Get statistics about the current buffer state.
        
        Returns:
            Dictionary with buffer statistics
        """
        progress = self.current_timesteps.float() / self.trajectory_lengths.float()
        
        return {
            'mean_progress': progress.mean().item(),
            'min_progress': progress.min().item(),
            'max_progress': progress.max().item(),
            'num_near_done': (progress > 0.9).sum().item(),
            'mean_timestep': self.current_timesteps.float().mean().item(),
            'mean_traj_length': self.trajectory_lengths.float().mean().item(),
        }