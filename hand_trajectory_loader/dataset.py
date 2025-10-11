import functools
import os
import re
from pathlib import Path
from typing import Dict, List, Optional, Any

import numpy as np
import torch
from torch.utils.data import Dataset

from .adapters import OldNPYAdapter, NewNPYAdapter, LanceAdapter


class HandTrajectoryDataset(Dataset):
    """PyTorch Dataset for MANO manipulation trajectories.
    
    This dataset loads MANO hand motion capture trajectories from NPY files,
    providing a standard PyTorch interface for parallel data loading and
    seamless integration with training pipelines.
    """
    
    def __init__(
        self,
        base_path: Optional[str] = None,
        operators: Optional[List[str]] = None,
        objects: Optional[List[str]] = None,
        manipulation_types: Optional[List[str]] = None,
        max_sequence_length: int = 1024,
        include_suffix_files: bool = True,
        load_active_only: bool = True,
        device: str = "cpu",
        cache_size: int = 8192,
        verbose: bool = True,
    ):
        """Initialize MANO trajectory dataset.
        
        Args:
            base_path: Base path to mocap data directory. If None, will try to use
                the MANO_DATASET_PATH environment variable
            operators: List of operator IDs (e.g., ["s01", "s02"]). If None, auto-discover
            objects: List of objects (e.g., ["cube2", "cylinder"]). If None, auto-discover
            manipulation_types: List of manipulation types (e.g., ["01", "02", "03"]). If None, auto-discover
            max_sequence_length: Fixed output sequence length. Trajectories will be
                truncated or padded to this length. Default: 1024 (reduced from 2048)
            include_suffix_files: Whether to include files with letter suffixes
            load_active_only: Whether to load only active manipulation frames. Default: True
            device: PyTorch device for tensors
            cache_size: Maximum number of trajectories to cache in memory (default: 8192, ~71GB RAM for full dataset)
            verbose: Whether to print detailed information during initialization
        """
        # Determine base path
        if base_path is None:
            base_path = os.environ.get('MANO_DATASET_PATH')
            if base_path is None:
                raise ValueError(
                    "base_path not provided and MANO_DATASET_PATH environment variable not set. "
                    "Please either pass base_path parameter or set MANO_DATASET_PATH environment variable."
                )
            if verbose:
                print(f"Using MANO_DATASET_PATH environment variable: {base_path}")
        
        self.base_path = Path(base_path)
        self.operators = operators
        self.objects = objects
        self.manipulation_types = manipulation_types
        self.max_sequence_length = max_sequence_length
        self.include_suffix_files = include_suffix_files
        self.load_active_only = load_active_only
        self.device = device
        self.cache_size = cache_size
        self.verbose = verbose
        
        if not self.base_path.exists():
            raise FileNotFoundError(f"Base path not found: {self.base_path}")
        
        # Discover available trajectories
        self.trajectory_paths = []
        self.trajectory_info = []
        self._discover_trajectories()
        
        # Build metadata tensors for efficient batched access
        self._build_metadata_tensors()
        
        # Configure caching
        self._setup_cache()
        
        print(f"HandTrajectoryDataset initialized:")
        print(f"  Base path: {self.base_path}")
        print(f"  Found {len(self.trajectory_paths)} trajectories")
        print(f"  Device: {self.device}")
        print(f"  Cache size: {self.cache_size}")
        
    def _discover_trajectories(self):
        """Discover all valid trajectory files based on criteria."""
        # Get all operators - filter out non-existent ones early
        if self.operators:
            operator_dirs = []
            for op in self.operators:
                op_dir = self.base_path / op
                if op_dir.exists():
                    operator_dirs.append(op_dir)
                elif self.verbose:
                    print(f"  Warning: Operator directory not found: {op}")
        else:
            operator_dirs = [d for d in self.base_path.iterdir() if d.is_dir()]
        
        for operator_dir in operator_dirs:
            operator_id = operator_dir.name
            
            # Get all objects for this operator - filter out non-existent ones early
            if self.objects:
                object_dirs = []
                for obj in self.objects:
                    obj_dir = operator_dir / obj
                    if obj_dir.exists():
                        object_dirs.append(obj_dir)
                    elif self.verbose:
                        print(f"  Warning: Object directory not found: {obj} for operator {operator_id}")
            else:
                object_dirs = [d for d in operator_dir.iterdir() if d.is_dir()]
            
            for object_dir in object_dirs:
                    
                object_name = object_dir.name
                
                # Find all trajectory directories
                for traj_dir in object_dir.iterdir():
                    if not traj_dir.is_dir():
                        continue
                    
                    # Parse trajectory name: {object}_{manipulation}_{sequence}
                    match = re.match(f"{object_name}_(\\d+)_(\\d+)", traj_dir.name)
                    if not match:
                        continue
                    
                    manipulation_type = match.group(1)
                    sequence_id = match.group(2)
                    
                    # Filter by manipulation types if specified
                    if self.manipulation_types and manipulation_type not in self.manipulation_types:
                        continue
                    
                    # Find NPY files
                    npy_files = list(traj_dir.glob("*_mano.npy"))
                    
                    # Filter based on suffix settings
                    if not self.include_suffix_files:
                        filtered_files = []
                        for npy_file in npy_files:
                            name_without_ext = npy_file.stem.replace("_mano", "")
                            has_letter_suffix = bool(re.search(r'_[a-zA-Z]+$', name_without_ext))
                            if not has_letter_suffix:
                                filtered_files.append(npy_file)
                        npy_files = filtered_files
                    
                    if npy_files:
                        # Use first matching file
                        npy_path = npy_files[0]
                        
                        info = {
                            'path': str(npy_path),
                            'operator': operator_id,
                            'object': object_name,
                            'manipulation_type': manipulation_type,
                            'sequence_id': sequence_id,
                            'trajectory_name': traj_dir.name,
                        }
                        
                        self.trajectory_paths.append(npy_path)
                        self.trajectory_info.append(info)
        
        if not self.trajectory_paths:
            raise FileNotFoundError(
                f"No valid trajectories found in {self.base_path} with specified criteria"
            )
        
        # Show manipulation type distribution only in verbose mode
        if self.verbose and len(self.trajectory_info) < 1000:  # Only show for small datasets
            manipulation_counts = {}
            for info in self.trajectory_info:
                manipulation_type = info['manipulation_type']
                manipulation_counts[manipulation_type] = manipulation_counts.get(manipulation_type, 0) + 1
            print(f"  Manipulation type distribution: {manipulation_counts}")
    
    def _build_metadata_tensors(self):
        """Convert string metadata to tensor representation for efficient batched access.
        
        Creates separate tensors for each metadata field and bidirectional mappings
        between strings and integer IDs.
        """
        num_trajs = len(self.trajectory_info)
        
        # Create mappings for string fields
        self.operator_to_id = {}
        self.object_to_id = {}
        self.manipulation_to_id = {}
        
        # Build unique mappings
        for info in self.trajectory_info:
            if info['operator'] not in self.operator_to_id:
                self.operator_to_id[info['operator']] = len(self.operator_to_id)
            if info['object'] not in self.object_to_id:
                self.object_to_id[info['object']] = len(self.object_to_id)
            if info['manipulation_type'] not in self.manipulation_to_id:
                self.manipulation_to_id[info['manipulation_type']] = len(self.manipulation_to_id)
        
        # Create reverse mappings for decoding
        self.id_to_operator = {v: k for k, v in self.operator_to_id.items()}
        self.id_to_object = {v: k for k, v in self.object_to_id.items()}
        self.id_to_manipulation = {v: k for k, v in self.manipulation_to_id.items()}
        
        # Initialize metadata tensors
        self.operator_ids = torch.zeros(num_trajs, dtype=torch.long)
        self.object_ids = torch.zeros(num_trajs, dtype=torch.long)
        self.manipulation_ids = torch.zeros(num_trajs, dtype=torch.long)
        # Initialize with -1 to indicate "not yet loaded"
        self.trajectory_lengths = torch.full((num_trajs,), -1, dtype=torch.long)
        self.active_start_frames = torch.full((num_trajs,), -1, dtype=torch.long)
        self.active_end_frames = torch.full((num_trajs,), -1, dtype=torch.long)
        self.frame_offsets = torch.zeros(num_trajs, dtype=torch.long)
        self.fps_values = torch.full((num_trajs,), -1.0, dtype=torch.float32)  # FPS for each trajectory
        self.time_offsets = torch.zeros(num_trajs, dtype=torch.float32)  # Time offset for active loading
        
        # Fill metadata tensors (except trajectory_lengths which will be loaded lazily)
        for idx, info in enumerate(self.trajectory_info):
            self.operator_ids[idx] = self.operator_to_id[info['operator']]
            self.object_ids[idx] = self.object_to_id[info['object']]
            self.manipulation_ids[idx] = self.manipulation_to_id[info['manipulation_type']]
        
        if self.verbose:
            print(f"  Metadata tensors built:")
            print(f"    - {len(self.operator_to_id)} unique operators")
            print(f"    - {len(self.object_to_id)} unique objects")
            print(f"    - {len(self.manipulation_to_id)} unique manipulation types")
            print(f"    - Trajectory lengths and active ranges will be loaded on demand")
    
    def _setup_cache(self):
        """Setup LRU cache for trajectory loading."""
        # Create cached version of load function
        self._load_trajectory_cached = functools.lru_cache(maxsize=self.cache_size)(
            self._load_trajectory_uncached
        )
    
    def _load_trajectory_uncached(self, path: str) -> Dict[str, Any]:
        """Load trajectory using appropriate adapter.

        Args:
            path: Path to data file. For Lance format, may be a virtual path
                  like "dataset.lance#row_idx" to specify which trajectory to load.

        Returns:
            Dictionary with standardized data from adapter

        Note:
            Lance format uses a special virtual path convention "dataset.lance#row_idx"
            because unlike NPY (1 file = 1 trajectory), Lance stores all trajectories
            in a single dataset. The LanceAdapter knows how to parse this format.
        """
        # Handle Lance format (may include virtual #row_idx suffix)
        # Lance paths look like: "trajectories.lance#5" (not a real file path!)
        if LanceAdapter.can_handle(path):
            return LanceAdapter().load(path)

        # Handle NPY formats - read once then detect structure
        if path.endswith('.npy'):
            raw_data = np.load(path, allow_pickle=True).item()

            # Try adapters in order (NewNPY first as it's the future format)
            for adapter_cls in [NewNPYAdapter, OldNPYAdapter]:
                if adapter_cls.can_handle(path, raw_data):
                    return adapter_cls().load(path, raw_data)

            raise ValueError(f"Unknown NPY structure in {path}")

        raise ValueError(f"Unsupported file format: {path}")
    
    def _process_trajectory(self, data: Dict[str, Any]) -> Dict[str, torch.Tensor]:
        """Process adapter output into final tensors with padding and active range slicing.

        Args:
            data: Standardized data dictionary from adapter

        Returns:
            Dictionary with processed tensors ready for training
        """
        # Extract standardized fields from adapter
        mano_pose_flat = data['mano_pose']  # [T, 45]
        mano_shape = data['mano_shape']  # [10] or [T, 10]
        mano_translation = data['mano_translation']  # [T, 3]
        mano_global_rotation = data['mano_global_rotation']  # [T, 3]
        object_pose = data['object_pose']  # [T, 6]
        timestamp = data['timestamp']  # [T]
        fps = data['fps']
        num_frames = data['num_frames']
        active_start = data['active_start_frame']
        active_end = data['active_end_frame']

        # Handle active range slicing if requested
        frame_offset = 0
        time_offset = 0.0

        if self.load_active_only:
            # Slice to active range
            start_frame = active_start
            end_frame = active_end + 1  # +1 to include end frame
            frame_offset = start_frame
            time_offset = timestamp[start_frame] if len(timestamp) > start_frame else 0.0

            mano_pose_flat = mano_pose_flat[start_frame:end_frame]
            mano_translation = mano_translation[start_frame:end_frame]
            mano_global_rotation = mano_global_rotation[start_frame:end_frame]
            object_pose = object_pose[start_frame:end_frame]

            # Handle shape (static or per-frame)
            if mano_shape.ndim == 1:
                # Static shape, tile to match active frames
                active_frames = end_frame - start_frame
                mano_shape = np.tile(mano_shape[np.newaxis, :], (active_frames, 1))
            else:
                # Per-frame shape, slice to active range
                mano_shape = mano_shape[start_frame:end_frame]

            # Update num_frames
            num_frames = end_frame - start_frame

            # Slice optional data
            if 'verts' in data:
                data['verts'] = data['verts'][start_frame:end_frame]
            if 'joints' in data:
                data['joints'] = data['joints'][start_frame:end_frame]
        else:
            # Expand static shape if needed
            if mano_shape.ndim == 1:
                mano_shape = np.tile(mano_shape[np.newaxis, :], (num_frames, 1))
        
        # Padding/truncation to fixed length
        if num_frames > self.max_sequence_length:
            mano_pose_flat = mano_pose_flat[:self.max_sequence_length]
            mano_shape = mano_shape[:self.max_sequence_length]
            mano_translation = mano_translation[:self.max_sequence_length]
            mano_global_rotation = mano_global_rotation[:self.max_sequence_length]
            object_pose = object_pose[:self.max_sequence_length]
        elif num_frames < self.max_sequence_length:
            pad_length = self.max_sequence_length - num_frames
            mano_pose_flat = np.pad(mano_pose_flat, ((0, pad_length), (0, 0)), mode='constant')
            mano_shape = np.pad(mano_shape, ((0, pad_length), (0, 0)), mode='constant')
            mano_translation = np.pad(mano_translation, ((0, pad_length), (0, 0)), mode='constant')
            mano_global_rotation = np.pad(mano_global_rotation, ((0, pad_length), (0, 0)), mode='constant')
            object_pose = np.pad(object_pose, ((0, pad_length), (0, 0)), mode='constant')

        # Create attention mask
        actual_length = min(num_frames, self.max_sequence_length)
        attention_mask = torch.zeros(self.max_sequence_length)
        attention_mask[:actual_length] = 1.0

        # Convert to tensors
        mano_pose_tensor = torch.from_numpy(mano_pose_flat[..., :45]).float()
        mano_rotations = mano_pose_tensor.reshape(-1, 15, 3)  # [T, 15, 3]

        result = {
            'mano_rotations': mano_rotations,
            'mano_shape': torch.from_numpy(mano_shape).float(),
            'mano_translation': torch.from_numpy(mano_translation).float(),
            'mano_global_rotation': torch.from_numpy(mano_global_rotation).float(),
            'object_pose': torch.from_numpy(object_pose).float(),
            'attention_mask': attention_mask.float(),
            'sequence_length': actual_length,
            'fps': fps,
            'time_offset': time_offset,
            'frame_offset': frame_offset,
            'active_start_frame': active_start if not self.load_active_only else 0,
            'active_end_frame': min(active_end - frame_offset, actual_length - 1) if self.load_active_only and frame_offset > 0 else active_end,
        }

        # Handle optional data
        if 'verts' in data:
            verts = data['verts']
            if num_frames > self.max_sequence_length:
                verts = verts[:self.max_sequence_length]
            elif num_frames < self.max_sequence_length:
                pad_length = self.max_sequence_length - num_frames
                verts = np.pad(verts, ((0, pad_length), (0, 0), (0, 0)), mode='constant')
            result['hand_verts'] = torch.from_numpy(verts).float()

        if 'joints' in data:
            joints = data['joints']
            if num_frames > self.max_sequence_length:
                joints = joints[:self.max_sequence_length]
            elif num_frames < self.max_sequence_length:
                pad_length = self.max_sequence_length - num_frames
                joints = np.pad(joints, ((0, pad_length), (0, 0), (0, 0)), mode='constant')
            result['hand_joints'] = torch.from_numpy(joints).float()
        
        # Move to device if not CPU
        if self.device != "cpu":
            result = {k: v.to(self.device) if isinstance(v, torch.Tensor) else v 
                     for k, v in result.items()}
        
        return result
    
    def __len__(self) -> int:
        """Return number of trajectories."""
        return len(self.trajectory_paths)
    
    def __getitem__(self, idx: int) -> Dict[str, Any]:
        """Get a trajectory by index.
        
        Args:
            idx: Index of trajectory
            
        Returns:
            Dictionary containing:
                - mano_rotations: [T, 15, 3] MANO joint rotations (15 joints × 3 axis-angle parameters)
                - mano_shape: [T, 10] MANO shape parameters
                - mano_translation: [T, 3] Global translation
                - mano_global_rotation: [T, 3] Global rotation (axis-angle)
                - object_pose: [T, 6] Object pose (position + axis-angle)
                - attention_mask: [T] Binary mask (1.0 for real data, 0.0 for padding)
                - sequence_length: Actual sequence length (before padding)
                - fps: Frame rate in Hz (typically 100 Hz)
                - time_offset: Time offset in seconds when using active loading
                - trajectory_id: Unique trajectory identifier
                - metadata: Additional trajectory information
        """
        # Get trajectory path and info
        traj_path = self.trajectory_paths[idx]
        traj_info = self.trajectory_info[idx]
        
        # Load trajectory (cached)
        data = self._load_trajectory_cached(str(traj_path))
        
        # Process into tensors
        processed = self._process_trajectory(data)
        
        # Update trajectory length and active range if not yet loaded (lazy loading)
        if self.trajectory_lengths[idx] == -1:
            self.trajectory_lengths[idx] = processed['sequence_length']
            self.frame_offsets[idx] = processed['frame_offset']
            self.fps_values[idx] = processed['fps']
            self.time_offsets[idx] = processed['time_offset']
            self.active_start_frames[idx] = processed['active_start_frame']
            self.active_end_frames[idx] = processed['active_end_frame']
        
        # Add metadata
        processed['trajectory_id'] = traj_info['trajectory_name']
        processed['metadata'] = {
            'operator': traj_info['operator'],
            'object': traj_info['object'],
            'manipulation_type': traj_info['manipulation_type'],
            'sequence_id': traj_info['sequence_id'],
            'path': str(traj_path),
        }
        
        # Add metadata tensors for efficient batched access
        processed['metadata_tensors'] = {
            'operator_id': self.operator_ids[idx],
            'object_id': self.object_ids[idx],
            'manipulation_id': self.manipulation_ids[idx],
            'trajectory_length': self.trajectory_lengths[idx],
            'active_start_frame': self.active_start_frames[idx],
            'active_end_frame': self.active_end_frames[idx],
            'frame_offset': self.frame_offsets[idx],
        }
        
        return processed
    
    def get_trajectory_info(self, idx: int) -> Dict[str, str]:
        """Get metadata for a specific trajectory.
        
        Args:
            idx: Index of trajectory
            
        Returns:
            Dictionary with trajectory metadata
        """
        return self.trajectory_info[idx].copy()
    
    def get_manipulation_distribution(self) -> Dict[str, int]:
        """Get distribution of trajectories across manipulation types.
        
        Returns:
            Dictionary mapping manipulation types to counts
        """
        manipulation_counts = {}
        for info in self.trajectory_info:
            manipulation_type = info['manipulation_type']
            manipulation_counts[manipulation_type] = manipulation_counts.get(manipulation_type, 0) + 1
        return manipulation_counts
    
    def filter_by_manipulation(self, manipulation_type: str) -> List[int]:
        """Get indices of all trajectories with a specific manipulation type.
        
        Args:
            manipulation_type: Manipulation type to filter by
            
        Returns:
            List of trajectory indices
        """
        indices = []
        for idx, info in enumerate(self.trajectory_info):
            if info['manipulation_type'] == manipulation_type:
                indices.append(idx)
        return indices
    
    
    def get_metadata_batch(self, indices: torch.Tensor) -> Dict[str, torch.Tensor]:
        """Get metadata tensors for multiple trajectories.
        
        Provides efficient batched access to metadata without iterating through
        individual trajectories.
        
        Args:
            indices: [N] tensor of trajectory indices
            
        Returns:
            Dictionary containing:
                - operator_ids: [N] tensor of operator IDs
                - object_ids: [N] tensor of object IDs
                - manipulation_ids: [N] tensor of manipulation type IDs
                - trajectory_lengths: [N] tensor of trajectory lengths
                - active_start_frames: [N] tensor of active data start frames
                - active_end_frames: [N] tensor of active data end frames
                - frame_offsets: [N] tensor of frame offsets when using active loading
                - fps_values: [N] tensor of frame rates in Hz
                - time_offsets: [N] tensor of time offsets in seconds
        """
        if isinstance(indices, list):
            indices = torch.tensor(indices, dtype=torch.long)
        
        # Check if any trajectory metadata needs to be loaded
        lengths = self.trajectory_lengths[indices]
        unloaded_mask = lengths == -1
        
        if unloaded_mask.any():
            # Load trajectories that haven't been loaded yet
            unloaded_indices = indices[unloaded_mask]
            for idx in unloaded_indices:
                idx_int = idx.item()
                traj_path = self.trajectory_paths[idx_int]
                data = self._load_trajectory_cached(str(traj_path))
                
                # Process to get accurate metadata with active loading
                processed = self._process_trajectory(data)
                self.trajectory_lengths[idx_int] = processed['sequence_length']
                self.frame_offsets[idx_int] = processed['frame_offset']
                self.fps_values[idx_int] = processed['fps']
                self.time_offsets[idx_int] = processed['time_offset']
                self.active_start_frames[idx_int] = processed['active_start_frame']
                self.active_end_frames[idx_int] = processed['active_end_frame']
        
        return {
            'operator_ids': self.operator_ids[indices],
            'object_ids': self.object_ids[indices],
            'manipulation_ids': self.manipulation_ids[indices],
            'trajectory_lengths': self.trajectory_lengths[indices],
            'active_start_frames': self.active_start_frames[indices],
            'active_end_frames': self.active_end_frames[indices],
            'frame_offsets': self.frame_offsets[indices],
            'fps_values': self.fps_values[indices],
            'time_offsets': self.time_offsets[indices],
        }