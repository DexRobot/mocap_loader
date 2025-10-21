import functools
from pathlib import Path
from typing import Dict, List, Optional, Any

import numpy as np
import torch
from torch.utils.data import Dataset

from .adapters import LanceAdapter, ParquetAdapter


class HandTrajectoryDataset(Dataset):
    """PyTorch Dataset for MANO manipulation trajectories in Lance format.

    This dataset loads MANO hand motion capture trajectories from a Lance columnar
    dataset, providing a standard PyTorch interface for parallel data loading and
    seamless integration with training pipelines.

    Key features:
    - Metadata-based indexing: Reads all metadata in ~2ms, builds in-memory index
    - Selective column reading: 23x faster by excluding mesh_vertices
    - Advanced filtering: Supports filtering by operator, object, manipulation, rating, FPS, etc.
    - Row-based indexing: Direct integer indexing into Lance dataset rows
    """

    def __init__(
        self,
        lance_path: str,
        operators: Optional[List[str]] = None,
        objects: Optional[List[str]] = None,
        manipulation_types: Optional[List[str]] = None,
        min_rating: Optional[float] = None,
        min_frames: Optional[int] = None,
        max_sequence_length: int = 1024,
        load_active_only: bool = True,
        device: str = "cpu",
        cache_size: int = 8192,
        verbose: bool = True,
    ):
        """Initialize Lance trajectory dataset.

        Args:
            lance_path: Path to Lance dataset (e.g., "path/to/trajectories.lance")
            operators: List of operator IDs to include (e.g., ["s01", "s02"]). None = all
            objects: List of objects to include (e.g., ["cube1", "cylinder1"]). None = all
            manipulation_types: List of manipulation types (e.g., ["01", "02"]). None = all
            min_rating: Minimum trajectory rating (filters out low-quality data)
            min_frames: Minimum number of frames required
            max_sequence_length: Fixed output sequence length (truncate/pad). Default: 1024
            load_active_only: Load only active manipulation frames. Default: True
            device: PyTorch device for tensors ("cpu", "cuda", etc.)
            cache_size: Max trajectories to cache in memory. Default: 8192
            verbose: Print detailed initialization information
        """
        self.lance_path = Path(lance_path)
        self.operators = operators
        self.objects = objects
        self.manipulation_types = manipulation_types
        self.min_rating = min_rating
        self.min_frames = min_frames
        self.max_sequence_length = max_sequence_length
        self.load_active_only = load_active_only
        self.device = device
        self.cache_size = cache_size
        self.verbose = verbose

        if not self.lance_path.exists():
            raise FileNotFoundError(f"Dataset not found: {self.lance_path}")

        # Auto-detect format and select adapter
        if str(self.lance_path).endswith('.parquet'):
            self.adapter = ParquetAdapter()
            self.dataset = ParquetAdapter.open_dataset(str(self.lance_path))
        else:
            # Default to Lance format
            self.adapter = LanceAdapter()
            self.dataset = LanceAdapter.open_dataset(str(self.lance_path))

        # Discover trajectories from Lance metadata
        self.row_indices = []
        self.trajectory_info = []
        self._discover_trajectories()

        # Build metadata tensors for efficient batched access
        self._build_metadata_tensors()

        # Configure caching
        self._setup_cache()

        if verbose:
            print(f"HandTrajectoryDataset initialized:")
            print(f"  Lance path: {self.lance_path}")
            print(f"  Found {len(self.row_indices)} trajectories")
            print(f"  Device: {self.device}")
            print(f"  Cache size: {self.cache_size}")

    def _discover_trajectories(self):
        """Discover trajectories from metadata.

        Reads all trajectory_meta_data from dataset (~2ms for 79 rows)
        and builds in-memory index based on filtering criteria.
        """
        # Read all metadata (format-agnostic)
        if hasattr(self.dataset, 'to_table'):
            # Lance Dataset: has to_table() method
            metadata_table = self.dataset.to_table(columns=['trajectory_meta_data'])
            metadata_column = metadata_table.column('trajectory_meta_data')
        else:
            # Parquet Table: already is a table
            metadata_column = self.dataset.column('trajectory_meta_data')

        total_rows = len(metadata_column)

        if self.verbose:
            print(f"  Reading {total_rows} trajectory metadata from Lance...")

        # Build trajectory list with filtering
        for row_idx in range(total_rows):
            meta = metadata_column[row_idx].as_py()
            source = meta['mocap_raw_data_source']

            # Apply filtering criteria
            if self.operators and source['operator'] not in self.operators:
                continue
            if self.objects and source['object'] not in self.objects:
                continue
            if self.manipulation_types and source['gesture'] not in self.manipulation_types:
                continue
            if self.min_rating and meta.get('rating', 0) < self.min_rating:
                continue
            if self.min_frames and meta.get('total_frames', 0) < self.min_frames:
                continue

            # Create unique trajectory name
            trajectory_name = (
                f"{source['capMachine']}_{source['operator']}_"
                f"{source['object']}_{source['gesture']}_{source['sequence']}"
            )

            # Store metadata
            info = {
                'row_idx': row_idx,
                'operator': source['operator'],
                'object': source['object'],
                'manipulation_type': source['gesture'],
                'sequence_id': source['sequence'],
                'trajectory_name': trajectory_name,
                'fps': meta.get('data_fps', 100),
                'rating': meta.get('rating'),
                'total_frames': meta.get('total_frames'),
                'active_start_frame': meta.get('object_move_start_frame', 0),
                'active_end_frame': meta.get('object_move_end_frame', 0),
            }

            self.row_indices.append(row_idx)
            self.trajectory_info.append(info)

        if not self.row_indices:
            raise FileNotFoundError(
                f"No trajectories found in {self.lance_path} matching criteria:\n"
                f"  operators={self.operators}\n"
                f"  objects={self.objects}\n"
                f"  manipulation_types={self.manipulation_types}\n"
                f"  min_rating={self.min_rating}\n"
                f"  min_frames={self.min_frames}"
            )

        # Show distribution in verbose mode
        if self.verbose:
            print(f"  ✓ Discovered {len(self.row_indices)} trajectories")
            if len(self.trajectory_info) < 1000:
                manipulation_counts = {}
                for info in self.trajectory_info:
                    manip = info['manipulation_type']
                    manipulation_counts[manip] = manipulation_counts.get(manip, 0) + 1
                print(f"  Manipulation distribution: {manipulation_counts}")

    def _build_metadata_tensors(self):
        """Convert string metadata to tensor representation for efficient batched access."""
        num_trajs = len(self.trajectory_info)

        # Create mappings for string fields
        self.operator_to_id = {}
        self.object_to_id = {}
        self.manipulation_to_id = {}

        for info in self.trajectory_info:
            if info['operator'] not in self.operator_to_id:
                self.operator_to_id[info['operator']] = len(self.operator_to_id)
            if info['object'] not in self.object_to_id:
                self.object_to_id[info['object']] = len(self.object_to_id)
            if info['manipulation_type'] not in self.manipulation_to_id:
                self.manipulation_to_id[info['manipulation_type']] = len(self.manipulation_to_id)

        # Create reverse mappings
        self.id_to_operator = {v: k for k, v in self.operator_to_id.items()}
        self.id_to_object = {v: k for k, v in self.object_to_id.items()}
        self.id_to_manipulation = {v: k for k, v in self.manipulation_to_id.items()}

        # Initialize metadata tensors
        self.operator_ids = torch.zeros(num_trajs, dtype=torch.long)
        self.object_ids = torch.zeros(num_trajs, dtype=torch.long)
        self.manipulation_ids = torch.zeros(num_trajs, dtype=torch.long)
        self.trajectory_lengths = torch.full((num_trajs,), -1, dtype=torch.long)
        self.active_start_frames = torch.full((num_trajs,), -1, dtype=torch.long)
        self.active_end_frames = torch.full((num_trajs,), -1, dtype=torch.long)
        self.frame_offsets = torch.zeros(num_trajs, dtype=torch.long)
        self.fps_values = torch.full((num_trajs,), -1.0, dtype=torch.float32)
        self.time_offsets = torch.zeros(num_trajs, dtype=torch.float32)

        # Fill metadata tensors
        for idx, info in enumerate(self.trajectory_info):
            self.operator_ids[idx] = self.operator_to_id[info['operator']]
            self.object_ids[idx] = self.object_to_id[info['object']]
            self.manipulation_ids[idx] = self.manipulation_to_id[info['manipulation_type']]

        if self.verbose:
            print(f"  Metadata tensors built:")
            print(f"    - {len(self.operator_to_id)} unique operators")
            print(f"    - {len(self.object_to_id)} unique objects")
            print(f"    - {len(self.manipulation_to_id)} unique manipulation types")

    def _setup_cache(self):
        """Setup LRU cache for trajectory loading."""
        self._load_trajectory_cached = functools.lru_cache(maxsize=self.cache_size)(
            self._load_trajectory_uncached
        )

    def _load_trajectory_uncached(self, row_idx: int) -> Dict[str, Any]:
        """Load trajectory using LanceAdapter.

        Args:
            row_idx: Row index in the Lance dataset

        Returns:
            Dictionary with standardized trajectory data
        """
        return self.adapter.load(self.dataset, row_idx)

    def _process_trajectory(self, data: Dict[str, Any]) -> Dict[str, torch.Tensor]:
        """Process adapter output into final tensors with padding and active range slicing."""
        # Extract standardized fields
        mano_pose_flat = data['mano_pose']  # [T, 45]
        mano_shape = data['mano_shape']  # [10]
        mano_translation = data['mano_translation']  # [T, 3]
        mano_global_rotation = data['mano_global_rotation']  # [T, 3]
        object_pose = data['object_pose']  # [T, 6]
        timestamp = data['timestamp']  # [T]
        fps = data['fps']
        num_frames = data['num_frames']
        active_start = data['active_start_frame']
        active_end = data['active_end_frame']

        # Handle active range slicing
        frame_offset = 0
        time_offset = 0.0

        if self.load_active_only:
            start_frame = active_start
            end_frame = active_end + 1
            frame_offset = start_frame
            time_offset = timestamp[start_frame] if len(timestamp) > start_frame else 0.0

            mano_pose_flat = mano_pose_flat[start_frame:end_frame]
            mano_translation = mano_translation[start_frame:end_frame]
            mano_global_rotation = mano_global_rotation[start_frame:end_frame]
            object_pose = object_pose[start_frame:end_frame]

            num_frames = end_frame - start_frame

            if 'joints' in data:
                data['joints'] = data['joints'][start_frame:end_frame]
            if 'mesh_vertices' in data:
                data['mesh_vertices'] = data['mesh_vertices'][start_frame:end_frame]

        # Expand static shape to per-frame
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
        mano_rotations = mano_pose_tensor.reshape(-1, 15, 3)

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
            'active_end_frame': min(active_end - frame_offset, actual_length - 1) if self.load_active_only else active_end,
        }

        # Handle optional joints data
        if 'joints' in data:
            joints = data['joints']
            if num_frames > self.max_sequence_length:
                joints = joints[:self.max_sequence_length]
            elif num_frames < self.max_sequence_length:
                pad_length = self.max_sequence_length - num_frames
                joints = np.pad(joints, ((0, pad_length), (0, 0), (0, 0)), mode='constant')
            result['hand_joints'] = torch.from_numpy(joints).float()

        # Handle optional mesh_vertices data
        if 'mesh_vertices' in data:
            mesh_vertices = data['mesh_vertices']
            if num_frames > self.max_sequence_length:
                mesh_vertices = mesh_vertices[:self.max_sequence_length]
            elif num_frames < self.max_sequence_length:
                pad_length = self.max_sequence_length - num_frames
                mesh_vertices = np.pad(mesh_vertices, ((0, pad_length), (0, 0), (0, 0)), mode='constant')
            result['mesh_vertices'] = torch.from_numpy(mesh_vertices).float()

        # Move to device
        if self.device != "cpu":
            result = {k: v.to(self.device) if isinstance(v, torch.Tensor) else v
                     for k, v in result.items()}

        return result

    def __len__(self) -> int:
        """Return number of trajectories."""
        return len(self.row_indices)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        """Get a trajectory by index."""
        row_idx = self.row_indices[idx]
        traj_info = self.trajectory_info[idx]

        # Load trajectory (cached)
        data = self._load_trajectory_cached(row_idx)

        # Process into tensors
        processed = self._process_trajectory(data)

        # Update trajectory length (lazy loading)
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
            'row_idx': row_idx,
            'rating': traj_info.get('rating'),
        }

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

    def get_trajectory_info(self, idx: int) -> Dict[str, Any]:
        """Get metadata for a specific trajectory."""
        return self.trajectory_info[idx].copy()

    def get_manipulation_distribution(self) -> Dict[str, int]:
        """Get distribution of trajectories across manipulation types."""
        manipulation_counts = {}
        for info in self.trajectory_info:
            manip = info['manipulation_type']
            manipulation_counts[manip] = manipulation_counts.get(manip, 0) + 1
        return manipulation_counts

    def filter_by_manipulation(self, manipulation_type: str) -> List[int]:
        """Get indices of all trajectories with a specific manipulation type."""
        return [idx for idx, info in enumerate(self.trajectory_info)
                if info['manipulation_type'] == manipulation_type]

    def filter_by_rating(self, min_rating: float) -> List[int]:
        """Get indices of trajectories with rating >= min_rating."""
        return [idx for idx, info in enumerate(self.trajectory_info)
                if info.get('rating', 0) >= min_rating]

    def filter_by_fps(self, target_fps: float) -> List[int]:
        """Get indices of trajectories with specific FPS."""
        return [idx for idx, info in enumerate(self.trajectory_info)
                if info['fps'] == target_fps]

    def get_statistics(self) -> Dict[str, Any]:
        """Get dataset statistics."""
        ratings = [info.get('rating', 0) for info in self.trajectory_info if info.get('rating')]
        frames = [info.get('total_frames', 0) for info in self.trajectory_info if info.get('total_frames')]

        return {
            'total_trajectories': len(self),
            'avg_rating': np.mean(ratings) if ratings else None,
            'min_rating': np.min(ratings) if ratings else None,
            'max_rating': np.max(ratings) if ratings else None,
            'avg_frames': np.mean(frames) if frames else None,
            'operators': list(self.operator_to_id.keys()),
            'objects': list(self.object_to_id.keys()),
            'manipulation_types': list(self.manipulation_to_id.keys()),
        }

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
                row_idx = self.row_indices[idx_int]
                data = self._load_trajectory_cached(row_idx)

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
