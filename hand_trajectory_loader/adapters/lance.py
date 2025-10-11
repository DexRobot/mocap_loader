from pathlib import Path
from typing import Dict, Any, Optional

import lance
import numpy as np

from .base import DataAdapter


class LanceAdapter(DataAdapter):
    """Adapter for Lance format datasets.

    Lance datasets contain multiple trajectories stored in columnar format.

    IMPORTANT: Virtual Path Convention
    -----------------------------------
    Unlike NPY format where each trajectory is a separate file, Lance stores ALL
    trajectories in a SINGLE dataset. Therefore, we need both the dataset path AND
    a row index to locate a specific trajectory.

    To maintain compatibility with HandTrajectoryDataset's design (which expects
    each trajectory to have a unique string path), we use a virtual path convention:

        "dataset_path#row_idx"

    Examples:
        "trajectories.lance#0"  → Dataset at trajectories.lance, row 0
        "trajectories.lance#5"  → Dataset at trajectories.lance, row 5

    Note: This is NOT a real file path! The '#' is a separator that encodes both:
        1. Dataset path (before #)
        2. Row index (after #)

    Why this design?
    ----------------
    - NPY format: 1 file = 1 trajectory → file path directly identifies trajectory
    - Lance format: 1 dataset = N trajectories → need (path + row index)

    This virtual path approach minimizes changes to existing code while supporting
    Lance's multi-trajectory datasets.

    Performance Note:
    -----------------
    This adapter uses selective column reading and excludes mesh_vertices by default
    for 23x faster loading. Only essential trajectory data is loaded.
    """

    def load(self, path: str, raw_data: Optional[Dict] = None) -> Dict[str, Any]:
        """Load Lance format trajectory.

        Args:
            path: Path to Lance dataset with virtual row index syntax.
                  Format: "dataset_path#row_idx" or just "dataset_path" (defaults to row 0)
                  Examples:
                    - "trajectories.lance#5"  → Load row 5 from trajectories.lance
                    - "trajectories.lance"    → Load row 0 (default)
            raw_data: Not used for Lance format (always loads from dataset)

        Returns:
            Dictionary with standardized trajectory data matching the base adapter interface

        Note:
            The '#' separator is part of our virtual path convention. It's not a real
            file system path - we use it to encode both dataset location and row index
            in a single string to maintain compatibility with HandTrajectoryDataset.
        """
        # Parse virtual path to extract dataset path and row index
        # Virtual path format: "dataset_path#row_idx"
        # This is NOT a file path - '#' is our chosen separator
        if '#' in path:
            dataset_path, row_idx_str = path.rsplit('#', 1)
            row_idx = int(row_idx_str)
        else:
            dataset_path = path
            row_idx = 0  # Default to first row if no index specified

        # Open Lance dataset
        dataset = lance.dataset(dataset_path)

        # Read specific row without mesh_vertices (23x performance boost)
        # Following docs/lance_selective_reading.md guidelines
        table = dataset.to_table(
            columns=[
                'trajectory_meta_data',
                'sequence_info.timestamp',
                'sequence_info.hand_joint.position',
                'sequence_info.hand_joint.rotation',
                'sequence_info.hand_joint.finger_pose',
                'sequence_info.object_info.position',
                'sequence_info.object_info.euler_angle',
                'sequence_info.mano_model_output.joints',
                # Note: NOT including mesh_vertices for performance
            ],
            offset=row_idx,
            limit=1
        )

        # Convert to dict
        data_dict = table.to_pydict()

        # Extract metadata
        meta = data_dict['trajectory_meta_data'][0]

        # Extract FPS
        fps = meta.get('data_fps', 100.0)

        # Extract hand joint data (Lance flattens nested columns)
        mano_pose = np.array(data_dict['sequence_info.hand_joint.finger_pose'][0])  # [T, 45]
        mano_translation = np.array(data_dict['sequence_info.hand_joint.position'][0])  # [T, 3]
        mano_global_rotation = np.array(data_dict['sequence_info.hand_joint.rotation'][0])  # [T, 3]

        # Extract shape from metadata (static)
        mano_shape = np.array(meta.get('mano_hand_shape', np.zeros(10)))

        # Extract object pose
        obj_position = np.array(data_dict['sequence_info.object_info.position'][0])  # [T, 3]
        obj_euler = np.array(data_dict['sequence_info.object_info.euler_angle'][0])  # [T, 3]
        object_pose = np.concatenate([obj_position, obj_euler], axis=-1)  # [T, 6]

        # Extract timestamps
        timestamp_raw = data_dict['sequence_info.timestamp'][0]
        if timestamp_raw and len(timestamp_raw) > 0:
            # Convert timestamps to float (seconds from start)
            timestamp = np.arange(len(timestamp_raw)) / fps
        else:
            # Generate dummy timestamps
            num_frames = mano_pose.shape[0]
            timestamp = np.arange(num_frames) / fps

        # Extract active frame range
        active_start_frame = meta.get('object_move_start_frame', 0)
        active_end_frame = meta.get('object_move_end_frame', mano_pose.shape[0] - 1)

        result = {
            'mano_pose': mano_pose,
            'mano_shape': mano_shape,
            'mano_translation': mano_translation,
            'mano_global_rotation': mano_global_rotation,
            'object_pose': object_pose,
            'timestamp': timestamp,
            'fps': fps,
            'num_frames': mano_pose.shape[0],
            'active_start_frame': active_start_frame,
            'active_end_frame': active_end_frame,
        }

        # Add joints if available
        joints_raw = data_dict.get('sequence_info.mano_model_output.joints', [None])[0]
        if joints_raw is not None and len(joints_raw) > 0:
            joints = np.array(joints_raw)
            if joints.ndim == 2:  # [T, 63] → reshape to [T, 21, 3]
                joints = joints.reshape(-1, 21, 3)
            result['joints'] = joints

        return result

    @staticmethod
    def can_handle(path: str, data: Optional[Dict] = None) -> bool:
        """Check if path is Lance format (with or without virtual row index).

        Args:
            path: File path, possibly in virtual path format "dataset.lance#row_idx"
            data: Not used for Lance format

        Returns:
            True if path points to a Lance dataset

        Note:
            We strip the '#row_idx' suffix before checking, since it's part of our
            virtual path convention and not a real file system path component.
        """
        # Remove virtual row index if present (after the '#' separator)
        # Example: "trajectories.lance#5" → "trajectories.lance"
        if '#' in path:
            path = path.rsplit('#', 1)[0]

        # Check if the base path is a Lance dataset
        return path.endswith('.lance') or Path(path).name.endswith('.lance')
