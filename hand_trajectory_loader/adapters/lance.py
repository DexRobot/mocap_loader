from typing import Dict, Any

import lance
import numpy as np

from .base import DataAdapter


class LanceAdapter(DataAdapter):
    """Adapter for Lance format datasets.

    Lance datasets contain multiple trajectories stored in columnar format.
    Each trajectory is identified by its row index in the dataset.

    Performance Note:
    -----------------
    This adapter uses selective column reading and excludes mesh_vertices by default
    for 23x faster loading. Only essential trajectory data is loaded.
    """

    @staticmethod
    def open_dataset(path: str):
        """Open a Lance dataset.

        Args:
            path: Path to Lance dataset file

        Returns:
            Lance dataset object
        """
        return lance.dataset(path)

    def load(self, dataset, row_idx: int, raw_data: Dict = None) -> Dict[str, Any]:
        """Load Lance format trajectory.

        Args:
            dataset: Lance dataset object (from open_dataset)
            row_idx: Row index of the trajectory in the dataset
            raw_data: Not used for Lance format (always loads from dataset)

        Returns:
            Dictionary with standardized trajectory data matching the base adapter interface
        """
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
    def can_handle(path: str, data: Dict = None) -> bool:
        """Check if path is Lance format.

        Args:
            path: File path to check
            data: Not used for Lance format

        Returns:
            True if path points to a Lance dataset
        """
        return path.endswith('.lance')
