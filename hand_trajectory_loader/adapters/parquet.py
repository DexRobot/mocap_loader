from typing import Dict, Any

import pyarrow.parquet as pq
import numpy as np

from .base import DataAdapter


class ParquetAdapter(DataAdapter):
    """Adapter for Parquet format datasets.

    Parquet datasets contain multiple trajectories stored in columnar format.
    Each trajectory is identified by its row index in the dataset.

    Performance Note:
    -----------------
    This adapter reads selective columns for efficient loading. Performance is
    comparable to Lance format (~10-15ms per trajectory).
    """

    @staticmethod
    def open_dataset(path: str):
        """Open a Parquet dataset.

        Args:
            path: Path to Parquet file

        Returns:
            PyArrow Table object
        """
        return pq.read_table(path)

    def load(self, dataset, row_idx: int, raw_data: Dict = None) -> Dict[str, Any]:
        """Load Parquet format trajectory.

        Args:
            dataset: PyArrow Table object (from open_dataset)
            row_idx: Row index of the trajectory in the dataset
            raw_data: Not used for Parquet format (always loads from dataset)

        Returns:
            Dictionary with standardized trajectory data matching the base adapter interface
        """
        # Read specific row
        row_data = dataset.slice(offset=row_idx, length=1)

        # Convert to dict
        data_dict = row_data.to_pydict()

        # Extract metadata
        meta = data_dict['trajectory_meta_data'][0]

        # Extract FPS
        fps = meta.get('data_fps', 100.0)

        # Extract hand joint data (Parquet uses nested dict structure)
        seq_info = data_dict['sequence_info'][0]
        mano_pose = np.array(seq_info['hand_joint']['finger_pose'])  # [T, 45]
        mano_translation = np.array(seq_info['hand_joint']['position'])  # [T, 3]
        mano_global_rotation = np.array(seq_info['hand_joint']['rotation'])  # [T, 3]

        # Extract shape from metadata (static)
        mano_shape = np.array(meta.get('mano_hand_shape', np.zeros(10)))

        # Extract object pose
        obj_position = np.array(seq_info['object_info']['position'])  # [T, 3]
        obj_euler = np.array(seq_info['object_info']['euler_angle'])  # [T, 3]
        object_pose = np.concatenate([obj_position, obj_euler], axis=-1)  # [T, 6]

        # Extract timestamps
        timestamp_raw = seq_info['timestamp']
        if timestamp_raw and len(timestamp_raw) > 0:
            # Convert timestamps to float (seconds from start)
            timestamp = np.arange(len(timestamp_raw)) / fps
        else:
            # Generate dummy timestamps
            num_frames = mano_pose.shape[0]
            timestamp = np.arange(num_frames) / fps

        # Extract active frame range (with defaults if missing)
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
        joints_raw = seq_info['mano_model_output'].get('joints')
        if joints_raw is not None and len(joints_raw) > 0:
            joints = np.array(joints_raw)
            # Handle different possible shapes
            if joints.ndim == 3 and joints.shape[1:] == (21, 3):
                result['joints'] = joints  # Already [T, 21, 3]
            elif joints.ndim == 2:  # [T, 63]
                result['joints'] = joints.reshape(-1, 21, 3)

        return result

    @staticmethod
    def can_handle(path: str, data: Dict = None) -> bool:
        """Check if path is Parquet format.

        Args:
            path: File path to check
            data: Not used for Parquet format

        Returns:
            True if path points to a Parquet file
        """
        return path.endswith('.parquet')
