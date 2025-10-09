from datetime import datetime
from typing import Dict, Any, Optional, Tuple

import numpy as np

from .base import DataAdapter


class OldNPYAdapter(DataAdapter):
    """Adapter for old NPY structure with raw_hand_data format."""

    def load(self, path: str, raw_data: Optional[Dict] = None) -> Dict[str, Any]:
        """Load old NPY format trajectory."""
        if raw_data is None:
            raw_data = np.load(path, allow_pickle=True).item()

        # Parse timestamps and calculate FPS
        timestamps_seconds, fps = self._parse_timestamps(raw_data["timestamp"])

        # Extract MANO parameters
        mano_pose = raw_data['raw_hand_data']['pose']  # [T, 45] or [T, 48]
        mano_translation = raw_data['raw_hand_data']['global_translation']  # [T, 3]
        mano_global_rotation = raw_data['raw_hand_data']['global_rotation']  # [T, 3]

        # Handle shape parameters (might be static or per-frame)
        if 'shape' in raw_data['raw_hand_data']:
            mano_shape = raw_data['raw_hand_data']['shape']
        else:
            mano_shape = np.zeros(10)  # Default shape

        # Object pose
        object_pose = raw_data['obj_pose']  # [T, 6]

        # Determine active frame range
        has_active_info = ("useful_data_start_frame" in raw_data and "terminal_frame" in raw_data)
        if has_active_info:
            active_start_frame = raw_data['useful_data_start_frame']
            active_end_frame = raw_data['terminal_frame']
        else:
            active_start_frame = 0
            active_end_frame = mano_pose.shape[0] - 1

        result = {
            'mano_pose': mano_pose,
            'mano_shape': mano_shape,
            'mano_translation': mano_translation,
            'mano_global_rotation': mano_global_rotation,
            'object_pose': object_pose,
            'timestamp': timestamps_seconds,
            'fps': fps,
            'num_frames': mano_pose.shape[0],
            'active_start_frame': active_start_frame,
            'active_end_frame': active_end_frame,
        }

        # Add optional data
        if 'verts' in raw_data:
            result['verts'] = raw_data['verts']
        if 'joints' in raw_data:
            result['joints'] = raw_data['joints']

        return result

    @staticmethod
    def can_handle(path: str, data: Optional[Dict] = None) -> bool:
        """Check if data follows old NPY structure."""
        if data is None:
            return False
        return 'raw_hand_data' in data and 'verts' in data

    @staticmethod
    def _parse_timestamps(timestamps_str: np.ndarray) -> Tuple[np.ndarray, float]:
        """Parse datetime timestamps and calculate FPS.

        Args:
            timestamps_str: Array of timestamp strings in 'YYYY-MM-DD HH:MM:SS.fff' format

        Returns:
            Tuple of (timestamps_seconds, fps)
        """
        timestamps_dt = [datetime.strptime(str(ts), '%Y-%m-%d %H:%M:%S.%f') for ts in timestamps_str]

        start_time = timestamps_dt[0]
        timestamps_seconds = np.array([(t - start_time).total_seconds() for t in timestamps_dt])

        if len(timestamps_seconds) > 1:
            diffs = np.diff(timestamps_seconds)
            mean_dt = diffs.mean()
            fps = 1.0 / mean_dt if mean_dt > 0 else 100.0
        else:
            fps = 100.0

        return timestamps_seconds, fps
