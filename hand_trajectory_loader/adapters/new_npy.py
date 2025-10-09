from typing import Dict, Any, Optional

import numpy as np

from .base import DataAdapter


class NewNPYAdapter(DataAdapter):
    """Adapter for new NPY structure with trajectory_meta_data format."""

    def load(self, path: str, raw_data: Optional[Dict] = None) -> Dict[str, Any]:
        """Load new NPY format trajectory."""
        if raw_data is None:
            raw_data = np.load(path, allow_pickle=True).item()

        meta = raw_data['trajectory_meta_data']
        seq = raw_data['sequence_info']

        # Extract FPS
        fps = meta.get('data_fps', 100.0)

        # Extract MANO parameters from sequence_info.hand_joint
        hand_joint = seq['hand_joint']
        mano_pose = np.array(hand_joint['finger_pose'])  # [T, 45]
        mano_translation = np.array(hand_joint['position'])  # [T, 3]
        mano_global_rotation = np.array(hand_joint['rotation'])  # [T, 3]

        # Extract shape from metadata (static)
        mano_shape = np.array(meta.get('mano_hand_shape', np.zeros(10)))

        # Extract object pose from sequence_info.object_info
        obj_info = seq['object_info']
        obj_position = np.array(obj_info['position'])  # [T, 3]
        obj_euler = np.array(obj_info['euler_angle'])  # [T, 3]
        object_pose = np.concatenate([obj_position, obj_euler], axis=-1)  # [T, 6]

        # Extract timestamps
        timestamp = np.array(seq.get('timestamp', []))
        if len(timestamp) == 0:
            # Generate dummy timestamps based on FPS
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

        # Add optional mano model output
        if 'mano_model_output' in seq and seq['mano_model_output']:
            mano_output = seq['mano_model_output']
            if 'mesh_vertices' in mano_output and mano_output['mesh_vertices']:
                verts = np.array(mano_output['mesh_vertices'])
                if verts.ndim == 2:  # [T, 2334] → reshape to [T, 778, 3]
                    verts = verts.reshape(-1, 778, 3)
                result['verts'] = verts

            if 'joints' in mano_output and mano_output['joints']:
                joints = np.array(mano_output['joints'])
                if joints.ndim == 2:  # [T, 63] → reshape to [T, 21, 3]
                    joints = joints.reshape(-1, 21, 3)
                result['joints'] = joints

        return result

    @staticmethod
    def can_handle(path: str, data: Optional[Dict] = None) -> bool:
        """Check if data follows new NPY structure."""
        if data is None:
            return False
        return 'trajectory_meta_data' in data and 'sequence_info' in data
