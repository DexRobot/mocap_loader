import numpy as np
import torch
from scipy.spatial.transform import Rotation as R
from typing import Union, Optional


def axis_angle_to_quaternion(axis_angle: Union[np.ndarray, torch.Tensor]) -> Union[np.ndarray, torch.Tensor]:
    """Convert axis-angle representation to quaternions.
    
    Args:
        axis_angle: (..., 3) axis-angle in radians
        
    Returns:
        quat: (..., 4) quaternions (x, y, z, w)
    """
    if isinstance(axis_angle, torch.Tensor):
        # Convert to numpy for scipy
        device = axis_angle.device
        axis_angle_np = axis_angle.cpu().numpy()
        
        # Use scipy to convert
        rotation = R.from_rotvec(axis_angle_np.reshape(-1, 3))
        quat_np = rotation.as_quat()  # Returns [x, y, z, w]
        
        # Reshape and convert back
        original_shape = axis_angle.shape[:-1]
        quat_np = quat_np.reshape(*original_shape, 4)
        quat = torch.from_numpy(quat_np).float().to(device)
        
        return quat
    else:
        # NumPy array
        original_shape = axis_angle.shape[:-1]
        rotation = R.from_rotvec(axis_angle.reshape(-1, 3))
        quat_np = rotation.as_quat()
        return quat_np.reshape(*original_shape, 4)


def euler_to_quaternion(euler: Union[np.ndarray, torch.Tensor], 
                        convention: str = "xyz") -> Union[np.ndarray, torch.Tensor]:
    """Convert Euler angles to quaternions.
    
    Args:
        euler: (..., 3) Euler angles in radians
        convention: Rotation convention (e.g., "xyz", "zyx")
        
    Returns:
        quat: (..., 4) quaternions (x, y, z, w)
    """
    if isinstance(euler, torch.Tensor):
        # Convert to numpy for scipy
        device = euler.device
        euler_np = euler.cpu().numpy()
        
        # Use scipy to convert
        rotation = R.from_euler(convention, euler_np.reshape(-1, 3))
        quat_np = rotation.as_quat()
        
        # Reshape and convert back
        original_shape = euler.shape[:-1]
        quat_np = quat_np.reshape(*original_shape, 4)
        quat = torch.from_numpy(quat_np).float().to(device)
        
        return quat
    else:
        # NumPy array
        original_shape = euler.shape[:-1]
        rotation = R.from_euler(convention, euler.reshape(-1, 3))
        quat_np = rotation.as_quat()
        return quat_np.reshape(*original_shape, 4)


def quaternion_multiply(q1: torch.Tensor, q2: torch.Tensor) -> torch.Tensor:
    """Multiply two quaternions.
    
    Args:
        q1: (..., 4) first quaternion (x, y, z, w)
        q2: (..., 4) second quaternion (x, y, z, w)
        
    Returns:
        result: (..., 4) quaternion product q1 * q2
    """
    x1, y1, z1, w1 = q1[..., 0], q1[..., 1], q1[..., 2], q1[..., 3]
    x2, y2, z2, w2 = q2[..., 0], q2[..., 1], q2[..., 2], q2[..., 3]
    
    w = w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2
    x = w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2
    y = w1 * y2 + y1 * w2 + z1 * x2 - x1 * z2
    z = w1 * z2 + z1 * w2 + x1 * y2 - y1 * x2
    
    return torch.stack([x, y, z, w], dim=-1)


def axis_angle_to_euler_vectorized(axis_angles: np.ndarray, 
                                   convention: str = "xyz") -> np.ndarray:
    """Vectorized conversion of axis-angle to Euler angles.
    
    Args:
        axis_angles: (N, 3) array of axis-angle vectors
        convention: Euler angle convention
        
    Returns:
        euler_angles: (N, 3) array of Euler angles
    """
    angles = np.linalg.norm(axis_angles, axis=1)
    near_zero = angles < 1e-6
    result = np.zeros_like(axis_angles)
    
    if np.any(~near_zero):
        valid_mask = ~near_zero
        valid_axis_angles = axis_angles[valid_mask]
        
        # Use scipy for conversion
        rotation = R.from_rotvec(valid_axis_angles)
        euler = rotation.as_euler(convention)
        result[valid_mask] = euler
    
    return result


def axis_angle_to_single_axis_vectorized(axis_angles: np.ndarray, 
                                         axis: str = "x") -> np.ndarray:
    """Project axis-angle rotations onto a single axis (vectorized).
    
    Args:
        axis_angles: (N, 3) array of axis-angle vectors
        axis: "x", "y", or "z" - which axis to project onto
        
    Returns:
        projections: (N,) array of projected angles
    """
    angles = np.linalg.norm(axis_angles, axis=1)
    near_zero = angles < 1e-6
    result = np.zeros(len(axis_angles))
    
    if np.any(~near_zero):
        valid_mask = ~near_zero
        valid_axis_angles = axis_angles[valid_mask]
        valid_angles = angles[valid_mask]
        
        # Normalize axes
        valid_axes = valid_axis_angles / valid_angles[:, None]
        
        # Project onto specified axis
        axis_map = {"x": 0, "y": 1, "z": 2}
        if axis not in axis_map:
            raise ValueError(f"Invalid axis: {axis}")
        
        projections = valid_axes[:, axis_map[axis]]
        result[valid_mask] = valid_angles * projections
    
    return result


def mano_pose_to_joint_angles(pose_params: np.ndarray) -> np.ndarray:
    """Convert MANO 45D pose to 20 DOF URDF joint angles.
    
    This function performs the same conversion as the original implementation,
    mapping MANO pose parameters to robot hand joint angles.
    
    Args:
        pose_params: (N, 45) or (N, 48) MANO pose parameters
        
    Returns:
        joint_angles: (N, 20) joint angles in radians for URDF
    """
    num_frames = pose_params.shape[0]
    joint_angles = np.zeros((num_frames, 20))
    
    # Convert MCP joints to Euler angles
    thumb_mcp_all = axis_angle_to_euler_vectorized(pose_params[:, 0:3], "zyx")
    idx_mcp_all = axis_angle_to_euler_vectorized(pose_params[:, 9:12], "xyz")
    mid_mcp_all = axis_angle_to_euler_vectorized(pose_params[:, 18:21], "xyz")
    ring_mcp_all = axis_angle_to_euler_vectorized(pose_params[:, 27:30], "xyz")
    pinky_mcp_all = axis_angle_to_euler_vectorized(pose_params[:, 36:39], "xyz")
    
    # Single-axis projections for other joints
    thumb_y1 = axis_angle_to_single_axis_vectorized(pose_params[:, 3:6], axis="y")
    thumb_y2 = axis_angle_to_single_axis_vectorized(pose_params[:, 6:9], axis="y")
    
    idx_z1 = axis_angle_to_single_axis_vectorized(pose_params[:, 12:15], axis="z")
    idx_z2 = axis_angle_to_single_axis_vectorized(pose_params[:, 15:18], axis="z")
    
    mid_z1 = axis_angle_to_single_axis_vectorized(pose_params[:, 21:24], axis="z")
    mid_z2 = axis_angle_to_single_axis_vectorized(pose_params[:, 24:27], axis="z")
    
    ring_z1 = axis_angle_to_single_axis_vectorized(pose_params[:, 30:33], axis="z")
    ring_z2 = axis_angle_to_single_axis_vectorized(pose_params[:, 33:36], axis="z")
    
    pinky_z1 = axis_angle_to_single_axis_vectorized(pose_params[:, 39:42], axis="z")
    pinky_z2 = axis_angle_to_single_axis_vectorized(pose_params[:, 42:45], axis="z")
    
    # Assign joint angles (matching original implementation)
    # Thumb (joints 16-19)
    joint_angles[:, 16] = thumb_mcp_all[:, 2]  # thumb1x
    joint_angles[:, 17] = thumb_mcp_all[:, 1]  # thumb1z
    joint_angles[:, 18] = -thumb_y1            # thumb2
    joint_angles[:, 19] = -thumb_y2            # thumb3
    
    # Index finger (joints 0-3)
    joint_angles[:, 0] = idx_mcp_all[:, 1]     # index1y
    joint_angles[:, 1] = idx_mcp_all[:, 2]     # index1z
    joint_angles[:, 2] = idx_z1                # index2
    joint_angles[:, 3] = idx_z2                # index3
    
    # Middle finger (joints 4-7)
    joint_angles[:, 4] = mid_mcp_all[:, 1]     # middle1y
    joint_angles[:, 5] = mid_mcp_all[:, 2]     # middle1z
    joint_angles[:, 6] = mid_z1                # middle2
    joint_angles[:, 7] = mid_z2                # middle3
    
    # Pinky finger (joints 8-11)
    joint_angles[:, 8] = pinky_mcp_all[:, 1]   # pinky1y
    joint_angles[:, 9] = pinky_mcp_all[:, 2]   # pinky1z
    joint_angles[:, 10] = pinky_z1             # pinky2
    joint_angles[:, 11] = pinky_z2             # pinky3
    
    # Ring finger (joints 12-15)
    joint_angles[:, 12] = ring_mcp_all[:, 1]   # ring1y
    joint_angles[:, 13] = ring_mcp_all[:, 2]   # ring1z
    joint_angles[:, 14] = ring_z1              # ring2
    joint_angles[:, 15] = ring_z2              # ring3
    
    return joint_angles


def apply_hand_rotation_offset(orientations: torch.Tensor) -> torch.Tensor:
    """Apply -90 degree rotation around x-axis to hand orientations.
    
    This matches the original implementation's coordinate system adjustment.
    
    Args:
        orientations: (..., 4) quaternions (x, y, z, w)
        
    Returns:
        rotated_orientations: (..., 4) adjusted quaternions
    """
    # Create rotation quaternion for -90 degrees around x-axis
    angle = -np.pi / 2
    x_rotation_quat = torch.tensor(
        [np.sin(angle/2), 0, 0, np.cos(angle/2)], 
        device=orientations.device
    ).float()
    
    # Expand to match batch dimensions
    x_rotation_quat = x_rotation_quat.expand_as(orientations)
    
    # Apply rotation
    return quaternion_multiply(orientations, x_rotation_quat)