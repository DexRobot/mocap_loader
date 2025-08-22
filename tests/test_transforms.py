import pytest
import numpy as np
import torch
from scipy.spatial.transform import Rotation as R

from hand_trajectory_loader.transforms import (
    axis_angle_to_quaternion,
    euler_to_quaternion,
    quaternion_multiply,
    axis_angle_to_euler_vectorized,
    axis_angle_to_single_axis_vectorized,
    mano_pose_to_joint_angles,
    apply_hand_rotation_offset,
)


def test_axis_angle_to_quaternion():
    """Test axis-angle to quaternion conversion."""
    # Test with numpy
    axis_angle_np = np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1]]) * np.pi / 2
    quat_np = axis_angle_to_quaternion(axis_angle_np)
    
    assert quat_np.shape == (3, 4)
    
    # Verify with scipy
    rotation = R.from_rotvec(axis_angle_np)
    expected = rotation.as_quat()
    np.testing.assert_allclose(quat_np, expected, rtol=1e-5)
    
    # Test with torch
    axis_angle_torch = torch.from_numpy(axis_angle_np).float()
    quat_torch = axis_angle_to_quaternion(axis_angle_torch)
    
    assert quat_torch.shape == (3, 4)
    assert isinstance(quat_torch, torch.Tensor)
    np.testing.assert_allclose(quat_torch.numpy(), expected, rtol=1e-5)
    
    # Test with CUDA if available
    if torch.cuda.is_available():
        axis_angle_cuda = axis_angle_torch.cuda()
        quat_cuda = axis_angle_to_quaternion(axis_angle_cuda)
        assert quat_cuda.is_cuda
        np.testing.assert_allclose(quat_cuda.cpu().numpy(), expected, rtol=1e-5)


def test_euler_to_quaternion():
    """Test Euler angles to quaternion conversion."""
    # Test different conventions
    euler_angles = np.array([[np.pi/4, np.pi/3, np.pi/6]])
    
    # XYZ convention
    quat_xyz = euler_to_quaternion(euler_angles, "xyz")
    assert quat_xyz.shape == (1, 4)
    
    # ZYX convention
    quat_zyx = euler_to_quaternion(euler_angles, "zyx")
    assert quat_zyx.shape == (1, 4)
    
    # Should be different for different conventions
    assert not np.allclose(quat_xyz, quat_zyx)
    
    # Test with torch
    euler_torch = torch.from_numpy(euler_angles).float()
    quat_torch = euler_to_quaternion(euler_torch, "xyz")
    assert isinstance(quat_torch, torch.Tensor)


def test_quaternion_multiply():
    """Test quaternion multiplication."""
    # Identity quaternion
    q_identity = torch.tensor([[0, 0, 0, 1]]).float()
    
    # 90-degree rotation around z-axis
    q_z90 = torch.tensor([[0, 0, np.sin(np.pi/4), np.cos(np.pi/4)]]).float()
    
    # Multiply with identity
    result = quaternion_multiply(q_z90, q_identity)
    torch.testing.assert_close(result, q_z90, rtol=1e-5, atol=1e-5)
    
    # Multiply with itself (180-degree rotation)
    result = quaternion_multiply(q_z90, q_z90)
    expected = torch.tensor([[0, 0, np.sin(np.pi/2), np.cos(np.pi/2)]]).float()
    torch.testing.assert_close(result, expected, rtol=1e-5, atol=1e-5)
    
    # Test batch multiplication
    q1 = torch.randn(10, 4)
    q2 = torch.randn(10, 4)
    result = quaternion_multiply(q1, q2)
    assert result.shape == (10, 4)


def test_axis_angle_to_euler_vectorized():
    """Test vectorized axis-angle to Euler conversion."""
    # Test multiple rotations
    axis_angles = np.array([
        [1, 0, 0],
        [0, 1, 0],
        [0, 0, 1],
        [1, 1, 0],
        [0, 0, 0],  # Zero rotation
    ]) * np.pi / 4
    
    euler = axis_angle_to_euler_vectorized(axis_angles, "xyz")
    assert euler.shape == (5, 3)
    
    # Zero rotation should give zero Euler angles
    np.testing.assert_allclose(euler[4], [0, 0, 0], atol=1e-6)
    
    # Test with single rotation
    single = np.array([[1, 0, 0]]) * np.pi / 2
    euler_single = axis_angle_to_euler_vectorized(single, "xyz")
    assert euler_single.shape == (1, 3)


def test_axis_angle_to_single_axis_vectorized():
    """Test vectorized single-axis projection."""
    # Rotations around different axes
    axis_angles = np.array([
        [1, 0, 0],  # Pure x rotation
        [0, 1, 0],  # Pure y rotation
        [0, 0, 1],  # Pure z rotation
        [1, 1, 1],  # Mixed rotation
    ]) * np.pi / 3
    
    # Project onto x-axis
    x_proj = axis_angle_to_single_axis_vectorized(axis_angles, "x")
    assert x_proj.shape == (4,)
    assert abs(x_proj[0] - np.pi/3) < 1e-6  # Pure x rotation
    assert abs(x_proj[1]) < 1e-6  # No x component
    
    # Project onto y-axis
    y_proj = axis_angle_to_single_axis_vectorized(axis_angles, "y")
    assert abs(y_proj[1] - np.pi/3) < 1e-6  # Pure y rotation
    assert abs(y_proj[0]) < 1e-6  # No y component
    
    # Project onto z-axis
    z_proj = axis_angle_to_single_axis_vectorized(axis_angles, "z")
    assert abs(z_proj[2] - np.pi/3) < 1e-6  # Pure z rotation
    
    # Test invalid axis
    with pytest.raises(ValueError):
        axis_angle_to_single_axis_vectorized(axis_angles, "w")


def test_mano_pose_to_joint_angles():
    """Test MANO pose to joint angles conversion."""
    # Create mock MANO pose data
    num_frames = 10
    pose_params = np.random.randn(num_frames, 45) * 0.5  # Small rotations
    
    joint_angles = mano_pose_to_joint_angles(pose_params)
    
    # Check output shape
    assert joint_angles.shape == (num_frames, 20)
    
    # Test with 48D pose (with global rotation)
    pose_48d = np.random.randn(num_frames, 48) * 0.5
    joint_angles_48 = mano_pose_to_joint_angles(pose_48d)
    assert joint_angles_48.shape == (num_frames, 20)
    
    # Test single frame
    single_pose = np.random.randn(1, 45) * 0.5
    single_angles = mano_pose_to_joint_angles(single_pose)
    assert single_angles.shape == (1, 20)
    
    # Zero pose should give mostly zero joint angles
    zero_pose = np.zeros((1, 45))
    zero_angles = mano_pose_to_joint_angles(zero_pose)
    np.testing.assert_allclose(zero_angles, 0, atol=1e-6)


def test_apply_hand_rotation_offset():
    """Test hand rotation offset application."""
    # Create test quaternions
    orientations = torch.tensor([
        [0, 0, 0, 1],  # Identity
        [0, 0, np.sin(np.pi/4), np.cos(np.pi/4)],  # 90° around z
    ]).float()
    
    # Apply offset
    rotated = apply_hand_rotation_offset(orientations)
    assert rotated.shape == orientations.shape
    
    # Check that rotation is applied
    assert not torch.allclose(rotated, orientations)
    
    # Test batch processing
    batch_quats = torch.randn(100, 4)
    # Normalize quaternions
    batch_quats = batch_quats / torch.norm(batch_quats, dim=-1, keepdim=True)
    
    rotated_batch = apply_hand_rotation_offset(batch_quats)
    assert rotated_batch.shape == (100, 4)
    
    # Test CUDA if available
    if torch.cuda.is_available():
        cuda_quats = orientations.cuda()
        rotated_cuda = apply_hand_rotation_offset(cuda_quats)
        assert rotated_cuda.is_cuda
        torch.testing.assert_close(
            rotated_cuda.cpu(), 
            rotated, 
            rtol=1e-5, 
            atol=1e-5
        )


def test_conversion_consistency():
    """Test consistency between different conversions."""
    # Create test rotation
    axis_angle = np.array([[1, 1, 1]]) / np.sqrt(3) * np.pi / 3
    
    # Convert to quaternion directly
    quat_direct = axis_angle_to_quaternion(axis_angle)
    
    # Convert via Euler angles
    euler = axis_angle_to_euler_vectorized(axis_angle, "xyz")
    quat_via_euler = euler_to_quaternion(euler, "xyz")
    
    # Should be approximately the same
    np.testing.assert_allclose(quat_direct, quat_via_euler, rtol=1e-4)


def test_performance():
    """Test performance of vectorized operations."""
    import time
    
    # Large batch of rotations
    n = 10000
    axis_angles = np.random.randn(n, 3)
    
    # Time vectorized conversion
    start = time.time()
    euler_vec = axis_angle_to_euler_vectorized(axis_angles)
    vec_time = time.time() - start
    
    print(f"\nVectorized conversion of {n} rotations: {vec_time:.4f} seconds")
    print(f"Throughput: {n/vec_time:.0f} conversions/second")
    
    # Should be fast
    assert vec_time < 1.0  # Should process 10k in under 1 second
    
    # Test MANO pose conversion performance
    pose_params = np.random.randn(1000, 45)
    
    start = time.time()
    joint_angles = mano_pose_to_joint_angles(pose_params)
    mano_time = time.time() - start
    
    print(f"MANO pose conversion of 1000 frames: {mano_time:.4f} seconds")
    print(f"Throughput: {1000/mano_time:.0f} frames/second")
    
    assert mano_time < 1.0  # Should process 1k frames in under 1 second