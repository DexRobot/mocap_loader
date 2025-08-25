#!/usr/bin/env python3
"""Migration guide from BatchMocapDataLoader to HandTrajectoryDataset."""

import torch
from pathlib import Path


def old_style_loading():
    """Example of old BatchMocapDataLoader usage."""
    print("=== Old Style (BatchMocapDataLoader) ===\n")
    
    # This is how the old loader was used
    from mocap_data_loader import BatchMocapDataLoader, MocapDataLoader
    
    # Initialize batch loader
    batch_loader = BatchMocapDataLoader(
        base_path="/data",
        collector="s02",  # Note: single collector
        object_type="cube2",  # Note: single object type
        actions=["01", "02"],  # Note: called 'actions'
        device="cuda:0",
        max_cached_trajectories=50,
        include_suffix_files=True
    )
    
    # Get a random trajectory
    trajectory_path = batch_loader.get_random_trajectory_path()
    
    # Load trajectory data
    data = batch_loader.load_trajectory(trajectory_path)
    
    # Create individual loader for detailed data
    trajectory_dir = Path(trajectory_path).parent
    loader = MocapDataLoader(str(trajectory_dir), device="cuda:0")
    
    # Get specific data
    hand_pos, hand_rot = loader.get_hand_wrist_trajectory()
    obj_pos, obj_rot = loader.get_object_trajectory()
    joint_angles = loader.get_hand_joint_angles()
    
    print(f"Loaded trajectory: {Path(trajectory_path).stem}")
    print(f"Hand position shape: {hand_pos.shape}")
    print(f"Joint angles shape: {joint_angles.shape}")
    
    return batch_loader, loader


def new_style_loading():
    """Example of new HandTrajectoryDataset usage."""
    print("\n=== New Style (HandTrajectoryDataset) ===\n")
    
    from hand_trajectory_loader import HandTrajectoryDataset, create_dataloader
    from hand_trajectory_loader.transforms import (
        axis_angle_to_quaternion,
        mano_pose_to_joint_angles,
        apply_hand_rotation_offset
    )
    
    # Initialize dataset (replaces BatchMocapDataLoader)
    dataset = HandTrajectoryDataset(
        base_path="/data",
        operators=["s02"],  # Now called 'operators' and is a list
        objects=["cube2"],  # Now called 'objects' and is a list
        manipulation_types=["01", "02"],  # Renamed from 'actions' to 'manipulation_types'
        device="cuda:0",
        cache_size=50,  # Replaces max_cached_trajectories
        include_suffix_files=True
    )
    
    print(f"Loaded {len(dataset)} trajectories")
    
    # Get a single trajectory (replaces load_trajectory)
    sample = dataset[0]  # Or use random.randint(0, len(dataset)-1) for random
    
    # Access data directly - already in tensor format
    hand_pose = sample['mano_rotations']  # MANO pose parameters
    hand_trans = sample['mano_translation']  # Global translation
    hand_rot = sample['mano_global_rotation']  # Global rotation (axis-angle)
    object_pose = sample['object_pose']  # Object pose (position + axis-angle)
    
    # Convert to quaternions if needed (replaces get_hand_wrist_trajectory)
    hand_quat = axis_angle_to_quaternion(hand_rot)
    hand_quat = apply_hand_rotation_offset(hand_quat)  # Apply -90° x-axis rotation
    
    # Get joint angles (replaces get_hand_joint_angles)
    # Fail fast - hand_pose must have expected dimensions
    if hand_pose.shape[-1] < 45:
        raise RuntimeError(
            f"hand_pose must have at least 45 dimensions for 15 joints. "
            f"Got shape {hand_pose.shape}"
        )
    joint_angles = mano_pose_to_joint_angles(hand_pose.cpu().numpy())
    joint_angles = torch.from_numpy(joint_angles).to(dataset.device)
    
    # Access vertices and joints if available
    if 'hand_verts' in sample:
        vertices = sample['hand_verts']
    if 'hand_joints' in sample:
        joints = sample['hand_joints']
        wrist_pos = joints[:, 0, :]  # Wrist is first joint
    
    print(f"Loaded trajectory: {sample['trajectory_id']}")
    print(f"Hand pose shape: {hand_pose.shape}")
    print(f"Metadata: {sample['metadata']}")
    
    return dataset


def parallel_loading_example():
    """Demonstrate parallel loading with DataLoader."""
    print("\n=== Parallel Loading (New Feature) ===\n")
    
    from hand_trajectory_loader import HandTrajectoryDataset, create_dataloader
    import time
    
    # Create dataset
    dataset = HandTrajectoryDataset(
        base_path="/data",
        operators=["s01", "s02"],
        sequence_length=100,  # Fixed length for batching
    )
    
    # Single-threaded loading (like old loader)
    print("Single-threaded loading:")
    start = time.time()
    for i in range(min(10, len(dataset))):
        _ = dataset[i]
    single_time = time.time() - start
    print(f"  Time: {single_time:.2f} seconds")
    
    # Multi-threaded loading with DataLoader
    print("\nMulti-threaded loading (4 workers):")
    dataloader = create_dataloader(
        dataset,
        batch_size=2,
        num_workers=4,
        shuffle=False,
    )
    
    start = time.time()
    count = 0
    for batch in dataloader:
        count += len(batch['trajectory_id'])
        if count >= 10:
            break
    multi_time = time.time() - start
    print(f"  Time: {multi_time:.2f} seconds")
    print(f"  Speedup: {single_time/multi_time:.1f}x")


def trajectory_manager_migration():
    """Migrate from TrajectoryManager to dataset subsets."""
    print("\n=== TrajectoryManager Migration ===\n")
    
    from hand_trajectory_loader import HandTrajectoryDataset
    from torch.utils.data import Subset
    import random
    
    dataset = HandTrajectoryDataset(
        base_path="/data",
        operators=["s01", "s02"],
    )
    
    # Old style: TrajectoryManager assigned trajectories to environments
    # New style: Use dataset subsets or sampling
    
    num_envs = 10
    
    # Option 1: Sequential assignment (like sequential_assignment=True)
    print("Sequential assignment:")
    env_indices = []
    for env_id in range(num_envs):
        traj_idx = env_id % len(dataset)
        env_indices.append(traj_idx)
        if env_id < 3:
            info = dataset.get_trajectory_info(traj_idx)
            print(f"  Env {env_id}: {info['trajectory_name']}")
    
    # Option 2: Random assignment
    print("\nRandom assignment:")
    env_indices_random = [random.randint(0, len(dataset)-1) for _ in range(num_envs)]
    for env_id in range(min(3, num_envs)):
        info = dataset.get_trajectory_info(env_indices_random[env_id])
        print(f"  Env {env_id}: {info['trajectory_name']}")
    
    # Option 3: Manipulation-type-specific assignment
    print("\nManipulation-type-specific assignment:")
    manipulation_01_indices = dataset.filter_by_manipulation("01")
    if manipulation_01_indices:
        env_subset = Subset(dataset, manipulation_01_indices)
        print(f"  Created subset with {len(env_subset)} trajectories for manipulation type '01'")


def main():
    """Run all migration examples."""
    print("MANO Dataset Migration Guide")
    print("=" * 50)
    
    try:
        # Show old style (will fail without old loader)
        old_style_loading()
    except ImportError:
        print("=== Old Style (BatchMocapDataLoader) ===")
        print("(Skipped - old loader not available)\n")
    
    # Show new style
    new_style_loading()
    
    # Show parallel loading benefits
    parallel_loading_example()
    
    # Show trajectory manager migration
    trajectory_manager_migration()
    
    print("\n" + "=" * 50)
    print("Migration Summary:")
    print("- Replace BatchMocapDataLoader with HandTrajectoryDataset")
    print("- Use DataLoader for parallel loading (major speedup)")
    print("- Access data directly as tensors (no separate MocapDataLoader)")
    print("- Use transforms module for conversions")
    print("- Use dataset subsets instead of TrajectoryManager")


if __name__ == "__main__":
    main()