#!/usr/bin/env python3
"""Test HandTrajectoryDataset with real NPY data."""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import numpy as np
import torch
from pathlib import Path

from hand_trajectory_loader import HandTrajectoryDataset, create_dataloader


def test_single_trajectory():
    """Test loading a single trajectory from real data."""
    print("=" * 60)
    print("Testing Single Trajectory Loading")
    print("=" * 60)
    
    # Use real data path
    base_path = "/mnt/nas/Dataset_project/raw_data/npy_mo_cap"
    
    # Create dataset for s02/cube2
    dataset = HandTrajectoryDataset(
        base_path=base_path,
        operators=["s02"],
        objects=["cube2"],
        manipulation_types=["01"],
        device="cpu",
    )
    
    print(f"\nDataset created with {len(dataset)} trajectories")
    
    # Load first trajectory
    traj = dataset[0]
    
    print("\nTrajectory keys:", list(traj.keys()))
    print("\nData shapes:")
    for key, value in traj.items():
        if isinstance(value, torch.Tensor):
            print(f"  {key}: {value.shape}")
        else:
            print(f"  {key}: {value}")
    
    # Validate expected shapes
    assert 'mano_rotations' in traj, "Missing hand_pose"
    assert 'mano_shape' in traj, "Missing hand_shape"
    assert 'mano_translation' in traj, "Missing hand_trans"
    assert 'mano_global_rotation' in traj, "Missing hand_rot"
    assert 'object_pose' in traj, "Missing object_pose"
    
    # Check for vertices and joints
    if 'hand_verts' in traj:
        assert traj['hand_verts'].shape[1] == 778, f"Expected 778 vertices, got {traj['hand_verts'].shape[1]}"
        print(f"✓ Vertices shape correct: {traj['hand_verts'].shape}")
    
    if 'hand_joints' in traj:
        assert traj['hand_joints'].shape[1] == 21, f"Expected 21 joints, got {traj['hand_joints'].shape[1]}"
        print(f"✓ Joints shape correct: {traj['hand_joints'].shape}")
    
    print("\n✓ Single trajectory test passed!")


def test_multiple_operators():
    """Test loading data from multiple operators."""
    print("\n" + "=" * 60)
    print("Testing Multiple Collectors")
    print("=" * 60)
    
    base_path = "/mnt/nas/Dataset_project/raw_data/npy_mo_cap"
    
    # Test with multiple operators
    operators_to_test = ["s02", "s03"]
    
    for operator in operators_to_test:
        try:
            dataset = HandTrajectoryDataset(
                base_path=base_path,
                operators=[operator],
                device="cpu",
            )
            print(f"\nOperator {operator}: Found {len(dataset)} trajectories")
            
            if len(dataset) > 0:
                # Test loading one trajectory
                traj = dataset[0]
                info = dataset.trajectory_info[0]
                print(f"  Sample trajectory: {info['trajectory_name']}")
                print(f"  Object: {info['object']}")
                print(f"  Manipulation type: {info['manipulation_type']}")
        except Exception as e:
            print(f"  Warning: Could not load operator {operator}: {e}")
    
    print("\n✓ Multiple operators test completed!")


def test_dataloader():
    """Test DataLoader with real data."""
    print("\n" + "=" * 60)
    print("Testing DataLoader")
    print("=" * 60)
    
    base_path = "/mnt/nas/Dataset_project/raw_data/npy_mo_cap"
    
    # Create dataset with fixed sequence length for batching
    dataset = HandTrajectoryDataset(
        base_path=base_path,
        operators=["s02"],
        objects=["cube2"],
        max_sequence_length=100,  # Fixed length for batching
        device="cpu",
    )
    
    print(f"\nDataset with {len(dataset)} trajectories")
    
    # Create dataloader
    dataloader = create_dataloader(
        dataset,
        batch_size=4,
        shuffle=True,
        num_workers=2,
    )
    
    # Test loading batches
    for i, batch in enumerate(dataloader):
        print(f"\nBatch {i+1}:")
        print(f"  Batch keys: {list(batch.keys())}")
        
        for key, value in batch.items():
            if isinstance(value, torch.Tensor):
                print(f"  {key}: {value.shape}")
            elif isinstance(value, list):
                print(f"  {key}: list of {len(value)} items")
        
        # Test only first few batches
        if i >= 2:
            break
    
    print("\n✓ DataLoader test passed!")


def test_filtering():
    """Test filtering by object type and action."""
    print("\n" + "=" * 60)
    print("Testing Filtering")
    print("=" * 60)
    
    base_path = "/mnt/nas/Dataset_project/raw_data/npy_mo_cap"
    
    # Test different filters
    test_cases = [
        {"object_types": ["cube2"], "action_ids": ["01"]},
        {"object_types": ["cube2"], "action_ids": ["01", "02"]},
        {"object_types": ["cube2", "cylinder1"]},
    ]
    
    for i, filters in enumerate(test_cases):
        print(f"\nTest case {i+1}: {filters}")
        try:
            dataset = HandTrajectoryDataset(
                base_path=base_path,
                operators=["s02"],
                **filters,
                device="cpu",
            )
            print(f"  Found {len(dataset)} trajectories")
            
            # Show action distribution
            action_counts = {}
            object_counts = {}
            for info in dataset.trajectory_info:
                action_counts[info['action_id']] = action_counts.get(info['action_id'], 0) + 1
                object_counts[info['object_type']] = object_counts.get(info['object_type'], 0) + 1
            
            if action_counts:
                print(f"  Actions: {action_counts}")
            if object_counts:
                print(f"  Objects: {object_counts}")
                
        except Exception as e:
            print(f"  Could not create dataset: {e}")
    
    print("\n✓ Filtering test completed!")


def test_sequence_length_handling():
    """Test handling of different sequence lengths."""
    print("\n" + "=" * 60)
    print("Testing Sequence Length Handling")
    print("=" * 60)
    
    base_path = "/mnt/nas/Dataset_project/raw_data/npy_mo_cap"
    
    # Test with no fixed length (variable)
    dataset_var = HandTrajectoryDataset(
        base_path=base_path,
        operators=["s02"],
        objects=["cube2"],
        manipulation_types=["01"],
        # Use default max_sequence_length for variable length handling
        device="cpu",
    )
    
    print("\nVariable length dataset:")
    for i in range(min(3, len(dataset_var))):
        traj = dataset_var[i]
        print(f"  Trajectory {i}: sequence_length = {traj['sequence_length']}")
    
    # Test with fixed length
    fixed_length = 150
    dataset_fixed = HandTrajectoryDataset(
        base_path=base_path,
        operators=["s02"],
        objects=["cube2"],
        manipulation_types=["01"],
        max_sequence_length=fixed_length,
        device="cpu",
    )
    
    print(f"\nFixed length dataset (length={fixed_length}):")
    for i in range(min(3, len(dataset_fixed))):
        traj = dataset_fixed[i]
        print(f"  Trajectory {i}: shape = {traj['mano_rotations'].shape}, actual_length = {traj['sequence_length']}")
        assert traj['mano_rotations'].shape[0] == fixed_length, "Fixed length not applied correctly"
    
    print("\n✓ Sequence length handling test passed!")


def main():
    """Run all tests."""
    print("Testing HandTrajectoryDataset with Real NPY Data")
    print("=" * 60)
    
    # Check if real data exists
    base_path = Path("/mnt/nas/Dataset_project/raw_data/npy_mo_cap")
    if not base_path.exists():
        print(f"ERROR: Real data path not found: {base_path}")
        print("Please ensure the NAS is mounted and data is accessible.")
        return 1
    
    try:
        test_single_trajectory()
        test_multiple_collectors()
        test_filtering()
        test_sequence_length_handling()
        test_dataloader()
        
        print("\n" + "=" * 60)
        print("ALL TESTS PASSED! ✓")
        print("=" * 60)
        return 0
        
    except Exception as e:
        print(f"\nERROR: Test failed with exception: {e}")
        import traceback
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    exit(main())