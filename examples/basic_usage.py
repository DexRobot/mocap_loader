#!/usr/bin/env python3
"""Basic usage example for MANOTrajectoryDataset."""

import torch
from mano_dataset import MANOTrajectoryDataset, create_dataloader


def main():
    # Path to your MANO mocap data
    # Use real data path if available, otherwise use example path
    from pathlib import Path
    base_path = "/mnt/nas/Dataset_project/raw_data/npy_mo_cap"
    
    if not Path(base_path).exists():
        print(f"Real data path not found: {base_path}")
        print("Please update base_path with your data location.")
        base_path = "/path/to/mocap/data"  # Update this path
    
    # Create dataset with specific collectors and objects
    print("Creating dataset...")
    print(f"Using data from: {base_path}")
    
    dataset = MANOTrajectoryDataset(
        base_path=base_path,
        collectors=["s02"],          # Specific collectors (s02 has most data)
        object_types=["cube2"],      # Specific object types
        action_ids=["01", "02", "03"],  # Specific actions
        sequence_length=100,          # Fixed sequence length (optional)
        device="cpu",                # Keep on CPU for DataLoader compatibility
        cache_size=50,
    )
    
    print(f"\nDataset created with {len(dataset)} trajectories")
    
    # Get information about the dataset
    action_dist = dataset.get_action_distribution()
    print(f"Action distribution: {action_dist}")
    
    # Access a single trajectory
    print("\n--- Single Trajectory Example ---")
    sample = dataset[0]
    print(f"Trajectory ID: {sample['trajectory_id']}")
    print(f"Hand pose shape: {sample['hand_pose'].shape}")
    print(f"Hand shape params: {sample['hand_shape'].shape}")
    print(f"Object pose shape: {sample['object_pose'].shape}")
    print(f"Sequence length: {sample['sequence_length']}")
    print(f"Metadata: {sample['metadata']}")
    
    # Show additional fields if available (from real data)
    if 'hand_verts' in sample:
        print(f"Hand vertices shape: {sample['hand_verts'].shape}")
    if 'hand_joints' in sample:
        print(f"Hand joints shape: {sample['hand_joints'].shape}")
    if 'useful_start_frame' in sample:
        print(f"Useful frames: {sample['useful_start_frame']} - {sample['useful_end_frame']}")
    
    # Create a DataLoader for batched loading
    print("\n--- DataLoader Example ---")
    dataloader = create_dataloader(
        dataset,
        batch_size=4,
        num_workers=2,  # Use multiple workers for parallel loading
        shuffle=True,
    )
    
    # Iterate through batches
    for i, batch in enumerate(dataloader):
        print(f"\nBatch {i}:")
        print(f"  Hand pose shape: {batch['hand_pose'].shape}")
        print(f"  Object pose shape: {batch['object_pose'].shape}")
        print(f"  Trajectory IDs: {batch['trajectory_id']}")
        
        # Only show first few batches
        if i >= 2:
            break
    
    # Filter trajectories by action
    print("\n--- Filtering by Action ---")
    action_01_indices = dataset.filter_by_action("01")
    print(f"Found {len(action_01_indices)} trajectories with action '01'")
    
    if action_01_indices:
        # Create a subset for specific action
        from torch.utils.data import Subset
        action_subset = Subset(dataset, action_01_indices)
        action_loader = create_dataloader(action_subset, batch_size=2)
        
        batch = next(iter(action_loader))
        print(f"Sample batch from action '01' subset:")
        print(f"  Metadata: {batch['metadata']}")
    
    # Demonstrate caching efficiency
    print("\n--- Caching Demonstration ---")
    import time
    
    # First access (will load from disk)
    start = time.time()
    _ = dataset[0]
    first_time = time.time() - start
    print(f"First access time: {first_time:.4f} seconds")
    
    # Second access (should be cached)
    start = time.time()
    _ = dataset[0]
    cached_time = time.time() - start
    print(f"Cached access time: {cached_time:.4f} seconds")
    print(f"Speedup: {first_time/cached_time:.1f}x")


if __name__ == "__main__":
    main()