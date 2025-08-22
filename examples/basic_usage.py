#!/usr/bin/env python3
"""Basic usage example for HandTrajectoryDataset."""

import torch
from hand_trajectory_loader import HandTrajectoryDataset, create_dataloader


def main():
    # Path to your MANO mocap data
    import os
    from pathlib import Path
    
    # Get data path from environment variable or command line
    base_path = os.environ.get('MANO_DATA_PATH', '/path/to/mocap/data')
    
    if not Path(base_path).exists():
        print(f"Data path not found: {base_path}")
        print("\nPlease set the data path using one of these methods:")
        print("  1. Set environment variable: export MANO_DATA_PATH=/path/to/data")
        print("  2. Modify the base_path variable in this script")
        return
    
    # Create dataset with specific operators and objects
    print("Creating dataset...")
    print(f"Using data from: {base_path}")
    
    dataset = HandTrajectoryDataset(
        base_path=base_path,
        operators=["s02"],          # Specific operators (s02 has most data)
        objects=["cube2"],          # Specific objects
        manipulation_types=["01", "02", "03"],  # Specific manipulation types
        device="cpu",                # Keep on CPU for DataLoader compatibility
        cache_size=50,
    )
    
    print(f"\nDataset created with {len(dataset)} trajectories")
    
    # Get information about the dataset
    manipulation_dist = dataset.get_manipulation_distribution()
    print(f"Manipulation type distribution: {manipulation_dist}")
    
    # Access a single trajectory
    print("\n--- Single Trajectory Example ---")
    sample = dataset[0]
    print(f"Trajectory ID: {sample['trajectory_id']}")
    print(f"Hand pose shape: {sample['mano_rotations'].shape}")
    print(f"Hand shape params: {sample['mano_shape'].shape}")
    print(f"Object pose shape: {sample['object_pose'].shape}")
    print(f"Attention mask shape: {sample['attention_mask'].shape}")
    print(f"Sequence length: {sample['sequence_length']}")
    print(f"Metadata: {sample['metadata']}")
    
    # Demonstrate attention mask usage
    if sample['sequence_length'] < 2048:
        print(f"\nAttention mask (padded sequence):")
        print(f"  Real frames (mask=1.0): {sample['sequence_length']}")
        print(f"  Padded frames (mask=0.0): {2048 - sample['sequence_length']}")
        print(f"  First 10 mask values: {sample['attention_mask'][:10].tolist()}")
        print(f"  Last 10 mask values: {sample['attention_mask'][-10:].tolist()}")
    
    # Show additional fields if available (from real data)
    if 'hand_verts' in sample:
        print(f"Hand vertices shape: {sample['hand_verts'].shape}")
    if 'hand_joints' in sample:
        print(f"Hand joints shape: {sample['hand_joints'].shape}")
    if 'active_start_frame' in sample:
        print(f"Active frames: {sample['active_start_frame']} - {sample['active_end_frame']}")
    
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
        print(f"  Hand pose shape: {batch['mano_rotations'].shape}")
        print(f"  Object pose shape: {batch['object_pose'].shape}")
        print(f"  Trajectory IDs: {batch['trajectory_id']}")
        
        # Only show first few batches
        if i >= 2:
            break
    
    # Filter trajectories by manipulation type
    print("\n--- Filtering by Manipulation Type ---")
    manipulation_01_indices = dataset.filter_by_manipulation("01")
    print(f"Found {len(manipulation_01_indices)} trajectories with manipulation type '01'")
    
    if manipulation_01_indices:
        # Create a subset for specific manipulation type
        from torch.utils.data import Subset
        manipulation_subset = Subset(dataset, manipulation_01_indices)
        manipulation_loader = create_dataloader(manipulation_subset, batch_size=2)
        
        batch = next(iter(manipulation_loader))
        print(f"Sample batch from manipulation type '01' subset:")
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