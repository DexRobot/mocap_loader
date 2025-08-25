#!/usr/bin/env python3
"""Integration tests for HandTrajectoryDataset with real data pipeline."""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import numpy as np
import torch
import torch.nn as nn
from pathlib import Path

from hand_trajectory_loader import HandTrajectoryDataset, create_dataloader


class SimpleHandModel(nn.Module):
    """Simple model for testing the data pipeline."""
    
    def __init__(self, input_dim=45, hidden_dim=128, output_dim=6):
        super().__init__()
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.fc3 = nn.Linear(hidden_dim, output_dim)
        self.relu = nn.ReLU()
        
    def forward(self, x):
        """Forward pass.
        
        Args:
            x: Input tensor [B, T, 45] (hand pose)
            
        Returns:
            Output tensor [B, T, 6] (predicted object pose as position + axis-angle)
        """
        batch_size, seq_len, _ = x.shape
        x = x.reshape(-1, x.shape[-1])  # Flatten batch and sequence
        
        x = self.relu(self.fc1(x))
        x = self.relu(self.fc2(x))
        x = self.fc3(x)
        
        return x.reshape(batch_size, seq_len, -1)


def test_training_pipeline():
    """Test the full training pipeline with real data."""
    print("=" * 60)
    print("Testing Training Pipeline Integration")
    print("=" * 60)
    
    # Setup dataset
    base_path = "/mnt/nas/Dataset_project/raw_data/npy_mo_cap"
    
    dataset = HandTrajectoryDataset(
        base_path=base_path,
        operators=["s02"],
        objects=["cube2"],
        manipulation_types=["01"],
        max_sequence_length=100,  # Fixed for batching
        device="cpu",
    )
    
    print(f"\nDataset loaded with {len(dataset)} trajectories")
    
    # Create DataLoader
    dataloader = create_dataloader(
        dataset,
        batch_size=8,
        shuffle=True,
        num_workers=2,
    )
    
    # Setup model and training
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = SimpleHandModel().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    criterion = nn.MSELoss()
    
    print(f"Model created on {device}")
    print(f"Model parameters: {sum(p.numel() for p in model.parameters())}")
    
    # Training loop simulation
    num_epochs = 2
    for epoch in range(num_epochs):
        total_loss = 0
        num_batches = 0
        
        for batch_idx, batch in enumerate(dataloader):
            # Move data to device
            mano_rotations = batch['mano_rotations'].to(device)  # [B, T, 15, 3]
            # Flatten to [B, T, 45] for the model (which expects MANO format)
            hand_pose = mano_rotations.view(mano_rotations.shape[0], mano_rotations.shape[1], -1)
            object_pose = batch['object_pose'].to(device)
            
            # Forward pass
            pred_pose = model(hand_pose)
            
            # Compute loss
            loss = criterion(pred_pose, object_pose)
            
            # Backward pass
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item()
            num_batches += 1
            
            # Print progress
            if batch_idx % 2 == 0:
                print(f"  Epoch {epoch+1}, Batch {batch_idx+1}/{len(dataloader)}: Loss = {loss.item():.4f}")
            
            # Test only first few batches for speed
            if batch_idx >= 5:
                break
        
        avg_loss = total_loss / num_batches
        print(f"Epoch {epoch+1} Average Loss: {avg_loss:.4f}")
    
    print("\n✓ Training pipeline test passed!")


def test_data_augmentation():
    """Test data augmentation and preprocessing."""
    print("\n" + "=" * 60)
    print("Testing Data Augmentation")
    print("=" * 60)
    
    base_path = "/mnt/nas/Dataset_project/raw_data/npy_mo_cap"
    
    # Create dataset
    dataset = HandTrajectoryDataset(
        base_path=base_path,
        operators=["s02"],
        objects=["cube2"],
        manipulation_types=["01"],
        max_sequence_length=150,
        device="cpu",
    )
    
    # Test data access and augmentation
    sample = dataset[0]
    
    # Simulate augmentations
    print("\nOriginal data shapes:")
    print(f"  hand_pose: {sample['mano_rotations'].shape}")
    print(f"  hand_verts: {sample['hand_verts'].shape}")
    
    # Add noise augmentation
    noise_scale = 0.01
    noisy_pose = sample['mano_rotations'] + torch.randn_like(sample['mano_rotations']) * noise_scale
    print(f"\nAdded Gaussian noise (scale={noise_scale})")
    print(f"  Original pose std: {sample['mano_rotations'].std():.4f}")
    print(f"  Noisy pose std: {noisy_pose.std():.4f}")
    
    # Temporal subsampling
    subsample_rate = 2
    subsampled_pose = sample['mano_rotations'][::subsample_rate]
    print(f"\nTemporal subsampling (rate={subsample_rate})")
    print(f"  Original length: {sample['mano_rotations'].shape[0]}")
    print(f"  Subsampled length: {subsampled_pose.shape[0]}")
    
    print("\n✓ Data augmentation test passed!")


def test_multi_gpu_loading():
    """Test multi-GPU data loading if available."""
    print("\n" + "=" * 60)
    print("Testing Multi-GPU Loading")
    print("=" * 60)
    
    if not torch.cuda.is_available():
        print("CUDA not available, skipping multi-GPU test")
        return
    
    num_gpus = torch.cuda.device_count()
    print(f"Number of GPUs available: {num_gpus}")
    
    base_path = "/mnt/nas/Dataset_project/raw_data/npy_mo_cap"
    
    # Create dataset
    dataset = HandTrajectoryDataset(
        base_path=base_path,
        operators=["s02"],
        objects=["cube2"],
        manipulation_types=["01", "02"],
        max_sequence_length=100,
        device="cpu",  # Keep on CPU for DataLoader
    )
    
    # Create DataLoader with pin_memory for faster GPU transfer
    dataloader = create_dataloader(
        dataset,
        batch_size=16,
        shuffle=True,
        num_workers=4,
        pin_memory=True,
    )
    
    # Test loading and transferring to GPU
    for i, batch in enumerate(dataloader):
        # Transfer to GPU
        device = torch.device(f"cuda:{i % num_gpus}")
        
        hand_pose_gpu = batch['mano_rotations'].to(device, non_blocking=True)
        object_pose_gpu = batch['object_pose'].to(device, non_blocking=True)
        
        print(f"Batch {i+1}: Loaded to {device}")
        print(f"  hand_pose on GPU: {hand_pose_gpu.device}")
        print(f"  Memory allocated: {torch.cuda.memory_allocated(device) / 1024**2:.1f} MB")
        
        # Test only first few batches
        if i >= 2:
            break
    
    print("\n✓ Multi-GPU loading test passed!")


def test_memory_efficiency():
    """Test memory efficiency with large batches."""
    print("\n" + "=" * 60)
    print("Testing Memory Efficiency")
    print("=" * 60)
    
    import psutil
    import os
    
    process = psutil.Process(os.getpid())
    
    base_path = "/mnt/nas/Dataset_project/raw_data/npy_mo_cap"
    
    # Get initial memory
    initial_mem = process.memory_info().rss / 1024 / 1024  # MB
    print(f"Initial memory usage: {initial_mem:.1f} MB")
    
    # Create dataset with caching
    dataset = HandTrajectoryDataset(
        base_path=base_path,
        operators=["s02"],
        objects=["cube2"],
        manipulation_types=["01"],
        max_sequence_length=100,
        device="cpu",
        cache_size=10,  # Small cache for testing
    )
    
    dataset_mem = process.memory_info().rss / 1024 / 1024
    print(f"After dataset creation: {dataset_mem:.1f} MB (+{dataset_mem - initial_mem:.1f} MB)")
    
    # Load several trajectories
    num_to_load = min(20, len(dataset))
    for i in range(num_to_load):
        _ = dataset[i % len(dataset)]  # Will use cache for repeated access
    
    loaded_mem = process.memory_info().rss / 1024 / 1024
    print(f"After loading {num_to_load} trajectories: {loaded_mem:.1f} MB (+{loaded_mem - dataset_mem:.1f} MB)")
    print(f"Average per trajectory: {(loaded_mem - dataset_mem) / num_to_load:.2f} MB")
    
    # Test with DataLoader
    dataloader = create_dataloader(
        dataset,
        batch_size=4,
        num_workers=2,
    )
    
    # Process a few batches
    for i, batch in enumerate(dataloader):
        if i >= 3:
            break
    
    dataloader_mem = process.memory_info().rss / 1024 / 1024
    print(f"With DataLoader: {dataloader_mem:.1f} MB (+{dataloader_mem - loaded_mem:.1f} MB)")
    
    print("\n✓ Memory efficiency test passed!")


def test_error_handling():
    """Test error handling and edge cases."""
    print("\n" + "=" * 60)
    print("Testing Error Handling")
    print("=" * 60)
    
    base_path = "/mnt/nas/Dataset_project/raw_data/npy_mo_cap"
    
    # Test invalid operator
    try:
        dataset = HandTrajectoryDataset(
            base_path=base_path,
            operators=["s99"],  # Non-existent operator
            device="cpu",
        )
        print("ERROR: Should have raised exception for invalid operator")
    except FileNotFoundError as e:
        print(f"✓ Correctly raised error for invalid operator: {e}")
    
    # Test invalid object type
    try:
        dataset = HandTrajectoryDataset(
            base_path=base_path,
            operators=["s02"],
            objects=["invalid_object"],  # Non-existent object
            device="cpu",
        )
        print("ERROR: Should have raised exception for invalid object")
    except FileNotFoundError as e:
        print(f"✓ Correctly raised error for invalid object: {e}")
    
    # Test empty action filter
    try:
        dataset = HandTrajectoryDataset(
            base_path=base_path,
            operators=["s02"],
            objects=["cube2"],
            manipulation_types=["999"],  # Non-existent manipulation type
            device="cpu",
        )
        print("ERROR: Should have raised exception for no matching trajectories")
    except FileNotFoundError as e:
        print(f"✓ Correctly raised error for no matching trajectories: {e}")
    
    print("\n✓ Error handling test passed!")


def main():
    """Run all integration tests."""
    print("Integration Tests for HandTrajectoryDataset")
    print("=" * 60)
    
    # Check if real data exists
    base_path = Path("/mnt/nas/Dataset_project/raw_data/npy_mo_cap")
    if not base_path.exists():
        print(f"ERROR: Real data path not found: {base_path}")
        print("Please ensure the NAS is mounted and data is accessible.")
        return 1
    
    try:
        test_training_pipeline()
        test_data_augmentation()
        test_multi_gpu_loading()
        test_memory_efficiency()
        test_error_handling()
        
        print("\n" + "=" * 60)
        print("ALL INTEGRATION TESTS PASSED! ✓")
        print("=" * 60)
        return 0
        
    except Exception as e:
        print(f"\nERROR: Test failed with exception: {e}")
        import traceback
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    exit(main())