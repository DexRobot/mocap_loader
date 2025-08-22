#!/usr/bin/env python3
"""Test script to demonstrate performance improvements."""

import time
import argparse
from pathlib import Path

from hand_trajectory_loader import HandTrajectoryDataset
from hand_trajectory_loader.utils import get_dataset_statistics


def test_performance(data_path: str, compute_length_stats: bool):
    """Test dataset loading and statistics performance."""
    
    print(f"\n{'='*60}")
    print(f"Testing with compute_length_stats={compute_length_stats}")
    print(f"{'='*60}")
    
    # Load dataset
    print("\nLoading dataset...")
    start = time.time()
    dataset = HandTrajectoryDataset(
        base_path=data_path,
        operators=["s02"],
        objects=["cube2"],
        manipulation_types=["01", "02", "03"],
        sequence_length=100,
        device="cpu",
        verbose=False,  # Reduce output
    )
    load_time = time.time() - start
    print(f"Dataset loading time: {load_time:.2f}s")
    print(f"Found {len(dataset)} trajectories")
    
    # Compute statistics
    print("\nComputing statistics...")
    start = time.time()
    stats = get_dataset_statistics(dataset, compute_length_stats=compute_length_stats)
    stats_time = time.time() - start
    print(f"Statistics computation time: {stats_time:.2f}s")
    
    # Print results
    print("\nStatistics:")
    print(f"  Total trajectories: {stats['num_trajectories']}")
    print(f"  Operators: {stats['operators']}")
    print(f"  Objects: {stats['objects']}")
    print(f"  Manipulation types: {stats['manipulation_types']}")
    if 'sequence_stats' in stats:
        print(f"  Sequence length stats: {stats['sequence_stats']}")
    else:
        print(f"  Sequence length stats: Not computed (fast mode)")
    
    print(f"\n{'Total time:':<25} {load_time + stats_time:.2f}s")
    return load_time + stats_time


def main():
    parser = argparse.ArgumentParser(description='Test dataset loading performance')
    parser.add_argument('--data-path', type=str, 
                        default='/mnt/nas/Dataset_project/raw_data/npy_mo_cap',
                        help='Path to mocap data directory')
    args = parser.parse_args()
    
    if not Path(args.data_path).exists():
        print(f"Error: Data path does not exist: {args.data_path}")
        return
    
    print("Performance Comparison Test")
    print("=" * 60)
    
    # Test without length statistics (fast)
    time_fast = test_performance(args.data_path, compute_length_stats=False)
    
    # Test with length statistics (slow)
    time_slow = test_performance(args.data_path, compute_length_stats=True)
    
    # Summary
    print(f"\n{'='*60}")
    print("PERFORMANCE SUMMARY")
    print(f"{'='*60}")
    print(f"Without length stats: {time_fast:.2f}s")
    print(f"With length stats:    {time_slow:.2f}s")
    print(f"Speedup:              {time_slow/time_fast:.1f}x faster without length stats")
    print(f"Time saved:           {time_slow - time_fast:.2f}s")


if __name__ == "__main__":
    main()