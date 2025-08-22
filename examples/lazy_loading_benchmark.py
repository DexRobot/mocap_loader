"""Benchmark showing the performance improvement from lazy loading."""

import time
import tempfile
import numpy as np
from pathlib import Path
from hand_trajectory_loader import HandTrajectoryDataset


def create_test_dataset(base_path: Path, num_trajectories: int):
    """Create a test dataset with specified number of trajectories."""
    count = 0
    for op in ['s01', 's02', 's03', 's04', 's05']:
        if count >= num_trajectories:
            break
        for obj in ['cube2', 'cylinder', 'sphere', 'bottle', 'mug']:
            if count >= num_trajectories:
                break
            for manip in ['01', '02', '03', '04']:
                if count >= num_trajectories:
                    break
                for seq in range(10):
                    if count >= num_trajectories:
                        break
                    
                    traj_dir = base_path / op / obj / f'{obj}_{manip}_{seq:03d}'
                    traj_dir.mkdir(parents=True)
                    
                    # Create test data with varying lengths
                    length = 50 + seq * 10 + int(manip) * 20
                    test_data = {
                        'verts': np.zeros((length, 778, 3)),
                        'joints': np.zeros((length, 21, 3)),
                        'obj_pose': np.zeros((length, 7)),
                        'raw_hand_data': {
                            'pose': np.zeros((length, 45)),
                            'global_translation': np.zeros((length, 3)),
                            'global_rotation': np.zeros((length, 3)),
                            'shape': np.zeros(10),
                        },
                        'timestamp': np.arange(length),
                    }
                    
                    np.save(traj_dir / f'{obj}_{manip}_{seq:03d}_mano.npy', test_data)
                    count += 1


def benchmark_initialization(num_trajectories: int):
    """Benchmark dataset initialization time."""
    
    with tempfile.TemporaryDirectory() as tmpdir:
        base = Path(tmpdir)
        
        print(f"Creating test dataset with {num_trajectories} trajectories...")
        create_test_dataset(base, num_trajectories)
        
        print("\n" + "="*60)
        print("LAZY LOADING PERFORMANCE BENCHMARK")
        print("="*60)
        
        # Test initialization time
        print(f"\n📊 Testing with {num_trajectories} trajectories:")
        print("-" * 40)
        
        start = time.time()
        dataset = HandTrajectoryDataset(base_path=str(base), verbose=False)
        init_time = time.time() - start
        
        print(f"✅ Initialization time: {init_time:.4f} seconds")
        print(f"   ({init_time*1000:.2f} ms)")
        
        # Show that lengths are not loaded
        unloaded = (dataset.trajectory_lengths == -1).sum().item()
        print(f"\n📦 Lazy loading status:")
        print(f"   - Unloaded: {unloaded}/{len(dataset)} trajectories")
        print(f"   - Memory saved by not loading {unloaded} files")
        
        # Time first access
        start = time.time()
        _ = dataset[0]
        first_access = time.time() - start
        print(f"\n⏱️  First trajectory access: {first_access:.4f} seconds")
        
        # Time cached access
        start = time.time()
        _ = dataset[0]
        cached_access = time.time() - start
        print(f"   Cached access: {cached_access:.4f} seconds")
        print(f"   Speedup: {first_access/cached_access:.1f}x")
        
        # Estimate old initialization time
        estimated_old_time = first_access * num_trajectories
        print(f"\n📈 Performance improvement:")
        print(f"   - Old method (loading all): ~{estimated_old_time:.2f} seconds")
        print(f"   - New method (lazy loading): {init_time:.4f} seconds")
        print(f"   - Speedup: {estimated_old_time/init_time:.0f}x faster!")
        
        # Show selective loading benefit
        print(f"\n💡 Selective loading example:")
        print(f"   If you only access 10% of trajectories:")
        subset_size = max(1, num_trajectories // 10)
        start = time.time()
        for i in range(subset_size):
            _ = dataset[i]
        subset_time = time.time() - start
        print(f"   - Time to access {subset_size} trajectories: {subset_time:.3f} seconds")
        print(f"   - Vs loading all {num_trajectories} upfront: ~{estimated_old_time:.2f} seconds")
        print(f"   - Efficiency gain: {estimated_old_time/subset_time:.0f}x")


def main():
    """Run benchmarks with different dataset sizes."""
    
    print("🚀 MANO Dataset Lazy Loading Performance Benchmark\n")
    
    # Test with different sizes
    for num_traj in [50, 100, 200]:
        benchmark_initialization(num_traj)
        print("\n" + "="*60 + "\n")
    
    print("✨ Benchmark complete!")
    print("\nKey benefits of lazy loading:")
    print("  1. Instant initialization regardless of dataset size")
    print("  2. Only loads data that's actually accessed")
    print("  3. Significantly reduces memory usage for large datasets")
    print("  4. Perfect for sampling-based training where only a subset is used")


if __name__ == "__main__":
    main()