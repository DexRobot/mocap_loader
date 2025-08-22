import pytest
import numpy as np
import torch
import tempfile
import shutil
from pathlib import Path
import time

from hand_trajectory_loader import HandTrajectoryDataset, create_dataloader
from hand_trajectory_loader.utils import (
    split_dataset,
    create_manipulation_balanced_sampler,
    collate_variable_length,
    get_dataset_statistics,
)


@pytest.fixture
def create_test_dataset():
    """Create a test dataset with known properties."""
    temp_dir = tempfile.mkdtemp()
    base_path = Path(temp_dir)
    
    # Create simple structure for testing
    operators = ["s01"]
    objects = ["cube2"]
    actions = ["01", "02", "03"]
    sequences_per_action = 4
    
    for operator in operators:
        for obj in objects:
            for action in actions:
                for seq in range(sequences_per_action):
                    # Create trajectory directory
                    traj_name = f"{obj}_{action}_{seq:03d}"
                    traj_dir = base_path / operator / obj / traj_name
                    traj_dir.mkdir(parents=True, exist_ok=True)
                    
                    # Create NPY file
                    npy_file = traj_dir / f"{traj_name}_mano.npy"
                    
                    # Generate data with varying lengths
                    num_frames = 50 + seq * 10  # Different lengths
                    mock_data = {
                        "verts": np.random.randn(num_frames, 778, 3).astype(np.float32),
                        "joints": np.random.randn(num_frames, 21, 3).astype(np.float32),
                        "obj_pose": np.random.randn(num_frames, 6).astype(np.float32),
                        "timestamp": np.arange(num_frames).astype(np.float32),
                        "raw_hand_data": {
                            "pose": np.random.randn(num_frames, 48).astype(np.float32),
                            "global_translation": np.random.randn(num_frames, 3).astype(np.float32),
                            "global_rotation": np.random.randn(num_frames, 3).astype(np.float32),
                            "shape": np.random.randn(10).astype(np.float32),
                        },
                    }
                    
                    np.save(npy_file, mock_data)
    
    dataset = HandTrajectoryDataset(base_path=str(base_path))
    
    yield dataset
    
    # Cleanup
    shutil.rmtree(temp_dir)


def test_basic_dataloader(create_test_dataset):
    """Test basic DataLoader functionality."""
    # Need to recreate dataset with fixed sequence length for batching
    from hand_trajectory_loader import HandTrajectoryDataset
    dataset = HandTrajectoryDataset(
        base_path=str(create_test_dataset.base_path),
        max_sequence_length=100,  # Fixed length for batching
    )
    
    dataloader = create_dataloader(
        dataset,
        batch_size=4,
        num_workers=0,  # Use 0 for testing
        shuffle=True,
    )
    
    # Test iteration
    batch_count = 0
    for batch in dataloader:
        assert 'mano_rotations' in batch
        assert 'mano_shape' in batch
        assert 'object_pose' in batch
        assert 'trajectory_id' in batch
        
        # Check batch dimension
        assert batch['mano_rotations'].shape[0] <= 4
        
        batch_count += 1
    
    # Should have correct number of batches
    expected_batches = (len(dataset) + 3) // 4  # Ceiling division
    assert batch_count == expected_batches


def test_parallel_loading(create_test_dataset):
    """Test parallel loading with multiple workers."""
    # Need fixed sequence length for batching
    from hand_trajectory_loader import HandTrajectoryDataset
    dataset = HandTrajectoryDataset(
        base_path=str(create_test_dataset.base_path),
        max_sequence_length=100,  # Fixed length for batching
    )
    
    # Single worker
    loader_single = create_dataloader(
        dataset,
        batch_size=2,
        num_workers=0,
        shuffle=False,
    )
    
    # Multiple workers
    loader_multi = create_dataloader(
        dataset,
        batch_size=2,
        num_workers=2,
        shuffle=False,
    )
    
    # Collect results from both
    results_single = []
    results_multi = []
    
    for batch in loader_single:
        results_single.extend(batch['trajectory_id'])
    
    for batch in loader_multi:
        results_multi.extend(batch['trajectory_id'])
    
    # Should get same trajectories (order might differ with shuffle)
    assert len(results_single) == len(results_multi)
    assert len(results_single) == len(dataset)


def test_dataset_splitting(create_test_dataset):
    """Test train/val/test splitting."""
    dataset = create_test_dataset
    
    splits = split_dataset(
        dataset,
        train_ratio=0.6,
        val_ratio=0.2,
        test_ratio=0.2,
        seed=42,
    )
    
    # Check split sizes
    total = len(dataset)
    assert len(splits['train']) == int(total * 0.6)
    assert len(splits['val']) == int(total * 0.2)
    assert len(splits['test']) == total - len(splits['train']) - len(splits['val'])
    
    # Check no overlap
    train_indices = set(splits['train'].indices)
    val_indices = set(splits['val'].indices)
    test_indices = set(splits['test'].indices)
    
    assert len(train_indices & val_indices) == 0
    assert len(train_indices & test_indices) == 0
    assert len(val_indices & test_indices) == 0
    
    # Check all indices covered
    all_indices = train_indices | val_indices | test_indices
    assert len(all_indices) == total


def test_manipulation_balanced_sampler(create_test_dataset):
    """Test action-balanced sampling."""
    # Need fixed sequence length
    from hand_trajectory_loader import HandTrajectoryDataset
    dataset = HandTrajectoryDataset(
        base_path=str(create_test_dataset.base_path),
        max_sequence_length=100,
    )
    
    sampler = create_manipulation_balanced_sampler(
        dataset,
        samples_per_manipulation=2,
    )
    
    # Create loader with sampler
    loader = torch.utils.data.DataLoader(
        dataset,
        batch_size=1,
        sampler=sampler,
    )
    
    # Collect action IDs
    manipulation_counts = {}
    for batch in loader:
        # When batched, metadata becomes a dict of lists
        # Since batch_size=1, we get the first item from the list
        manipulation_type = batch['metadata']['manipulation_type'][0]
        manipulation_counts[manipulation_type] = manipulation_counts.get(manipulation_type, 0) + 1
    
    # Should have balanced samples
    for manipulation_type in manipulation_counts:
        assert manipulation_counts[manipulation_type] == 2


def test_variable_length_collate(create_test_dataset):
    """Test custom collate function for variable-length sequences."""
    dataset = create_test_dataset
    
    # Don't set sequence_length to test variable lengths
    temp_dir = Path(dataset.base_path).parent
    dataset_var = HandTrajectoryDataset(
        base_path=str(dataset.base_path),
        # Use default max_sequence_length for variable length handling
    )
    
    # Create loader with custom collate
    loader = torch.utils.data.DataLoader(
        dataset_var,
        batch_size=4,
        collate_fn=collate_variable_length,
    )
    
    for batch in loader:
        # All sequences in batch should have same length (padded)
        batch_size = batch['mano_rotations'].shape[0]
        seq_len = batch['mano_rotations'].shape[1]
        
        # Check all tensors have consistent shape
        assert batch['mano_shape'].shape == (batch_size, seq_len, 10)
        assert batch['mano_translation'].shape == (batch_size, seq_len, 3)
        assert batch['mano_global_rotation'].shape == (batch_size, seq_len, 3)
        
        # Sequence lengths should be preserved
        assert batch['sequence_length'].shape == (batch_size,)
        assert all(length <= seq_len for length in batch['sequence_length'])
        
        break  # Just test first batch


def test_dataset_statistics(create_test_dataset):
    """Test dataset statistics computation."""
    dataset = create_test_dataset
    
    stats = get_dataset_statistics(dataset, compute_length_stats=True)
    
    # Check required fields
    assert 'num_trajectories' in stats
    assert 'operators' in stats
    assert 'objects' in stats
    assert 'manipulation_types' in stats
    assert 'sequence_stats' in stats
    assert 'manipulation_distribution' in stats
    
    # Check statistics correctness
    assert stats['num_trajectories'] == len(dataset)
    assert stats['operators'] == ['s01']
    assert stats['objects'] == ['cube2']
    assert set(stats['manipulation_types']) == {'01', '02', '03'}
    
    # Check sequence statistics
    seq_stats = stats['sequence_stats']
    assert 'min' in seq_stats
    assert 'max' in seq_stats
    assert 'mean' in seq_stats
    assert seq_stats['min'] >= 50
    assert seq_stats['max'] <= 80  # Based on our generation


def test_pin_memory(create_test_dataset):
    """Test pin_memory functionality if CUDA available."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA not available")
    
    # Need fixed sequence length
    from hand_trajectory_loader import HandTrajectoryDataset
    dataset = HandTrajectoryDataset(
        base_path=str(create_test_dataset.base_path),
        max_sequence_length=100,
    )
    
    loader = create_dataloader(
        dataset,
        batch_size=2,
        num_workers=0,
        pin_memory=True,
    )
    
    for batch in loader:
        # Check if tensors are pinned
        assert batch['mano_rotations'].is_pinned()
        break


def test_drop_last(create_test_dataset):
    """Test drop_last functionality."""
    # Need fixed sequence length for batching
    from hand_trajectory_loader import HandTrajectoryDataset
    dataset = HandTrajectoryDataset(
        base_path=str(create_test_dataset.base_path),
        max_sequence_length=100,  # Fixed length for batching
    )
    
    # Assuming dataset has 12 items (3 actions × 4 sequences)
    batch_size = 5
    
    # Without drop_last
    loader_keep = create_dataloader(
        dataset,
        batch_size=batch_size,
        num_workers=0,
        shuffle=False,
        drop_last=False,
    )
    
    batches_keep = list(loader_keep)
    assert len(batches_keep) == 3  # 12/5 = 2 full + 1 partial
    assert len(batches_keep[-1]['trajectory_id']) == 2  # Last batch has 2 items
    
    # With drop_last
    loader_drop = create_dataloader(
        dataset,
        batch_size=batch_size,
        num_workers=0,
        shuffle=False,
        drop_last=True,
    )
    
    batches_drop = list(loader_drop)
    assert len(batches_drop) == 2  # Only full batches
    for batch in batches_drop:
        assert len(batch['trajectory_id']) == batch_size


def test_dataloader_performance(create_test_dataset):
    """Benchmark dataloader performance."""
    dataset = create_test_dataset
    
    # Fixed sequence length for consistent timing
    dataset_fixed = HandTrajectoryDataset(
        base_path=str(dataset.base_path),
        max_sequence_length=100,
    )
    
    loader = create_dataloader(
        dataset_fixed,
        batch_size=4,
        num_workers=2,
        shuffle=False,
    )
    
    # Time data loading
    start_time = time.time()
    trajectory_count = 0
    
    for batch in loader:
        trajectory_count += len(batch['trajectory_id'])
    
    elapsed = time.time() - start_time
    throughput = trajectory_count / elapsed
    
    print(f"\nDataLoader Performance:")
    print(f"  Loaded {trajectory_count} trajectories in {elapsed:.2f} seconds")
    print(f"  Throughput: {throughput:.1f} trajectories/second")
    
    # Should achieve reasonable throughput
    assert throughput > 10  # At least 10 trajectories/second