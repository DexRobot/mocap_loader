import pytest
import numpy as np
import torch
import tempfile
import shutil
from pathlib import Path

from hand_trajectory_loader import HandTrajectoryDataset


@pytest.fixture
def create_dataset_with_active_frames():
    """Create a mock dataset with useful_data_start_frame and terminal_frame markers."""
    temp_dir = tempfile.mkdtemp()
    base_path = Path(temp_dir)
    
    # Create a simple dataset structure
    operator_dir = base_path / "s01"
    object_dir = operator_dir / "cube"
    object_dir.mkdir(parents=True, exist_ok=True)
    
    trajectories = []
    
    # Create trajectory with known active frames
    traj_name = "cube_01_001"
    traj_dir = object_dir / traj_name
    traj_dir.mkdir(parents=True, exist_ok=True)
    
    # Create NPY file with specific active frame markers
    npy_file = traj_dir / f"{traj_name}_mano.npy"
    
    # Generate mock data with 200 frames
    num_frames = 200
    mock_data = {
        "verts": np.random.randn(num_frames, 778, 3).astype(np.float32),
        "joints": np.random.randn(num_frames, 21, 3).astype(np.float32),
        "obj_pose": np.random.randn(num_frames, 6).astype(np.float32),
        # Generate timestamp strings at 100 Hz
        "timestamp": np.array([
            f"2025-01-01 00:00:{i*0.01:06.3f}"
            for i in range(num_frames)
        ], dtype=object),
        "raw_hand_data": {
            "pose": np.random.randn(num_frames, 45).astype(np.float32),
            "global_translation": np.random.randn(num_frames, 3).astype(np.float32),
            "global_rotation": np.random.randn(num_frames, 3).astype(np.float32),
            "shape": np.random.randn(10).astype(np.float32),
        },
        # Active manipulation happens from frame 50 to 150
        "useful_data_start_frame": 50,
        "terminal_frame": 150,
    }
    
    np.save(npy_file, mock_data)
    trajectories.append(str(npy_file))
    
    yield base_path, mock_data
    
    # Cleanup
    shutil.rmtree(temp_dir)


def test_active_data_loading_reduces_length(create_dataset_with_active_frames):
    """Test that active data loading reduces sequence length."""
    base_path, mock_data = create_dataset_with_active_frames
    
    # Load with active data loading enabled (default)
    dataset_active = HandTrajectoryDataset(
        base_path=str(base_path),
        max_sequence_length=512,
        load_active_only=True,
    )
    
    # Load with active data loading disabled
    dataset_full = HandTrajectoryDataset(
        base_path=str(base_path),
        max_sequence_length=512,
        load_active_only=False,
    )
    
    sample_active = dataset_active[0]
    sample_full = dataset_full[0]
    
    # Active loading should have loaded only frames 50-150 (101 frames)
    expected_active_length = mock_data["terminal_frame"] - mock_data["useful_data_start_frame"] + 1
    assert sample_active['sequence_length'] == expected_active_length
    
    # Full loading should have all 200 frames
    assert sample_full['sequence_length'] == 200
    
    # Active version should have shorter actual data
    assert sample_active['attention_mask'].sum() < sample_full['attention_mask'].sum()


def test_frame_offset_tracking(create_dataset_with_active_frames):
    """Test that frame offset is correctly tracked."""
    base_path, mock_data = create_dataset_with_active_frames
    
    # Load with active data loading
    dataset_active = HandTrajectoryDataset(
        base_path=str(base_path),
        load_active_only=True,
    )
    
    # Load without active data loading
    dataset_full = HandTrajectoryDataset(
        base_path=str(base_path),
        load_active_only=False,
    )
    
    sample_active = dataset_active[0]
    sample_full = dataset_full[0]
    
    # Active loading should have frame_offset equal to useful_data_start_frame
    assert sample_active['frame_offset'] == mock_data['useful_data_start_frame']
    
    # Full loading should have frame_offset of 0
    assert sample_full['frame_offset'] == 0


def test_active_frame_indices_adjustment(create_dataset_with_active_frames):
    """Test that active frame indices are correctly adjusted for tensor indices."""
    base_path, mock_data = create_dataset_with_active_frames
    
    # Load with active data loading
    dataset_active = HandTrajectoryDataset(
        base_path=str(base_path),
        load_active_only=True,
    )
    
    sample = dataset_active[0]
    
    # Active frames should be adjusted to tensor indices
    # Original: useful_data_start_frame=50, terminal_frame=150
    # After slicing to [50:151], the active frames in tensor should be [0:100]
    assert sample['active_start_frame'] == 0
    expected_end = mock_data['terminal_frame'] - mock_data['useful_data_start_frame']
    assert sample['active_end_frame'] == expected_end
    
    # These should be valid indices in the tensor
    assert 0 <= sample['active_start_frame'] < sample['sequence_length']
    assert sample['active_start_frame'] <= sample['active_end_frame'] < sample['sequence_length']


def test_metadata_batch_with_active_loading(create_dataset_with_active_frames):
    """Test that get_metadata_batch works correctly with active loading."""
    base_path, mock_data = create_dataset_with_active_frames
    
    dataset = HandTrajectoryDataset(
        base_path=str(base_path),
        load_active_only=True,
    )
    
    # Get metadata batch
    indices = [0]
    metadata = dataset.get_metadata_batch(indices)
    
    # Check that frame_offsets is included and correct
    assert 'frame_offsets' in metadata
    assert metadata['frame_offsets'][0] == mock_data['useful_data_start_frame']
    
    # Check that active frames are adjusted
    assert metadata['active_start_frames'][0] == 0
    expected_end = mock_data['terminal_frame'] - mock_data['useful_data_start_frame']
    assert metadata['active_end_frames'][0] == expected_end


def test_data_content_matches(create_dataset_with_active_frames):
    """Test that the sliced data content matches the expected frames."""
    base_path, mock_data = create_dataset_with_active_frames
    
    # Load with active data loading
    dataset_active = HandTrajectoryDataset(
        base_path=str(base_path),
        load_active_only=True,
        max_sequence_length=1024,  # Large enough to not truncate
    )
    
    # Load without active data loading  
    dataset_full = HandTrajectoryDataset(
        base_path=str(base_path),
        load_active_only=False,
        max_sequence_length=1024,
    )
    
    sample_active = dataset_active[0]
    sample_full = dataset_full[0]
    
    # Get the active frame range
    start = mock_data['useful_data_start_frame']
    end = mock_data['terminal_frame'] + 1
    
    # The first frame of active data should match frame 50 of full data
    # Check a few values to verify correct slicing
    active_length = end - start
    
    # Compare first few frames of active data with corresponding frames in full data
    for i in range(min(5, active_length)):
        # MANO rotations should match
        torch.testing.assert_close(
            sample_active['mano_rotations'][i],
            sample_full['mano_rotations'][start + i],
            rtol=1e-5,
            atol=1e-5
        )
        
        # Object pose should match
        torch.testing.assert_close(
            sample_active['object_pose'][i],
            sample_full['object_pose'][start + i],
            rtol=1e-5,
            atol=1e-5
        )


def test_memory_efficiency():
    """Test that active loading uses less memory (simulated)."""
    # This test demonstrates the memory efficiency gain
    # In practice, actual memory measurement would require more complex setup
    
    # Create a temporary dataset
    temp_dir = tempfile.mkdtemp()
    base_path = Path(temp_dir)
    
    # Create a trajectory with large difference between full and active frames
    operator_dir = base_path / "s01"
    object_dir = operator_dir / "cube"
    object_dir.mkdir(parents=True, exist_ok=True)
    
    traj_name = "cube_01_001"
    traj_dir = object_dir / traj_name
    traj_dir.mkdir(parents=True, exist_ok=True)
    
    npy_file = traj_dir / f"{traj_name}_mano.npy"
    
    # Create data with 2000 frames but only 500 active frames
    num_frames = 2000
    mock_data = {
        "verts": np.zeros((num_frames, 778, 3), dtype=np.float32),
        "joints": np.zeros((num_frames, 21, 3), dtype=np.float32),
        "obj_pose": np.zeros((num_frames, 6), dtype=np.float32),
        # Generate timestamp strings at 100 Hz
        "timestamp": np.array([
            f"2025-01-01 00:00:{i*0.01:06.3f}"
            for i in range(num_frames)
        ], dtype=object),
        "raw_hand_data": {
            "pose": np.zeros((num_frames, 45), dtype=np.float32),
            "global_translation": np.zeros((num_frames, 3), dtype=np.float32),
            "global_rotation": np.zeros((num_frames, 3), dtype=np.float32),
            "shape": np.zeros(10, dtype=np.float32),
        },
        "useful_data_start_frame": 750,
        "terminal_frame": 1250,  # 501 active frames
    }
    
    np.save(npy_file, mock_data)
    
    try:
        # Load with active data loading
        dataset_active = HandTrajectoryDataset(
            base_path=str(base_path),
            load_active_only=True,
            max_sequence_length=1024,
        )
        
        # Load without active data loading
        dataset_full = HandTrajectoryDataset(
            base_path=str(base_path),
            load_active_only=False,
            max_sequence_length=1024,
        )
        
        sample_active = dataset_active[0]
        sample_full = dataset_full[0]
        
        # Active version should have significantly less actual data
        active_data_points = sample_active['attention_mask'].sum().item()
        full_data_points = sample_full['attention_mask'].sum().item()
        
        # Full dataset has 2000 frames but gets truncated to 1024
        # Active dataset has 501 frames, no truncation needed
        # So reduction should be 501/1024 ≈ 49%
        reduction_ratio = active_data_points / full_data_points
        assert reduction_ratio < 0.5, f"Expected significant reduction, got {reduction_ratio:.2%}"
        
        # Memory usage is proportional to tensor sizes
        # Both tensors are size 1024 (max_sequence_length)
        # But active has only ~501 frames of actual data
        assert sample_active['mano_rotations'].shape[0] == 1024
        assert active_data_points == 501  # The actual active frames
        assert full_data_points == 1024  # Full gets truncated to max_sequence_length
        
    finally:
        shutil.rmtree(temp_dir)


def test_default_behavior_change():
    """Test that default max_sequence_length is now 1024."""
    # Create a minimal dataset
    temp_dir = tempfile.mkdtemp()
    base_path = Path(temp_dir)
    
    operator_dir = base_path / "s01"
    object_dir = operator_dir / "cube"
    object_dir.mkdir(parents=True, exist_ok=True)
    
    traj_name = "cube_01_001"
    traj_dir = object_dir / traj_name
    traj_dir.mkdir(parents=True, exist_ok=True)
    
    npy_file = traj_dir / f"{traj_name}_mano.npy"
    
    # Create minimal valid data
    num_frames = 100
    mock_data = {
        "verts": np.zeros((num_frames, 778, 3), dtype=np.float32),
        "joints": np.zeros((num_frames, 21, 3), dtype=np.float32),
        "obj_pose": np.zeros((num_frames, 6), dtype=np.float32),
        # Generate timestamp strings at 100 Hz
        "timestamp": np.array([
            f"2025-01-01 00:00:{i*0.01:06.3f}"
            for i in range(num_frames)
        ], dtype=object),
        "raw_hand_data": {
            "pose": np.zeros((num_frames, 45), dtype=np.float32),
            "global_translation": np.zeros((num_frames, 3), dtype=np.float32),
            "global_rotation": np.zeros((num_frames, 3), dtype=np.float32),
            "shape": np.zeros(10, dtype=np.float32),
        },
    }
    
    np.save(npy_file, mock_data)
    
    try:
        # Create dataset with default parameters
        dataset = HandTrajectoryDataset(base_path=str(base_path))
        
        sample = dataset[0]
        
        # Default max_sequence_length should be 1024 (not 2048)
        assert sample['mano_rotations'].shape[0] == 1024
        assert sample['attention_mask'].shape[0] == 1024
        
    finally:
        shutil.rmtree(temp_dir)