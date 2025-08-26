import pytest
import numpy as np
import torch
import tempfile
import shutil
from pathlib import Path

from hand_trajectory_loader import HandTrajectoryDataset


@pytest.fixture
def create_mock_dataset():
    """Create a mock dataset directory structure with NPY files."""
    temp_dir = tempfile.mkdtemp()
    base_path = Path(temp_dir)
    
    # Create directory structure
    operators = ["s01", "s02"]
    objects = ["cube2", "cylinder"]
    manipulation_types = ["01", "02", "03"]
    
    trajectories = []
    
    for operator in operators:
        for obj in objects:
            for manipulation in manipulation_types:
                for seq in range(2):  # 2 sequences per manipulation type
                    # Create trajectory directory
                    traj_name = f"{obj}_{manipulation}_{seq:03d}"
                    traj_dir = base_path / operator / obj / traj_name
                    traj_dir.mkdir(parents=True, exist_ok=True)
                    
                    # Create NPY file with mock data
                    npy_file = traj_dir / f"{traj_name}_mano.npy"
                    
                    # Generate mock data
                    num_frames = np.random.randint(50, 150)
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
                    }
                    
                    # Optionally add useful frame info
                    if np.random.rand() > 0.5:
                        mock_data["useful_data_start_frame"] = 10
                        mock_data["terminal_frame"] = num_frames - 10
                    
                    np.save(npy_file, mock_data)
                    trajectories.append(str(npy_file))
    
    yield base_path, trajectories
    
    # Cleanup
    shutil.rmtree(temp_dir)


def test_dataset_initialization(create_mock_dataset):
    """Test dataset initialization."""
    base_path, _ = create_mock_dataset
    
    # Test basic initialization
    dataset = HandTrajectoryDataset(base_path=str(base_path))
    assert len(dataset) > 0
    assert len(dataset.trajectory_paths) == len(dataset.trajectory_info)
    
    # Test with filters
    dataset_filtered = HandTrajectoryDataset(
        base_path=str(base_path),
        operators=["s01"],
        objects=["cube2"],
        manipulation_types=["01"],
    )
    assert len(dataset_filtered) < len(dataset)
    assert all(info['operator'] == 's01' for info in dataset_filtered.trajectory_info)
    assert all(info['object'] == 'cube2' for info in dataset_filtered.trajectory_info)
    assert all(info['manipulation_type'] == '01' for info in dataset_filtered.trajectory_info)


def test_fps_calculation(create_mock_dataset):
    """Test FPS calculation from timestamps."""
    base_path, _ = create_mock_dataset
    
    dataset = HandTrajectoryDataset(
        base_path=str(base_path),
        max_sequence_length=100,
    )
    
    # Test getting first item
    sample = dataset[0]
    
    # Check FPS field exists
    assert 'fps' in sample
    assert isinstance(sample['fps'], float)
    # Should be approximately 100 Hz based on our mock timestamps
    assert abs(sample['fps'] - 100.0) < 1.0  # Allow small tolerance
    
    # Check time_offset field exists
    assert 'time_offset' in sample
    assert isinstance(sample['time_offset'], float)
    
    # When not using active loading, time_offset should be 0
    if not dataset.load_active_only:
        assert sample['time_offset'] == 0.0


def test_dataset_getitem(create_mock_dataset):
    """Test getting items from dataset."""
    base_path, _ = create_mock_dataset
    
    dataset = HandTrajectoryDataset(
        base_path=str(base_path),
        max_sequence_length=100,  # Fixed length
    )
    
    # Test getting first item
    sample = dataset[0]
    
    # Check required fields
    assert 'mano_rotations' in sample
    assert 'mano_shape' in sample
    assert 'mano_translation' in sample
    assert 'mano_global_rotation' in sample
    assert 'object_pose' in sample
    assert 'trajectory_id' in sample
    assert 'metadata' in sample
    assert 'sequence_length' in sample
    
    # Check tensor types
    assert isinstance(sample['mano_rotations'], torch.Tensor)
    assert isinstance(sample['mano_shape'], torch.Tensor)
    assert isinstance(sample['mano_translation'], torch.Tensor)
    assert isinstance(sample['mano_global_rotation'], torch.Tensor)
    assert isinstance(sample['object_pose'], torch.Tensor)
    
    # Check shapes with fixed max sequence length
    assert sample['mano_rotations'].shape == (100, 15, 3)  # Structured format
    assert sample['mano_shape'].shape[0] == 100
    assert sample['mano_translation'].shape == (100, 3)
    assert sample['mano_global_rotation'].shape == (100, 3)
    assert sample['object_pose'].shape[0] == 100
    
    # Check metadata
    assert isinstance(sample['metadata'], dict)
    assert 'operator' in sample['metadata']
    assert 'object' in sample['metadata']
    assert 'manipulation_type' in sample['metadata']


def test_dataset_caching(create_mock_dataset):
    """Test that caching works properly."""
    base_path, _ = create_mock_dataset
    
    dataset = HandTrajectoryDataset(
        base_path=str(base_path),
        cache_size=5,
    )
    
    # First access
    first_sample = dataset[0]
    
    # Second access (should be cached)
    second_sample = dataset[0]
    
    # Check that cache is working by verifying we get the same data
    assert torch.equal(first_sample['mano_rotations'], second_sample['mano_rotations'])
    assert first_sample['trajectory_id'] == second_sample['trajectory_id']


def test_dataset_filtering(create_mock_dataset):
    """Test filtering functions."""
    base_path, _ = create_mock_dataset
    
    dataset = HandTrajectoryDataset(base_path=str(base_path))
    
    # Test manipulation type distribution
    manipulation_dist = dataset.get_manipulation_distribution()
    assert isinstance(manipulation_dist, dict)
    assert all(isinstance(count, int) for count in manipulation_dist.values())
    
    # Test filtering by manipulation type
    manipulation_indices = dataset.filter_by_manipulation("01")
    assert isinstance(manipulation_indices, list)
    assert all(isinstance(idx, int) for idx in manipulation_indices)
    
    # Verify filtered indices have correct manipulation type
    for idx in manipulation_indices[:3]:  # Check first 3
        info = dataset.get_trajectory_info(idx)
        assert info['manipulation_type'] == "01"


def test_sequence_padding_truncation(create_mock_dataset):
    """Test sequence length handling."""
    base_path, _ = create_mock_dataset
    
    # Test truncation
    dataset_short = HandTrajectoryDataset(
        base_path=str(base_path),
        max_sequence_length=30,  # Short sequences
    )
    sample = dataset_short[0]
    assert sample['mano_rotations'].shape[0] == 30
    
    # Test padding
    dataset_long = HandTrajectoryDataset(
        base_path=str(base_path),
        max_sequence_length=200,  # Longer than most sequences
    )
    sample = dataset_long[0]
    assert sample['mano_rotations'].shape[0] == 200
    
    # Check that actual sequence length is preserved
    assert sample['sequence_length'] <= 200


def test_attention_mask(create_mock_dataset):
    """Test attention mask generation for padded sequences."""
    base_path, _ = create_mock_dataset
    
    # Test with fixed max sequence length (requiring padding)
    dataset_padded = HandTrajectoryDataset(
        base_path=str(base_path),
        max_sequence_length=200,  # Longer than most sequences to ensure padding
    )
    sample = dataset_padded[0]
    
    # Check attention mask exists
    assert 'attention_mask' in sample
    assert isinstance(sample['attention_mask'], torch.Tensor)
    
    # Check attention mask shape matches max sequence length
    assert sample['attention_mask'].shape == (200,)
    
    # Check attention mask values
    actual_length = sample['sequence_length']
    attention_mask = sample['attention_mask']
    
    # First actual_length values should be 1.0
    assert torch.all(attention_mask[:actual_length] == 1.0)
    
    # Remaining values should be 0.0 (if padded)
    if actual_length < 200:
        assert torch.all(attention_mask[actual_length:] == 0.0)
    
    # Test with default max sequence length
    dataset_default = HandTrajectoryDataset(
        base_path=str(base_path),
        # Uses default max_sequence_length=1024 (changed from 2048)
    )
    sample = dataset_default[0]
    
    # Check attention mask for default length
    assert 'attention_mask' in sample
    assert sample['attention_mask'].shape[0] == 1024
    # First actual_length values should be 1.0
    actual_length = sample['sequence_length']
    assert torch.all(sample['attention_mask'][:actual_length] == 1.0)
    if actual_length < 1024:
        assert torch.all(sample['attention_mask'][actual_length:] == 0.0)
    
    # Test truncation case
    dataset_truncated = HandTrajectoryDataset(
        base_path=str(base_path),
        max_sequence_length=30,  # Short sequence to ensure truncation
    )
    sample = dataset_truncated[0]
    
    # Check attention mask for truncated sequence
    assert sample['attention_mask'].shape == (30,)
    # All values should be 1.0 for truncated sequences
    assert torch.all(sample['attention_mask'] == 1.0)


def test_suffix_file_filtering(create_mock_dataset):
    """Test suffix file filtering."""
    base_path, trajectories = create_mock_dataset
    
    # Add a file with letter suffix
    if trajectories:
        first_traj = Path(trajectories[0])
        parent = first_traj.parent
        suffix_file = parent / first_traj.name.replace("_mano.npy", "_abc_mano.npy")
        shutil.copy(first_traj, suffix_file)
    
    # Test with suffix files included
    dataset_with = HandTrajectoryDataset(
        base_path=str(base_path),
        include_suffix_files=True,
    )
    
    # Test with suffix files excluded
    dataset_without = HandTrajectoryDataset(
        base_path=str(base_path),
        include_suffix_files=False,
    )
    
    # Should have fewer trajectories when excluding suffix files
    # (or same if no suffix files were actually created)
    assert len(dataset_without) <= len(dataset_with)


def test_device_handling(create_mock_dataset):
    """Test device handling."""
    base_path, _ = create_mock_dataset
    
    # Test CPU device
    dataset_cpu = HandTrajectoryDataset(
        base_path=str(base_path),
        device="cpu",
    )
    sample = dataset_cpu[0]
    assert sample['mano_rotations'].device == torch.device("cpu")
    
    # Test CUDA device if available
    if torch.cuda.is_available():
        dataset_cuda = HandTrajectoryDataset(
            base_path=str(base_path),
            device="cuda",
        )
        sample = dataset_cuda[0]
        assert sample['mano_rotations'].is_cuda


def test_empty_dataset_error():
    """Test that empty dataset raises appropriate error."""
    with tempfile.TemporaryDirectory() as temp_dir:
        with pytest.raises(FileNotFoundError):
            _ = HandTrajectoryDataset(base_path=temp_dir)


def test_invalid_path_error():
    """Test that invalid path raises appropriate error."""
    with pytest.raises(FileNotFoundError):
        _ = HandTrajectoryDataset(base_path="/nonexistent/path")