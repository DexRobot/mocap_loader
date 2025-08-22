"""Tests for batched metadata tensor functionality."""

import pytest
import torch
from pathlib import Path

from hand_trajectory_loader import HandTrajectoryDataset, RLTrajectoryBuffer


class TestMetadataTensors:
    """Test metadata tensor functionality in dataset."""
    
    @pytest.fixture
    def dataset(self):
        """Create a dataset with test data."""
        # This assumes test data exists - adjust path as needed
        base_path = Path("/data/hand_pose_data/mano_mocap")
        if not base_path.exists():
            pytest.skip(f"Test data not found at {base_path}")
        
        return HandTrajectoryDataset(
            base_path=str(base_path),
            operators=["s01"],  # Just one operator for testing
            objects=["cube2"],  # Just one object for testing
            max_sequence_length=512,
            verbose=False
        )
    
    def test_metadata_mappings_created(self, dataset):
        """Test that metadata mappings are created correctly."""
        # Check that mappings exist
        assert hasattr(dataset, 'operator_to_id')
        assert hasattr(dataset, 'object_to_id')
        assert hasattr(dataset, 'manipulation_to_id')
        
        # Check reverse mappings
        assert hasattr(dataset, 'id_to_operator')
        assert hasattr(dataset, 'id_to_object')
        assert hasattr(dataset, 'id_to_manipulation')
        
        # Check that mappings are consistent
        for op_str, op_id in dataset.operator_to_id.items():
            assert dataset.id_to_operator[op_id] == op_str
        
        for obj_str, obj_id in dataset.object_to_id.items():
            assert dataset.id_to_object[obj_id] == obj_str
        
        for manip_str, manip_id in dataset.manipulation_to_id.items():
            assert dataset.id_to_manipulation[manip_id] == manip_str
    
    def test_metadata_tensors_shape(self, dataset):
        """Test that metadata tensors have correct shape."""
        num_trajs = len(dataset)
        
        # Check tensor shapes
        assert dataset.operator_ids.shape == (num_trajs,)
        assert dataset.object_ids.shape == (num_trajs,)
        assert dataset.manipulation_ids.shape == (num_trajs,)
        assert dataset.trajectory_lengths.shape == (num_trajs,)
        
        # Check dtypes
        assert dataset.operator_ids.dtype == torch.long
        assert dataset.object_ids.dtype == torch.long
        assert dataset.manipulation_ids.dtype == torch.long
        assert dataset.trajectory_lengths.dtype == torch.long
    
    def test_getitem_includes_metadata_tensors(self, dataset):
        """Test that __getitem__ returns metadata tensors."""
        if len(dataset) == 0:
            pytest.skip("No trajectories in dataset")
        
        sample = dataset[0]
        
        # Check that metadata_tensors key exists
        assert 'metadata_tensors' in sample
        
        # Check that all metadata fields are present
        metadata_tensors = sample['metadata_tensors']
        assert 'operator_id' in metadata_tensors
        assert 'object_id' in metadata_tensors
        assert 'manipulation_id' in metadata_tensors
        assert 'trajectory_length' in metadata_tensors
        
        # Check that values are scalars
        assert metadata_tensors['operator_id'].dim() == 0
        assert metadata_tensors['object_id'].dim() == 0
        assert metadata_tensors['manipulation_id'].dim() == 0
        assert metadata_tensors['trajectory_length'].dim() == 0
    
    def test_metadata_consistency(self, dataset):
        """Test that tensor metadata is consistent with string metadata."""
        if len(dataset) == 0:
            pytest.skip("No trajectories in dataset")
        
        sample = dataset[0]
        
        # Get both metadata representations
        string_meta = sample['metadata']
        tensor_meta = sample['metadata_tensors']
        
        # Check consistency
        operator_id = tensor_meta['operator_id'].item()
        assert dataset.id_to_operator[operator_id] == string_meta['operator']
        
        object_id = tensor_meta['object_id'].item()
        assert dataset.id_to_object[object_id] == string_meta['object']
        
        manip_id = tensor_meta['manipulation_id'].item()
        assert dataset.id_to_manipulation[manip_id] == string_meta['manipulation_type']
    
    def test_get_metadata_batch(self, dataset):
        """Test batched metadata access."""
        if len(dataset) < 3:
            pytest.skip("Need at least 3 trajectories for batch test")
        
        # Test with tensor indices
        indices = torch.tensor([0, 1, 2])
        metadata_batch = dataset.get_metadata_batch(indices)
        
        # Check that all fields are present
        assert 'operator_ids' in metadata_batch
        assert 'object_ids' in metadata_batch
        assert 'manipulation_ids' in metadata_batch
        assert 'trajectory_lengths' in metadata_batch
        
        # Check shapes
        assert metadata_batch['operator_ids'].shape == (3,)
        assert metadata_batch['object_ids'].shape == (3,)
        assert metadata_batch['manipulation_ids'].shape == (3,)
        assert metadata_batch['trajectory_lengths'].shape == (3,)
        
        # Test with list indices
        indices_list = [0, 1, 2]
        metadata_batch_list = dataset.get_metadata_batch(indices_list)
        
        # Should get same results
        assert torch.equal(metadata_batch['operator_ids'], metadata_batch_list['operator_ids'])
    
    def test_trajectory_lengths_valid(self, dataset):
        """Test that trajectory lengths are within valid range."""
        if len(dataset) == 0:
            pytest.skip("No trajectories in dataset")
        
        # All lengths should be positive and <= max_sequence_length
        assert (dataset.trajectory_lengths > 0).all()
        assert (dataset.trajectory_lengths <= dataset.max_sequence_length).all()


class TestRLBufferMetadata:
    """Test metadata functionality in RL buffer."""
    
    @pytest.fixture
    def rl_buffer(self):
        """Create an RL buffer with test data."""
        base_path = Path("/data/hand_pose_data/mano_mocap")
        if not base_path.exists():
            pytest.skip(f"Test data not found at {base_path}")
        
        dataset = HandTrajectoryDataset(
            base_path=str(base_path),
            operators=["s01"],
            objects=["cube2"],
            max_sequence_length=512,
            verbose=False
        )
        
        if len(dataset) < 4:
            pytest.skip("Need at least 4 trajectories for RL buffer test")
        
        return RLTrajectoryBuffer(
            dataset=dataset,
            num_envs=4,
            device="cpu",
            verbose=False
        )
    
    def test_metadata_buffers_initialized(self, rl_buffer):
        """Test that metadata buffers are properly initialized."""
        # Check that metadata buffers exist
        assert 'metadata_operator_id' in rl_buffer.buffers
        assert 'metadata_object_id' in rl_buffer.buffers
        assert 'metadata_manipulation_id' in rl_buffer.buffers
        assert 'metadata_trajectory_length' in rl_buffer.buffers
        
        # Check shapes (should be [num_envs])
        assert rl_buffer.buffers['metadata_operator_id'].shape == (4,)
        assert rl_buffer.buffers['metadata_object_id'].shape == (4,)
        assert rl_buffer.buffers['metadata_manipulation_id'].shape == (4,)
        assert rl_buffer.buffers['metadata_trajectory_length'].shape == (4,)
        
        # Check dtypes
        assert rl_buffer.buffers['metadata_operator_id'].dtype == torch.long
        assert rl_buffer.buffers['metadata_object_id'].dtype == torch.long
        assert rl_buffer.buffers['metadata_manipulation_id'].dtype == torch.long
        assert rl_buffer.buffers['metadata_trajectory_length'].dtype == torch.long
    
    def test_metadata_in_observations(self, rl_buffer):
        """Test that metadata is included in observations."""
        obs = rl_buffer.get_current_observations()
        
        # Check that metadata fields are present
        assert 'metadata_operator_id' in obs
        assert 'metadata_object_id' in obs
        assert 'metadata_manipulation_id' in obs
        assert 'metadata_trajectory_length' in obs
        
        # Check shapes
        assert obs['metadata_operator_id'].shape == (4,)
        assert obs['metadata_object_id'].shape == (4,)
        assert obs['metadata_manipulation_id'].shape == (4,)
        assert obs['metadata_trajectory_length'].shape == (4,)
    
    def test_metadata_updates_on_reset(self, rl_buffer):
        """Test that metadata updates when environments are reset."""
        # Get initial metadata
        initial_obs = rl_buffer.get_current_observations()
        initial_operator_ids = initial_obs['metadata_operator_id'].clone()
        
        # Reset some environments
        env_ids_to_reset = torch.tensor([0, 2])
        rl_buffer.reset_envs(env_ids_to_reset)
        
        # Get new metadata
        new_obs = rl_buffer.get_current_observations()
        
        # Metadata for reset environments might have changed (depending on random sampling)
        # At minimum, they should be valid IDs
        dataset = rl_buffer.dataset
        for env_id in env_ids_to_reset:
            op_id = new_obs['metadata_operator_id'][env_id].item()
            assert 0 <= op_id < len(dataset.operator_to_id)
            
            obj_id = new_obs['metadata_object_id'][env_id].item()
            assert 0 <= obj_id < len(dataset.object_to_id)
            
            manip_id = new_obs['metadata_manipulation_id'][env_id].item()
            assert 0 <= manip_id < len(dataset.manipulation_to_id)
            
            traj_len = new_obs['metadata_trajectory_length'][env_id].item()
            assert 0 < traj_len <= dataset.max_sequence_length
        
        # Metadata for non-reset environments should not change
        non_reset_envs = [1, 3]
        for env_id in non_reset_envs:
            assert new_obs['metadata_operator_id'][env_id] == initial_obs['metadata_operator_id'][env_id]


if __name__ == "__main__":
    pytest.main([__file__, "-v"])