"""Tests for the RLTrajectoryBuffer class."""

import pytest
import torch
import numpy as np
from pathlib import Path
from typing import Dict, Any

from hand_trajectory_loader import HandTrajectoryDataset
from hand_trajectory_loader.rl_buffer import RLTrajectoryBuffer


def create_mock_trajectory(
    sequence_length: int = 100,
    trajectory_id: str = "test_traj",
    operator_id: int = 0,
    object_id: int = 0,
    manipulation_id: int = 0
) -> Dict[str, Any]:
    """Create a mock trajectory for testing."""
    return {
        'mano_rotations': torch.randn(sequence_length, 15, 3),  # Structured format
        'mano_shape': torch.randn(sequence_length, 10),
        'mano_translation': torch.randn(sequence_length, 3),
        'mano_global_rotation': torch.randn(sequence_length, 3),
        'object_pose': torch.randn(sequence_length, 6),  # 6D: position + axis-angle
        'attention_mask': torch.ones(sequence_length),
        'sequence_length': sequence_length,
        'trajectory_id': trajectory_id,
        'metadata_tensors': {
            'operator_id': torch.tensor(operator_id),
            'object_id': torch.tensor(object_id),
            'manipulation_id': torch.tensor(manipulation_id),
            'trajectory_length': torch.tensor(sequence_length),
        }
    }


def create_mock_dataset(
    num_trajectories: int = 50,
    min_length: int = 50,
    max_length: int = 200,
    max_sequence_length: int = 300
) -> HandTrajectoryDataset:
    """Create a mock dataset for testing."""
    
    class MockDataset(HandTrajectoryDataset):
        def __init__(self):
            # Skip normal initialization
            self.max_sequence_length = max_sequence_length
            self.trajectories = []
            self.trajectory_paths = []
            
            # Create metadata tensors for compatibility
            self.operator_ids = torch.zeros(num_trajectories, dtype=torch.long)
            self.object_ids = torch.zeros(num_trajectories, dtype=torch.long)
            self.manipulation_ids = torch.zeros(num_trajectories, dtype=torch.long)
            self.trajectory_lengths = torch.zeros(num_trajectories, dtype=torch.long)
            self.fps_values = torch.full((num_trajectories,), 100.0, dtype=torch.float32)  # Mock 100 Hz
            self.time_offsets = torch.zeros(num_trajectories, dtype=torch.float32)
            
            # Create mock mappings
            self.operator_to_id = {'op0': 0, 'op1': 1}
            self.object_to_id = {'obj0': 0, 'obj1': 1}
            self.manipulation_to_id = {'manip0': 0, 'manip1': 1}
            self.id_to_operator = {v: k for k, v in self.operator_to_id.items()}
            self.id_to_object = {v: k for k, v in self.object_to_id.items()}
            self.id_to_manipulation = {v: k for k, v in self.manipulation_to_id.items()}
            
            # Create mock trajectories
            for i in range(num_trajectories):
                seq_len = np.random.randint(min_length, max_length + 1)
                # Vary metadata for diversity
                op_id = i % 2
                obj_id = i % 2
                manip_id = i % 2
                traj = create_mock_trajectory(seq_len, f"traj_{i}", op_id, obj_id, manip_id)
                self.trajectories.append(traj)
                self.trajectory_paths.append(f"mock_path_{i}")
                
                # Fill metadata tensors
                self.operator_ids[i] = op_id
                self.object_ids[i] = obj_id
                self.manipulation_ids[i] = manip_id
                self.trajectory_lengths[i] = min(seq_len, max_sequence_length)
        
        def __len__(self):
            return len(self.trajectories)
        
        def __getitem__(self, idx):
            traj = self.trajectories[idx]
            # Apply padding/truncation like real dataset
            result = {}
            seq_len = traj['sequence_length']
            
            if seq_len > self.max_sequence_length:
                # Truncate
                for key in ['mano_rotations', 'mano_shape', 'mano_translation', 'mano_global_rotation', 'object_pose']:
                    result[key] = traj[key][:self.max_sequence_length]
                result['attention_mask'] = torch.ones(self.max_sequence_length)
                result['sequence_length'] = self.max_sequence_length
            else:
                # Pad
                pad_len = self.max_sequence_length - seq_len
                for key in ['mano_rotations', 'mano_shape', 'mano_translation', 'mano_global_rotation', 'object_pose']:
                    if key == 'mano_rotations':
                        # Special padding for 3D tensor [T, 15, 3]
                        result[key] = torch.nn.functional.pad(
                            traj[key], (0, 0, 0, 0, 0, pad_len), mode='constant', value=0
                        )
                    else:
                        # Standard padding for 2D tensors [T, D]
                        result[key] = torch.nn.functional.pad(
                            traj[key], (0, 0, 0, pad_len), mode='constant', value=0
                        )
                result['attention_mask'] = torch.zeros(self.max_sequence_length)
                result['attention_mask'][:seq_len] = 1.0
                result['sequence_length'] = seq_len
            
            result['trajectory_id'] = traj['trajectory_id']
            result['metadata_tensors'] = traj['metadata_tensors']
            result['fps'] = 100.0  # Mock 100 Hz
            result['time_offset'] = 0.0
            return result
        
        def get_metadata_batch(self, indices):
            """Get metadata for multiple trajectories."""
            if isinstance(indices, list):
                indices = torch.tensor(indices, dtype=torch.long)
            return {
                'operator_ids': self.operator_ids[indices],
                'object_ids': self.object_ids[indices],
                'manipulation_ids': self.manipulation_ids[indices],
                'trajectory_lengths': self.trajectory_lengths[indices],
                'fps_values': self.fps_values[indices],
                'time_offsets': self.time_offsets[indices],
            }
    
    return MockDataset()


@pytest.fixture
def mock_dataset():
    """Fixture for mock dataset."""
    return create_mock_dataset(num_trajectories=50)


@pytest.fixture
def rl_buffer(mock_dataset):
    """Fixture for RLTrajectoryBuffer."""
    return RLTrajectoryBuffer(
        dataset=mock_dataset,
        num_envs=16,
        max_trajectory_length=300,
        device="cpu",
        verbose=False
    )


class TestRLTrajectoryBuffer:
    """Test suite for RLTrajectoryBuffer."""
    
    def test_initialization(self, mock_dataset):
        """Test buffer initialization."""
        num_envs = 32
        max_length = 300
        
        buffer = RLTrajectoryBuffer(
            dataset=mock_dataset,
            num_envs=num_envs,
            max_trajectory_length=max_length,
            device="cpu",
            verbose=False
        )
        
        # Check buffer shapes
        assert buffer.buffers['mano_rotations'].shape == (num_envs, max_length, 15, 3)  # Structured format
        assert buffer.buffers['mano_shape'].shape == (num_envs, max_length, 10)
        assert buffer.buffers['mano_translation'].shape == (num_envs, max_length, 3)
        assert buffer.buffers['mano_global_rotation'].shape == (num_envs, max_length, 3)
        assert buffer.buffers['object_pose'].shape == (num_envs, max_length, 6)
        assert buffer.buffers['attention_mask'].shape == (num_envs, max_length)
        
        # Check tracking tensors
        assert buffer.trajectory_lengths.shape == (num_envs,)
        assert buffer.current_timesteps.shape == (num_envs,)
        
        # Check all environments start at timestep 0
        assert torch.all(buffer.current_timesteps == 0)
        
        # Check all trajectory IDs are set
        assert len(buffer.trajectory_ids) == num_envs
        assert all(id != "" for id in buffer.trajectory_ids)
    
    def test_get_current_observations(self, rl_buffer):
        """Test getting current observations."""
        # Test without metadata (default behavior)
        obs = rl_buffer.get_current_observations()
        
        # Check returned keys - should NOT include metadata by default
        expected_keys = {'mano_rotations', 'mano_shape', 'mano_translation', 
                        'mano_global_rotation', 'object_pose', 'attention_mask'}
        assert set(obs.keys()) == expected_keys
        
        # Check shapes
        num_envs = rl_buffer.num_envs
        assert obs['mano_rotations'].shape == (num_envs, 15, 3)  # Structured format
        assert obs['mano_shape'].shape == (num_envs, 10)
        assert obs['mano_translation'].shape == (num_envs, 3)
        assert obs['mano_global_rotation'].shape == (num_envs, 3)
        assert obs['object_pose'].shape == (num_envs, 6)
        assert obs['attention_mask'].shape == (num_envs,)
        
        # Test with metadata explicitly requested
        obs_with_meta = rl_buffer.get_current_observations(include_metadata=True)
        expected_keys_with_meta = expected_keys | {
            'metadata_operator_id', 'metadata_object_id',
            'metadata_manipulation_id', 'metadata_trajectory_length',
            'metadata_fps', 'metadata_time_offset'
        }
        assert set(obs_with_meta.keys()) == expected_keys_with_meta
        
        # Check metadata shapes
        assert obs_with_meta['metadata_operator_id'].shape == (num_envs,)
        assert obs_with_meta['metadata_object_id'].shape == (num_envs,)
        assert obs_with_meta['metadata_manipulation_id'].shape == (num_envs,)
        assert obs_with_meta['metadata_trajectory_length'].shape == (num_envs,)
        
        # Check that observations are from timestep 0
        for env_idx in range(num_envs):
            assert torch.allclose(
                obs['mano_rotations'][env_idx],
                rl_buffer.buffers['mano_rotations'][env_idx, 0]
            )
    
    def test_get_current_metadata(self, rl_buffer):
        """Test the dedicated metadata access method."""
        metadata = rl_buffer.get_current_metadata()
        
        # Check returned keys (without 'metadata_' prefix for cleaner API)
        expected_keys = {'operator_id', 'object_id', 'manipulation_id', 'trajectory_length', 'fps', 'time_offset'}
        assert set(metadata.keys()) == expected_keys
        
        # Check shapes
        num_envs = rl_buffer.num_envs
        assert metadata['operator_id'].shape == (num_envs,)
        assert metadata['object_id'].shape == (num_envs,)
        assert metadata['manipulation_id'].shape == (num_envs,)
        assert metadata['trajectory_length'].shape == (num_envs,)
        
        # Check values are valid
        assert torch.all(metadata['trajectory_length'] > 0)
    
    def test_step_without_reset(self, rl_buffer):
        """Test stepping through trajectories."""
        initial_timesteps = rl_buffer.current_timesteps.clone()
        
        # Step forward
        obs, dones = rl_buffer.step(auto_reset=False)
        
        # Check timesteps advanced
        assert torch.all(rl_buffer.current_timesteps == initial_timesteps + 1)
        
        # Check observations shape
        assert obs['mano_rotations'].shape == (rl_buffer.num_envs, 15, 3)  # Structured format
        
        # Initially no environments should be done
        assert not dones.any()
        
        # Step until some trajectories finish
        max_steps = 300
        for _ in range(max_steps):
            obs, dones = rl_buffer.step(auto_reset=False)
            if dones.any():
                break
        
        # Some should be done by now
        assert dones.any()
    
    def test_step_with_auto_reset(self, rl_buffer):
        """Test automatic reset of done environments."""
        # Step until some environments are done
        done_count = 0
        for _ in range(500):
            obs, dones = rl_buffer.step(auto_reset=True)
            
            if dones.any():
                done_envs = torch.where(dones)[0]
                done_count += len(done_envs)
                
                # Check that done environments were reset
                for env_idx in done_envs:
                    assert rl_buffer.current_timesteps[env_idx] == 0
        
        # Should have had some resets
        assert done_count > 0
    
    def test_reset_specific_envs(self, rl_buffer):
        """Test resetting specific environments."""
        # Advance some environments
        for _ in range(10):
            rl_buffer.step(auto_reset=False)
        
        # Reset specific environments
        envs_to_reset = torch.tensor([0, 5, 10])
        old_traj_ids = [rl_buffer.trajectory_ids[i] for i in envs_to_reset.tolist()]
        
        rl_buffer.reset_envs(envs_to_reset)
        
        # Check reset environments are at timestep 0
        for env_idx in envs_to_reset:
            assert rl_buffer.current_timesteps[env_idx] == 0
        
        # Check non-reset environments maintained their timesteps
        for env_idx in range(rl_buffer.num_envs):
            if env_idx not in envs_to_reset.tolist():
                assert rl_buffer.current_timesteps[env_idx] == 10
        
        # Trajectory IDs might change (randomly sampled)
        # Just check they're still valid
        for env_idx in envs_to_reset:
            assert rl_buffer.trajectory_ids[env_idx] != ""
    
    def test_get_observations_at_timestep(self, rl_buffer):
        """Test getting observations at specific timestep."""
        timestep = 5
        obs = rl_buffer.get_observations_at_timestep(timestep)
        
        # Check shapes
        assert obs['mano_rotations'].shape == (rl_buffer.num_envs, 15, 3)  # Structured format
        
        # Check data matches buffer at that timestep
        for env_idx in range(rl_buffer.num_envs):
            expected_timestep = min(timestep, rl_buffer.trajectory_lengths[env_idx] - 1)
            assert torch.allclose(
                obs['mano_rotations'][env_idx],
                rl_buffer.buffers['mano_rotations'][env_idx, expected_timestep]
            )
    
    def test_trajectory_window(self, rl_buffer):
        """Test getting trajectory windows."""
        # Advance to middle of trajectories
        for _ in range(50):
            rl_buffer.step(auto_reset=False)
        
        # Test past window without metadata (default)
        window_size = 10
        window = rl_buffer.get_trajectory_window(
            window_size=window_size,
            centered=False
        )
        
        assert window['mano_rotations'].shape == (rl_buffer.num_envs, window_size, 15, 3)  # Structured format
        assert window['attention_mask'].shape == (rl_buffer.num_envs, window_size)
        # Metadata should not be included by default
        assert 'metadata_operator_id' not in window
        
        # Test centered window with metadata
        centered_window = rl_buffer.get_trajectory_window(
            window_size=11,
            centered=True,
            include_metadata=True
        )
        
        assert centered_window['mano_rotations'].shape == (rl_buffer.num_envs, 11, 15, 3)  # Structured format
        # Check metadata is included and has correct shape (1D, not windowed)
        assert 'metadata_operator_id' in centered_window
        assert centered_window['metadata_operator_id'].shape == (rl_buffer.num_envs,)
    
    def test_get_stats(self, rl_buffer):
        """Test getting buffer statistics."""
        stats = rl_buffer.get_stats()
        
        expected_keys = {'mean_progress', 'min_progress', 'max_progress',
                         'num_near_done', 'mean_timestep', 'mean_traj_length'}
        assert set(stats.keys()) == expected_keys
        
        # Initially all at timestep 0
        assert stats['mean_timestep'] == 0.0
        assert stats['mean_progress'] == 0.0
        
        # Step forward and check stats update
        for _ in range(10):
            rl_buffer.step(auto_reset=False)
        
        stats = rl_buffer.get_stats()
        assert stats['mean_timestep'] == 10.0
        assert stats['mean_progress'] > 0.0
    
    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
    def test_gpu_operations(self, mock_dataset):
        """Test GPU operations."""
        buffer = RLTrajectoryBuffer(
            dataset=mock_dataset,
            num_envs=64,
            max_trajectory_length=300,
            device="cuda",
            verbose=False
        )
        
        # Check buffers are on GPU
        assert buffer.buffers['mano_rotations'].device.type == "cuda"
        assert buffer.current_timesteps.device.type == "cuda"
        
        # Test operations stay on GPU
        obs = buffer.get_current_observations()
        assert obs['mano_rotations'].device.type == "cuda"
        
        # Step and check
        obs, dones = buffer.step()
        assert obs['mano_rotations'].device.type == "cuda"
        assert dones.device.type == "cuda"
    
    def test_variable_object_pose_dimensions(self, mock_dataset):
        """Test that buffer works correctly with 6D object poses."""
        # Modify dataset to return 6D object poses
        class MockDataset6D(HandTrajectoryDataset):
            def __init__(self, base_dataset):
                self.trajectories = base_dataset.trajectories
                self.max_sequence_length = base_dataset.max_sequence_length
                # Copy metadata attributes from base dataset
                self.operator_ids = base_dataset.operator_ids
                self.object_ids = base_dataset.object_ids
                self.manipulation_ids = base_dataset.manipulation_ids
                self.trajectory_lengths = base_dataset.trajectory_lengths
                self.operator_to_id = base_dataset.operator_to_id
                self.object_to_id = base_dataset.object_to_id
                self.manipulation_to_id = base_dataset.manipulation_to_id
                self.id_to_operator = base_dataset.id_to_operator
                self.id_to_object = base_dataset.id_to_object
                self.id_to_manipulation = base_dataset.id_to_manipulation
            
            def __len__(self):
                return len(self.trajectories)
            
            def __getitem__(self, idx):
                traj = self.trajectories[idx]
                result = {
                    'mano_rotations': traj['mano_rotations'][:self.max_sequence_length],
                    'mano_shape': traj['mano_shape'][:self.max_sequence_length],
                    'mano_translation': traj['mano_translation'][:self.max_sequence_length],
                    'mano_global_rotation': traj['mano_global_rotation'][:self.max_sequence_length],
                    'object_pose': traj['object_pose'][:self.max_sequence_length, :6],  # 6D
                    'attention_mask': traj['attention_mask'][:self.max_sequence_length],
                    'sequence_length': min(traj['sequence_length'], self.max_sequence_length),
                    'trajectory_id': traj['trajectory_id'],
                    'metadata_tensors': traj['metadata_tensors'],
                    'fps': 100.0,  # Mock 100 Hz
                    'time_offset': 0.0,
                }
                return result
            
            def get_metadata_batch(self, indices):
                """Get metadata for multiple trajectories."""
                if isinstance(indices, list):
                    indices = torch.tensor(indices, dtype=torch.long)
                return {
                    'operator_ids': self.operator_ids[indices],
                    'object_ids': self.object_ids[indices],
                    'manipulation_ids': self.manipulation_ids[indices],
                    'trajectory_lengths': self.trajectory_lengths[indices],
                    'fps_values': torch.full((len(indices),), 100.0, dtype=torch.float32),
                    'time_offsets': torch.zeros(len(indices), dtype=torch.float32),
                }
        
        dataset_6d = MockDataset6D(mock_dataset)
        
        # Should work fine with 6D poses (our new standard format)
        # Note: This test was previously expecting failure, but now 6D is correct
        try:
            buffer = RLTrajectoryBuffer(
                dataset=dataset_6d,
                num_envs=8,
                device="cpu",
                verbose=False
            )
            # Test that buffer works correctly with 6D object pose
            obs, done = buffer.step()
            assert obs['object_pose'].shape[-1] == 6, f"Expected 6D object pose, got {obs['object_pose'].shape[-1]}D"
        except Exception as e:
            pytest.fail(f"6D object pose should work correctly, but got error: {e}")
    
    def test_empty_reset(self, rl_buffer):
        """Test resetting with empty environment list."""
        empty_envs = torch.tensor([], dtype=torch.long)
        
        # Should not raise error
        rl_buffer.reset_envs(empty_envs)
        
        # Nothing should change
        assert torch.all(rl_buffer.current_timesteps == 0)
    
    def test_large_batch_reset(self, mock_dataset):
        """Test resetting large batches of environments."""
        num_envs = 1024
        buffer = RLTrajectoryBuffer(
            dataset=mock_dataset,
            num_envs=num_envs,
            device="cpu",
            verbose=False
        )
        
        # Reset all environments
        all_envs = torch.arange(num_envs)
        buffer.reset_envs(all_envs)
        
        # Check all reset
        assert torch.all(buffer.current_timesteps == 0)
        
        # Step and reset half
        for _ in range(10):
            buffer.step(auto_reset=False)
        
        half_envs = torch.arange(0, num_envs, 2)
        buffer.reset_envs(half_envs)
        
        # Check selective reset
        assert torch.all(buffer.current_timesteps[half_envs] == 0)
        assert torch.all(buffer.current_timesteps[half_envs + 1] == 10)