# Feature: Batched Metadata Access

**Priority**: Medium  
**Effort**: Low (1-2 hours)  
**Impact**: Medium - Improves training efficiency and enables conditional policies

## Problem

Current metadata is stored as dictionaries per trajectory:
- In batches, becomes a list of dicts (inefficient to process)
- Can't easily filter/condition on metadata during training
- No tensor representation for neural network conditioning

## Use Cases

1. **Conditional policies**: Condition on operator ID, object type, or manipulation type
2. **Curriculum learning**: Sample easier manipulation types first
3. **Analysis**: Track performance per manipulation type
4. **Multi-task learning**: Different objectives per manipulation type

## Solution

Convert metadata to tensor representation during dataset initialization:

```python
class HandTrajectoryDataset(Dataset):
    def __init__(self, ...):
        # ... existing code ...
        
        # Build metadata tensors after trajectory discovery
        self._build_metadata_tensors()
    
    def _build_metadata_tensors(self):
        """Convert string metadata to integer IDs for tensor representation."""
        
        # Create mappings
        self.operator_to_id = {}
        self.object_to_id = {}
        self.manipulation_to_id = {}
        
        # Build unique mappings
        for info in self.trajectory_info:
            if info['operator'] not in self.operator_to_id:
                self.operator_to_id[info['operator']] = len(self.operator_to_id)
            if info['object'] not in self.object_to_id:
                self.object_to_id[info['object']] = len(self.object_to_id)
            if info['manipulation_type'] not in self.manipulation_to_id:
                self.manipulation_to_id[info['manipulation_type']] = len(self.manipulation_to_id)
        
        # Create reverse mappings for decoding
        self.id_to_operator = {v: k for k, v in self.operator_to_id.items()}
        self.id_to_object = {v: k for k, v in self.object_to_id.items()}
        self.id_to_manipulation = {v: k for k, v in self.manipulation_to_id.items()}
        
        # Pre-compute tensor of all metadata
        num_trajs = len(self.trajectory_info)
        self.metadata_tensor = torch.zeros((num_trajs, 3), dtype=torch.long)
        
        for idx, info in enumerate(self.trajectory_info):
            self.metadata_tensor[idx, 0] = self.operator_to_id[info['operator']]
            self.metadata_tensor[idx, 1] = self.object_to_id[info['object']]
            self.metadata_tensor[idx, 2] = self.manipulation_to_id[info['manipulation_type']]
    
    def __getitem__(self, idx: int):
        # ... existing code ...
        
        # Add tensor metadata
        processed['metadata_tensor'] = self.metadata_tensor[idx]  # [3] tensor
        
        # Keep string metadata for compatibility
        processed['metadata'] = self.trajectory_info[idx]
        
        return processed
    
    def get_metadata_batch(self, indices: torch.Tensor) -> torch.Tensor:
        """Get metadata tensors for multiple trajectories.
        
        Args:
            indices: [N] tensor of trajectory indices
            
        Returns:
            [N, 3] tensor of (operator_id, object_id, manipulation_id)
        """
        return self.metadata_tensor[indices]
```

## Usage in Training

```python
# In your model
class ConditionalPolicy(nn.Module):
    def __init__(self, num_operators, num_objects, num_manipulations):
        super().__init__()
        
        # Embeddings for metadata
        self.operator_embed = nn.Embedding(num_operators, 32)
        self.object_embed = nn.Embedding(num_objects, 32)
        self.manipulation_embed = nn.Embedding(num_manipulations, 32)
        
        # Policy network
        self.policy = nn.Sequential(...)
    
    def forward(self, hand_pose, metadata_tensor):
        # Extract metadata
        operator_ids = metadata_tensor[:, 0]
        object_ids = metadata_tensor[:, 1]
        manipulation_ids = metadata_tensor[:, 2]
        
        # Get embeddings
        operator_emb = self.operator_embed(operator_ids)
        object_emb = self.object_embed(object_ids)
        manipulation_emb = self.manipulation_embed(manipulation_ids)
        
        # Concatenate with hand pose
        features = torch.cat([
            hand_pose, 
            operator_emb, 
            object_emb, 
            manipulation_emb
        ], dim=-1)
        
        return self.policy(features)

# Training loop
for batch in dataloader:
    hand_pose = batch['hand_pose']
    metadata = batch['metadata_tensor']  # [B, 3] tensor
    
    # Conditional policy
    actions = policy(hand_pose, metadata)
    
    # Can also filter/analyze by metadata
    cube_mask = (metadata[:, 1] == dataset.object_to_id['cube2'])
    cube_loss = loss[cube_mask].mean()
```

## For RL Buffer Integration

```python
class RLTrajectoryBuffer:
    def __init__(self, ...):
        # ... existing code ...
        
        # Metadata buffer
        self.metadata_buffer = torch.zeros(
            (num_envs, 3), 
            dtype=torch.long, 
            device=device
        )
    
    def reset_envs(self, env_ids: torch.Tensor):
        # ... existing code ...
        
        # Update metadata for reset envs
        metadata_batch = self.dataset.get_metadata_batch(traj_indices)
        self.metadata_buffer[env_ids] = metadata_batch.to(self.device)
    
    def get_current_observations(self):
        obs = super().get_current_observations()
        obs['metadata'] = self.metadata_buffer  # [N, 3]
        return obs
```

## Benefits

1. **Efficient batched access**: Single tensor operation instead of list manipulation
2. **Neural network ready**: Direct embedding lookup for conditioning
3. **Fast filtering**: Boolean indexing on tensor columns
4. **Backward compatible**: Still provides string metadata dict

## Testing

```python
def test_metadata_tensors():
    dataset = HandTrajectoryDataset(base_path="/data")
    
    # Check mappings
    assert 'cube2' in dataset.object_to_id
    assert dataset.id_to_object[0] in ['cube2', 'cylinder', ...]
    
    # Check tensor shape
    batch = dataset[0]
    assert batch['metadata_tensor'].shape == (3,)
    
    # Check batched access
    indices = torch.tensor([0, 1, 2])
    metadata_batch = dataset.get_metadata_batch(indices)
    assert metadata_batch.shape == (3, 3)
    
    # Verify consistency with string metadata
    assert batch['metadata']['operator'] == \
           dataset.id_to_operator[batch['metadata_tensor'][0].item()]
```