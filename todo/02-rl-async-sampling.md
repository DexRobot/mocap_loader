# Feature: Asynchronous Trajectory Sampling for RL

**Priority**: Critical for RL  
**Effort**: Medium (3-4 hours)  
**Impact**: High - Core requirement for parallel RL environments

## Problem

RL environments need:
1. **Persistent batch of trajectories in GPU memory** (for efficient access)
2. **Asynchronous replacement** when individual environments finish
3. **Efficient gather-based access** to current timestep for each environment

Current dataset/DataLoader assumes synchronous batch replacement (all trajectories replaced together).

## The Real Issue

In RL with N parallel environments:
- Each env progresses through its trajectory at potentially different speeds
- When env #5 finishes, we need to load ONE new trajectory (not replace all N)
- All N trajectories stay in GPU memory, accessed via indexing
- This is fundamentally different from supervised learning's batch iteration

## Solution

Create an RL-specific wrapper that manages persistent trajectory buffers:

```python
class RLTrajectoryBuffer:
    """Manages a persistent buffer of trajectories for RL environments.
    
    Keeps N trajectories in GPU memory, replacing them individually as needed.
    """
    
    def __init__(
        self, 
        dataset: MANOTrajectoryDataset,
        num_envs: int,
        max_trajectory_length: int,
        device: str = "cuda"
    ):
        self.dataset = dataset
        self.num_envs = num_envs
        self.max_length = max_trajectory_length
        self.device = device
        
        # Pre-allocate GPU buffers for all trajectories
        self.hand_pose_buffer = torch.zeros(
            (num_envs, max_trajectory_length, 48), 
            device=device
        )
        self.hand_trans_buffer = torch.zeros(
            (num_envs, max_trajectory_length, 3), 
            device=device
        )
        self.hand_rot_buffer = torch.zeros(
            (num_envs, max_trajectory_length, 3), 
            device=device
        )
        self.object_pose_buffer = torch.zeros(
            (num_envs, max_trajectory_length, 7), 
            device=device
        )
        
        # Track actual lengths and current positions
        self.trajectory_lengths = torch.zeros(num_envs, dtype=torch.long, device=device)
        self.current_timesteps = torch.zeros(num_envs, dtype=torch.long, device=device)
        
        # Initialize with random trajectories
        self.reset_envs(torch.arange(num_envs))
    
    def reset_envs(self, env_ids: torch.Tensor):
        """Load new trajectories for specified environments (VECTORIZED).
        
        This is the KEY difference from DataLoader - we only replace specific envs.
        """
        if len(env_ids) == 0:
            return
        
        # Sample new trajectory indices for all envs at once
        traj_indices = torch.randint(0, len(self.dataset), (len(env_ids),))
        
        # Batch load trajectories
        trajectories = []
        for traj_idx in traj_indices:
            trajectories.append(self.dataset[traj_idx.item()])
        
        # Find max length in this batch for efficient copying
        batch_max_len = max(
            min(traj['sequence_length'], self.max_length) 
            for traj in trajectories
        )
        
        # Prepare batch tensors on CPU first
        batch_hand_pose = torch.zeros((len(env_ids), batch_max_len, 48))
        batch_hand_trans = torch.zeros((len(env_ids), batch_max_len, 3))
        batch_hand_rot = torch.zeros((len(env_ids), batch_max_len, 3))
        batch_object_pose = torch.zeros((len(env_ids), batch_max_len, 7))
        batch_lengths = torch.zeros(len(env_ids), dtype=torch.long)
        
        # Fill batch tensors
        for i, traj in enumerate(trajectories):
            length = min(traj['sequence_length'], self.max_length)
            batch_hand_pose[i, :length] = traj['hand_pose'][:length]
            batch_hand_trans[i, :length] = traj['hand_trans'][:length]
            batch_hand_rot[i, :length] = traj['hand_rot'][:length]
            batch_object_pose[i, :length] = traj['object_pose'][:length]
            batch_lengths[i] = length
        
        # Single vectorized copy to GPU buffers
        self.hand_pose_buffer[env_ids, :batch_max_len] = batch_hand_pose.to(self.device)
        self.hand_trans_buffer[env_ids, :batch_max_len] = batch_hand_trans.to(self.device)
        self.hand_rot_buffer[env_ids, :batch_max_len] = batch_hand_rot.to(self.device)
        self.object_pose_buffer[env_ids, :batch_max_len] = batch_object_pose.to(self.device)
        
        # Reset tracking (vectorized)
        self.trajectory_lengths[env_ids] = batch_lengths.to(self.device)
        self.current_timesteps[env_ids] = 0
    
    def get_current_observations(self) -> Dict[str, torch.Tensor]:
        """Get current timestep for all environments using gather.
        
        This is efficient GPU indexing - no CPU-GPU transfer!
        """
        # Create gather indices
        env_indices = torch.arange(self.num_envs, device=self.device)
        time_indices = self.current_timesteps
        
        # Efficient GPU gather
        current_obs = {
            'hand_pose': self.hand_pose_buffer[env_indices, time_indices],  # [N, 48]
            'hand_trans': self.hand_trans_buffer[env_indices, time_indices],  # [N, 3]
            'hand_rot': self.hand_rot_buffer[env_indices, time_indices],  # [N, 3]
            'object_pose': self.object_pose_buffer[env_indices, time_indices],  # [N, 7]
        }
        
        return current_obs
    
    def step(self) -> Tuple[Dict[str, torch.Tensor], torch.Tensor]:
        """Advance timesteps and handle resets."""
        # Get current observations
        obs = self.get_current_observations()
        
        # Advance timesteps
        self.current_timesteps += 1
        
        # Check which envs are done
        done_mask = self.current_timesteps >= self.trajectory_lengths
        
        # Asynchronously reset done environments (vectorized)
        if done_mask.any():
            done_envs = torch.where(done_mask)[0]
            self.reset_envs(done_envs)
        
        return obs, done_mask
```

## Alternative: Fully Vectorized with Padding

If we want to avoid the Python loop entirely, we can load all trajectories and use masking:

```python
def reset_envs_fully_vectorized(self, env_ids: torch.Tensor):
    """Fully vectorized version - trades memory for speed."""
    if len(env_ids) == 0:
        return
    
    # Sample trajectory indices
    traj_indices = torch.randint(0, len(self.dataset), (len(env_ids),))
    
    # Load ALL data at once (may use more memory)
    # This assumes dataset can return batches directly
    batch = self.dataset.get_batch(traj_indices)  # Would need to implement this
    
    # Direct tensor assignment (fully vectorized)
    self.hand_pose_buffer[env_ids] = batch['hand_pose'].to(self.device)
    self.hand_trans_buffer[env_ids] = batch['hand_trans'].to(self.device)
    self.hand_rot_buffer[env_ids] = batch['hand_rot'].to(self.device)
    self.object_pose_buffer[env_ids] = batch['object_pose'].to(self.device)
    
    self.trajectory_lengths[env_ids] = batch['sequence_length'].to(self.device)
    self.current_timesteps[env_ids] = 0
```

## Usage with Isaac Gym

```python
# Initialize once
dataset = MANOTrajectoryDataset(base_path="/data")
buffer = RLTrajectoryBuffer(
    dataset=dataset,
    num_envs=1024,
    max_trajectory_length=300,
    device="cuda"
)

# Training loop
for step in range(1000000):
    # Get observations (pure GPU operation)
    obs, dones = buffer.step()
    
    # Your RL policy
    actions = policy(obs)
    
    # Physics simulation
    env.step(actions)
    
    # Buffer automatically handles asynchronous resets
```

## Key Design Choices

1. **Batched CPU loading**: Load multiple trajectories together, then single GPU transfer
2. **Vectorized buffer updates**: No Python loops over env_ids
3. **GPU-only stepping**: After reset, all operations stay on GPU
4. **Memory vs Speed tradeoff**: Can choose between partially or fully vectorized reset

## Performance Considerations

- **Batched resets**: If many envs finish simultaneously, they're all reset in one batch
- **Minimal GPU transfers**: One transfer per reset batch, not per environment
- **Cache friendly**: Dataset's LRU cache still helps with repeated trajectories