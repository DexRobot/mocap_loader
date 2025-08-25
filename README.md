# Hand Trajectory Loader

A minimal, efficient PyTorch Dataset implementation for loading human hand motion capture trajectories.

## Installation

```bash
pip install -e .
```

## Quick Start

```python
from hand_trajectory_loader import HandTrajectoryDataset, create_dataloader

# Create dataset
dataset = HandTrajectoryDataset(
    base_path="/path/to/mocap/data",
    operators=["s01", "s02"],
    objects=["cube2"],
    manipulation_types=["01", "02", "03"],
    max_sequence_length=2048,  # Fixed length for batching
    device="cuda"
)

# Create dataloader
dataloader = create_dataloader(
    dataset,
    batch_size=32,
    num_workers=4,
    shuffle=True
)

# Training loop
for batch in dataloader:
    mano_rotations = batch['mano_rotations']      # [B, T, 15, 3] MANO joint rotations (15 joints × 3 axis-angle)
    mano_shape = batch['mano_shape']              # [B, T, 10] Shape params
    mano_translation = batch['mano_translation']  # [B, T, 3] Translation
    mano_global_rotation = batch['mano_global_rotation']  # [B, T, 3] Global rotation
    object_pose = batch['object_pose']            # [B, T, 6] Object pose (position + axis-angle)
    attention_mask = batch['attention_mask']      # [B, T] Binary mask
    
    # If you need to feed to MANO model (expects flat format):
    # mano_input = mano_rotations.view(B, T, -1)  # Flatten to [B, T, 45]
    
    # ... training code
```

## Dataset Structure

```
base_path/
├── s01/                    # Operator ID
│   ├── cube2/             # Object
│   │   ├── cube2_01_001/  # {object}_{manipulation_type}_{sequence}
│   │   │   └── cube2_01_001_mano.npy
│   │   └── ...
│   └── cylinder/
└── s02/
    └── ...
```

### NPY File Format

Each `.npy` file contains a dictionary with:
- `verts`: `[T, 778, 3]` - Hand vertices
- `joints`: `[T, 21, 3]` - Hand joints
- `obj_pose`: `[T, 6]` - Object pose (position + axis-angle rotation)
- `raw_hand_data`: Dictionary containing:
  - `pose`: `[T, 45/48]` - MANO pose parameters (raw flat format)
  - `global_translation`: `[T, 3]` - Global translation
  - `global_rotation`: `[T, 3]` - Global rotation (axis-angle)
  - `shape`: `[10]` - Shape parameters
- `timestamp`: `[T]` - Time stamps

### Dataset Output Format

The dataset returns tensors with the following structure:
- `mano_rotations`: `[T, 15, 3]` - MANO joint rotations (15 joints × 3 axis-angle parameters)
- `mano_shape`: `[T, 10]` - MANO shape parameters
- `mano_translation`: `[T, 3]` - Global translation
- `mano_global_rotation`: `[T, 3]` - Global rotation (axis-angle)
- `object_pose`: `[T, 6]` - Object pose (position + axis-angle rotation)
- `attention_mask`: `[T]` - Binary mask for valid frames

Note: The `mano_rotations` are reshaped from the raw flat format `[T, 45]` to structured format `[T, 15, 3]` for clarity. When feeding to MANO model, flatten back using `.view(B, T, -1)`.

## Attention Masks

The dataset automatically generates attention masks for padded sequences:

```python
# Attention mask values:
# - 1.0 for real data frames
# - 0.0 for padded frames

# Use in loss computation
loss = criterion(predictions, targets)
loss = loss * attention_mask.unsqueeze(-1)  # Mask padded positions
loss = loss.sum() / attention_mask.sum()    # Average over real positions only
```

## RL Buffer Support

For parallel RL environments:

```python
from hand_trajectory_loader.rl_buffer import RLTrajectoryBuffer

# Create RL buffer
buffer = RLTrajectoryBuffer(
    dataset=dataset,
    num_envs=1024,              # Number of parallel environments
    max_trajectory_length=300,   # Max trajectory length
    device="cuda"
)

# Training loop
for step in range(num_steps):
    # Get current observations (pure GPU operation)
    obs, dones = buffer.step(auto_reset=True)
    
    # Use observations with your policy
    hand_pose = obs['hand_pose']      # [1024, 48]
    hand_trans = obs['hand_trans']    # [1024, 3] 
    object_pose = obs['object_pose']  # [1024, 6]
```

## Testing

```bash
# Run all tests
pytest

# Run specific test file
pytest tests/test_dataset.py
```

## License

MIT