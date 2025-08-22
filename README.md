# MANO Mocap Dataset PyTorch Loader

A minimal, efficient PyTorch Dataset implementation for loading MANO hand motion capture trajectories. This package provides a standard PyTorch interface for the MANO manipulation dataset, enabling parallel loading and seamless integration with training pipelines.

## Features

- ✅ Standard `torch.utils.data.Dataset` interface
- ✅ Parallel data loading with multiple workers (>100 trajectories/second)
- ✅ Efficient trajectory discovery and filtering
- ✅ LRU caching for frequently accessed trajectories
- ✅ Compatible with PyTorch ecosystem (Lightning, Ignite, etc.)
- ✅ Support for variable and fixed-length sequences
- ✅ Comprehensive transform utilities for MANO parameters
- ✅ Memory-efficient shared loading across environments

## Installation

```bash
# Install from source
pip install -e .

# Install with development dependencies
pip install -e ".[dev]"

# Install with examples
pip install -e ".[examples]"
```

## Quick Start

```python
from mano_dataset import MANOTrajectoryDataset, create_dataloader

# Create dataset
dataset = MANOTrajectoryDataset(
    base_path="/path/to/mocap/data",
    operators=["s01", "s02"],
    objects=["cube2"],
    manipulation_types=["01", "02", "03"],
    max_sequence_length=2048,  # Fixed length for batching (default: 2048)
    device="cuda",
    cache_size=8192  # Cache all trajectories (default, ~71GB RAM)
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
    hand_pose = batch['hand_pose']      # [B, T, 48] MANO pose
    hand_shape = batch['hand_shape']    # [B, T, 10] Shape params
    hand_trans = batch['hand_trans']    # [B, T, 3] Translation
    hand_rot = batch['hand_rot']        # [B, T, 3] Rotation
    object_pose = batch['object_pose']  # [B, T, 6/7] Object pose
    attention_mask = batch['attention_mask']  # [B, T] Binary mask
    # ... training code
```

## Attention Masks for Padded Sequences

The dataset automatically generates attention masks to distinguish real data from padding:

```python
# Attention mask values:
# - 1.0 for real data frames
# - 0.0 for padded frames

# Use in loss computation to ignore padded frames
loss = criterion(predictions, targets)
loss = loss * attention_mask.unsqueeze(-1)  # Mask padded positions
loss = loss.sum() / attention_mask.sum()    # Average over real positions only

# Use with transformers
outputs = model(
    sequences, 
    attention_mask=batch['attention_mask']
)
```

## Dataset Structure

The dataset expects the following directory structure:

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
- `obj_pose`: `[T, 6/7]` - Object pose (position + rotation)
- `raw_hand_data`: Dictionary containing:
  - `pose`: `[T, 45/48]` - MANO pose parameters
  - `global_translation`: `[T, 3]` - Global translation
  - `global_rotation`: `[T, 3]` - Global rotation (axis-angle)
  - `shape`: `[10]` - Shape parameters (static or per-frame)
- `timestamp`: `[T]` - Time stamps
- (Optional) Raw data contains `useful_data_start_frame`, `terminal_frame` - exposed as `active_start_frame`, `active_end_frame` in API (frames where object manipulation is actively happening)

## Advanced Usage

### Transform Utilities

```python
from mano_dataset.transforms import (
    axis_angle_to_quaternion,
    mano_pose_to_joint_angles,
    apply_hand_rotation_offset
)

# Convert axis-angle to quaternion
hand_quat = axis_angle_to_quaternion(hand_rot)

# Convert MANO pose to 20 DOF joint angles
joint_angles = mano_pose_to_joint_angles(hand_pose.numpy())

# Apply coordinate system offset
hand_quat = apply_hand_rotation_offset(hand_quat)
```

### Dataset Splitting

```python
from mano_dataset.utils import split_dataset

# Split into train/val/test
splits = split_dataset(
    dataset,
    train_ratio=0.7,
    val_ratio=0.15,
    test_ratio=0.15,
    seed=42
)

train_loader = create_dataloader(splits['train'])
val_loader = create_dataloader(splits['val'])
```

### Manipulation-Balanced Sampling

```python
from mano_dataset.utils import create_manipulation_balanced_sampler

# Create balanced sampler
sampler = create_manipulation_balanced_sampler(
    dataset,
    samples_per_manipulation=10
)

# Use with dataloader
loader = torch.utils.data.DataLoader(
    dataset,
    batch_size=4,
    sampler=sampler
)
```

## Reinforcement Learning Support

The dataset includes an asynchronous trajectory buffer designed for parallel RL environments like Isaac Gym.

### RLTrajectoryBuffer

The `RLTrajectoryBuffer` manages persistent GPU buffers for N parallel environments, enabling efficient trajectory access without CPU-GPU transfers during training.

```python
from mano_dataset import MANOTrajectoryDataset
from mano_dataset.rl_buffer import RLTrajectoryBuffer

# Initialize dataset
dataset = MANOTrajectoryDataset(
    base_path="/path/to/data",
    max_sequence_length=300
)

# Create RL buffer for parallel environments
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
    object_pose = obs['object_pose']  # [1024, 7]
    
    # Buffer automatically handles asynchronous resets
    # Only done environments get new trajectories
```

### Key Features

- **Persistent GPU Memory**: All trajectories stay in GPU memory
- **Asynchronous Reset**: Individual environments reset when done (not batch-synchronous)
- **Efficient Indexing**: Pure GPU gather operations for current timesteps
- **Temporal Windows**: Support for observation windows (past/future frames)
- **Automatic Management**: Handles trajectory replacement transparently

### Advanced Usage

```python
# Get temporal context window
window = buffer.get_trajectory_window(
    window_size=10,     # 10 past frames
    centered=False      # Past observations only
)
# window['hand_pose'] shape: [num_envs, 10, 48]

# Get specific timestep for all envs
obs_t50 = buffer.get_observations_at_timestep(timestep=50)

# Manual environment reset
specific_envs = torch.tensor([0, 5, 10])
buffer.reset_envs(specific_envs)

# Get buffer statistics
stats = buffer.get_stats()
print(f"Mean progress: {stats['mean_progress']:.2%}")
```

### Performance

Benchmarked on NVIDIA RTX GPU:
- **Stepping**: >1M environment steps/second (1024 envs)
- **Reset**: <5ms for batch of 100 environments
- **Memory**: ~1.2GB for 1024 envs × 300 timesteps
- **GPU Transfer**: Zero during normal operation

See [examples/rl_training.py](examples/rl_training.py) for complete example.

## Migration from BatchMocapDataLoader

See [examples/migration.py](examples/migration.py) for detailed migration guide.

### Key Differences

| Old (BatchMocapDataLoader) | New (MANOTrajectoryDataset) |
|---------------------------|------------------------------|
| Custom loading logic | Standard PyTorch Dataset |
| Single-threaded | Multi-worker parallel loading |
| Manual cache management | Automatic LRU caching |
| Separate trajectory manager | Use dataset subsets |
| Returns numpy arrays | Returns PyTorch tensors |

## Testing

```bash
# Run all tests
pytest

# Run specific test file
pytest tests/test_dataset.py

# Run with coverage
pytest --cov=mano_dataset

# Run benchmarks
python tests/benchmark.py

# Skip slow tests
pytest -m "not slow"
```

## Performance

Benchmarked on a standard workstation:
- **Dataset Creation**: ~1000 trajectories/second discovery
- **Single Access**: <5ms cached, <50ms cold
- **Parallel Loading**: >100 trajectories/second with 4 workers
- **Memory Usage**: ~8.8MB per cached trajectory (avg ~940 timesteps)
- **Cache Size**: Default 8192 (caches all trajectories, ~71GB RAM)
- **Transform Speed**: >1000 frames/second for MANO conversions

## Examples

- [basic_usage.py](examples/basic_usage.py) - Simple loading and iteration
- [training_loop.py](examples/training_loop.py) - Integration with training pipeline
- [migration.py](examples/migration.py) - Migration from old loader

## Development

See [PRD.md](PRD.md) for detailed technical specifications and development roadmap.

### Project Structure

```
mano_mocap_dataset/
├── mano_dataset/
│   ├── __init__.py
│   ├── dataset.py       # Main Dataset class
│   ├── transforms.py    # Conversion utilities
│   └── utils.py         # Helper functions
├── examples/            # Usage examples
├── tests/              # Test suite
├── setup.py
└── requirements.txt
```

## License

MIT