# Hand Trajectory Loader

A specialized PyTorch dataset for loading human hand manipulation trajectories, designed with two distinct data loading modes to serve different learning paradigms.

## Why Two Data Loading Modes?

This dataset provides two fundamentally different loading mechanisms because supervised learning and reinforcement learning have incompatible data access patterns:

### Mode 1: Standard PyTorch DataLoader (Supervised Learning)
Traditional supervised learning processes data in synchronized batches where all sequences advance together. This mode is ideal for tasks like trajectory prediction, behavior cloning, or motion analysis where you need the complete temporal context.

### Mode 2: Custom RL Buffer (Parallel RL Environments)  
Reinforcement learning with parallel environments requires:
- **Stateful tracking**: Each environment maintains its own position within a trajectory
- **Asynchronous resets**: When environment #5 completes its trajectory, only that specific trajectory should be replaced—not the entire batch
- **Persistent GPU memory**: All trajectories remain in GPU memory for efficient indexed access

The custom RL buffer addresses these requirements that standard DataLoaders cannot handle.

## Installation

```bash
pip install -e .
```

## Configuration

### Dataset Path

The dataset path can be configured in two ways:

1. **Environment Variable (Recommended)**: Set the `MANO_DATASET_PATH` environment variable:
   ```bash
   export MANO_DATASET_PATH=/path/to/mocap/data
   ```
   
2. **Direct Parameter**: Pass the path directly when creating the dataset:
   ```python
   dataset = HandTrajectoryDataset(base_path="/path/to/mocap/data")
   ```

If both are provided, the direct parameter takes precedence.

## Mode 1: Standard DataLoader for Supervised Learning

Ideal for tasks where you need complete trajectory sequences with temporal context:

```python
from hand_trajectory_loader import HandTrajectoryDataset, create_dataloader

# Create dataset (will use MANO_DATASET_PATH env var if base_path not provided)
dataset = HandTrajectoryDataset(
    base_path="/path/to/mocap/data",  # Optional if MANO_DATASET_PATH is set
    operators=["s01", "s02"],        # Filter by human operator
    objects=["cube2", "cylinder"],   # Filter by manipulated object  
    manipulation_types=["01", "02"], # Filter by manipulation strategy
    max_sequence_length=1024,        # Sequences padded/truncated to this length
    load_active_only=True,           # Load only frames with active manipulation
    device="cpu"                     # Keep on CPU for DataLoader
)

# Standard PyTorch DataLoader
dataloader = create_dataloader(
    dataset,
    batch_size=32,
    num_workers=4,
    shuffle=True
)

# Training loop (see examples/object_prediction.py)
for batch in dataloader:
    mano_rotations = batch['mano_rotations']      # [B, T, 15, 3] Hand joint rotations
    object_pose = batch['object_pose']            # [B, T, 6] Object 6D pose
    attention_mask = batch['attention_mask']      # [B, T] Marks valid vs padded frames
    fps = batch['fps']                            # [B] Frame rate for each trajectory
    
    # Forward pass through your model
    predictions = model(mano_rotations, object_pose)
    
    # Loss computation with attention mask to ignore padded frames
    loss = criterion(predictions, targets)
    loss = loss * attention_mask.unsqueeze(-1)
    loss = loss.sum() / attention_mask.sum()
```

## Mode 2: RL Buffer for Parallel Environments

Essential for reinforcement learning where each environment progresses independently:

```python
from hand_trajectory_loader.rl_buffer import RLTrajectoryBuffer

# Initialize buffer with persistent GPU storage
buffer = RLTrajectoryBuffer(
    dataset=dataset,
    num_envs=1024,              # Number of parallel environments
    max_trajectory_length=300,  # Shorter sequences for RL
    device="cuda"
)

# RL training loop (see examples/rl_training.py)
for step in range(num_steps):
    # Each environment at its own timestep
    obs, dones = buffer.step(auto_reset=True)
    
    # obs contains current frame for each environment
    mano_rotations = obs['mano_rotations']  # [1024, 15, 3]
    object_pose = obs['object_pose']        # [1024, 6]
    
    # Your policy network
    actions = policy(mano_rotations.flatten(1))
    
    # Physics simulation would go here
    # ...
    
    # Buffer automatically replaces only completed trajectories
    # Environment 5 might reset while others continue
```

### Why Custom RL Buffer?

Standard DataLoaders reset all sequences simultaneously—incompatible with RL's asynchronous nature. The custom buffer maintains independent trajectory positions and only replaces completed trajectories, enabling true parallel environment simulation.

## Dataset Organization

The dataset follows a hierarchical structure reflecting the data collection process:

```
base_path/
├── s01/                    # Operator (human subject)
│   ├── cube2/             # Object being manipulated
│   │   ├── cube2_01_001/  # {object}_{manipulation_type}_{sequence_id}
│   │   │   └── cube2_01_001_mano.npy
│   │   └── cube2_02_001/  # Same object, different manipulation strategy
│   └── cylinder/          # Different object
└── s02/                    # Different operator
```

### Key Attributes

- **Operator**: Human subject performing the manipulation (s01, s02, etc.)
- **Object**: Item being manipulated (cube2, cylinder, etc.)  
- **Manipulation Type**: Different strategies for manipulating the same object (01, 02, 03)

These attributes let you control data diversity—train on specific operator-object combinations or generalize across all variations.

## Handling Variable-Length Sequences

Real manipulation trajectories vary in length. The dataset provides two mechanisms:

### Padding with Attention Masks
Sequences are padded to `max_sequence_length` with attention masks distinguishing real data from padding:

```python
# attention_mask[t] = 1.0 for real data, 0.0 for padding

# Properly handle in loss computation
loss = criterion(predictions, targets)
loss = loss * attention_mask.unsqueeze(-1)  # Zero out padded positions
loss = loss.sum() / attention_mask.sum()     # Average only over real frames
```

### Active Data Range Loading
Most trajectories contain idle frames before/after actual manipulation. Enable `load_active_only=True` to load only meaningful frames:

```python
# Focus on manipulation, skip idle frames
dataset = HandTrajectoryDataset(
    base_path="/data",  # Optional if MANO_DATASET_PATH is set
    load_active_only=True,  # Load only active manipulation frames
    max_sequence_length=512  # Can use smaller buffers
)

# Reduces memory usage by 50-75% and accelerates training
```

## Data Format

### Input NPY Files
Each `.npy` file contains:
- `timestamp`: Array of datetime strings recording frame capture times
- `obj_pose`: `[T, 6]` - Object 6D pose (position + axis-angle)
- `raw_hand_data`: Dictionary with hand parameters
- `useful_data_start_frame`: Where manipulation begins
- `terminal_frame`: Where manipulation ends

### Output Tensors
The dataset provides consistently formatted tensors:
- `mano_rotations`: `[T, 15, 3]` - 15 hand joints × 3 axis-angle parameters
- `mano_shape`: `[T, 10]` - Hand shape parameters
- `mano_translation`: `[T, 3]` - Hand position
- `mano_global_rotation`: `[T, 3]` - Hand orientation
- `object_pose`: `[T, 6]` - Object 6D pose
- `attention_mask`: `[T]` - Valid frame indicator
- `fps`: Frame rate in Hz (typically 100 Hz)
- `time_offset`: Time offset in seconds when using active loading

### Timing Information
The dataset automatically:
- Parses datetime timestamps from NPY files
- Calculates FPS from timestamp differences (~100 Hz)
- Converts timestamps to relative seconds from trajectory start
- Provides time offsets when using `load_active_only=True`

Users can convert between frame indices and time using:
```python
time_in_seconds = frame_index / fps
frame_index = int(time_in_seconds * fps)
```

## Examples

See complete working examples:
- `examples/object_prediction.py` - Supervised learning for trajectory prediction
- `examples/rl_training.py` - Parallel RL environment training

## Testing

```bash
pytest                         # Run all tests
pytest tests/test_dataset.py   # Test standard DataLoader mode
pytest tests/test_rl_buffer.py # Test RL buffer mode
```

## License

MIT