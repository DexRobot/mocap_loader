# MANO Mocap Dataset PyTorch Loader

A minimal, efficient PyTorch Dataset implementation for loading MANO hand motion capture trajectories. This package provides a standard PyTorch interface for the MANO manipulation dataset, enabling parallel loading and seamless integration with training pipelines.

## Features

- ✅ Standard `torch.utils.data.Dataset` interface
- ✅ Parallel data loading with multiple workers
- ✅ Efficient trajectory discovery and filtering
- ✅ LRU caching for frequently accessed trajectories
- ✅ Compatible with PyTorch ecosystem (Lightning, Ignite, etc.)

## Installation

```bash
pip install -e .
```

## Quick Start

```python
from mano_dataset import MANOTrajectoryDataset, create_dataloader

# Create dataset
dataset = MANOTrajectoryDataset(
    base_path="/path/to/mocap/data",
    collectors=["s01", "s02"],
    object_types=["cube2"],
    action_ids=["01", "02", "03"]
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
    hand_pose = batch['hand_pose']      # [B, T, 48]
    object_pose = batch['object_pose']  # [B, T, 7]
    # ... training code
```

## Dataset Structure

The dataset expects the following directory structure:

```
base_path/
├── s01/                    # Collector ID
│   ├── cube2/             # Object type
│   │   ├── cube2_01_001/  # {object}_{action}_{sequence}
│   │   │   └── cube2_01_001_mano.npy
│   │   └── ...
│   └── cylinder/
└── s02/
    └── ...
```

## Development

See [PRD.md](PRD.md) for detailed technical specifications and development roadmap.

## License

MIT