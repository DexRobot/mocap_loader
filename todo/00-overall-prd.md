# Product Requirements Document: MANO Mocap Dataset PyTorch Loader

**Status**: Initial implementation complete. See numbered todo items for planned improvements.

## Executive Summary

This repository provides a minimal, production-ready PyTorch Dataset implementation for loading MANO hand motion capture trajectories. It replaces the existing monolithic custom loader with a standard PyTorch DataLoader interface, enabling parallel loading, memory efficiency, and seamless integration with training pipelines.

## Problem Statement

The current implementation has critical issues:
- **Custom loading logic** instead of PyTorch's optimized DataLoader
- **No parallel loading** - single-threaded I/O bottlenecks training
- **Inefficient caching** - repeated `hasattr` checks and poor LRU implementation
- **Tight coupling** - loader mixed with trajectory management logic
- **No standard interface** - incompatible with PyTorch ecosystem tools

## Solution Overview

A clean PyTorch Dataset implementation that:
1. Implements `torch.utils.data.Dataset` interface
2. Supports parallel data loading with multiple workers
3. Provides efficient trajectory discovery and loading
4. Maintains compatibility with existing data format

## Technical Specifications

### Data Format

**Directory Structure:**
```
base_path/
├── s01/                    # Operator ID
│   ├── cube2/             # Object
│   │   ├── cube2_01_001/  # {object}_{manipulation_type}_{sequence}
│   │   │   └── cube2_01_001_mano.npy
│   │   ├── cube2_01_002/
│   │   │   └── cube2_01_002_mano.npy
│   │   └── ...
│   └── cylinder/
└── s02/
    └── ...
```

**NPY File Contents:**
```python
{
    "verts": np.ndarray,           # [T, 778, 3] Hand vertices
    "joints": np.ndarray,          # [T, 21, 3] Hand joints
    "obj_pose": np.ndarray,        # [T, 6] Object pose (pos + axis-angle)
    "raw_hand_data": {
        "pose": np.ndarray,        # [T, 48] MANO pose params
        "global_translation": np.ndarray,  # [T, 3]
        "global_rotation": np.ndarray,     # [T, 3]
        "shape": np.ndarray,       # [10] Shape params (static)
    },
    "timestamp": np.ndarray,       # [T] Time stamps
}
```

### Core API Design

```python
class HandTrajectoryDataset(torch.utils.data.Dataset):
    """PyTorch Dataset for MANO manipulation trajectories."""
    
    def __init__(
        self,
        base_path: str,
        operators: List[str] = None,  # e.g., ["s01", "s02"]
        objects: List[str] = None,  # e.g., ["cube2", "cylinder"]
        manipulation_types: List[str] = None,    # e.g., ["01", "02", "03"]
        sequence_length: int = None,     # Truncate/pad to fixed length
        device: str = "cpu"
    )
    
    def __len__(self) -> int:
        """Return number of trajectories."""
        
    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        """
        Returns:
            {
                'hand_pose': Tensor[T, 48],      # MANO pose parameters
                'hand_shape': Tensor[10],        # MANO shape parameters
                'hand_trans': Tensor[T, 3],      # Global translation
                'hand_rot': Tensor[T, 3],        # Global rotation
                'object_pose': Tensor[T, 6],     # Position + axis-angle
                'trajectory_id': str,            # Unique trajectory identifier
                'metadata': Dict                 # Manipulation type, operator, etc.
            }
        """
```

### Minimal Implementation Scope

**Phase 1 - Core Dataset (Week 1)**
- Basic Dataset class with trajectory discovery
- Simple file loading without caching
- Fixed-length sequence support (truncate/pad)
- Basic metadata tracking

**Phase 2 - Optimization (Week 2)**
- Simple LRU cache (using `functools.lru_cache`)
- Lazy loading of trajectory data
- Memory-mapped file support for large datasets

**Out of Scope for Initial Release:**
- Data augmentation/transforms
- Complex sampling strategies
- Visualization utilities
- Data validation/preprocessing

### Implementation Details

#### Trajectory Discovery
```python
def _discover_trajectories(self) -> List[Path]:
    """Discover all valid trajectory files."""
    trajectories = []
    
    for collector in self.collectors or ['*']:
        for obj_type in self.object_types or ['*']:
            for action_id in self.action_ids or ['*']:
                pattern = f"{collector}/{obj_type}/{obj_type}_{action_id}_*/
                         *_mano.npy"
                trajectories.extend(self.base_path.glob(pattern))
    
    return sorted(trajectories)
```

#### Efficient Loading
```python
@functools.lru_cache(maxsize=100)
def _load_trajectory_cached(self, path: str) -> Dict:
    """Load and cache trajectory data."""
    data = np.load(path, allow_pickle=True).item()
    
    # Convert to tensors
    return {
        'hand_pose': torch.from_numpy(data['raw_hand_data']['pose']),
        'hand_shape': torch.from_numpy(data['raw_hand_data']['shape']),
        'object_pose': torch.from_numpy(data['obj_pose']),
        # ... other fields
    }
```

#### DataLoader Integration
```python
def create_dataloader(
    dataset: HandTrajectoryDataset,
    batch_size: int = 32,
    num_workers: int = 4,
    shuffle: bool = True,
    pin_memory: bool = True
) -> DataLoader:
    """Create optimized DataLoader."""
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=pin_memory,
        persistent_workers=True
    )
```

## Repository Structure

```
mano_mocap_dataset/
├── README.md
├── setup.py
├── requirements.txt
├── mano_dataset/
│   ├── __init__.py
│   ├── dataset.py         # Main Dataset implementation
│   └── utils.py           # Helper functions
├── examples/
│   ├── basic_usage.py     # Simple loading example
│   └── training_loop.py   # Integration with training
└── tests/
    ├── test_dataset.py
    └── test_dataloader.py
```

## Success Metrics

1. **Performance:**
   - Data loading speed >100 trajectories/second
   - Zero bottleneck on GPU training with 4+ workers
   - Memory usage <2GB for 1000 trajectories cached

2. **Compatibility:**
   - Drop-in replacement for existing loader
   - Works with standard PyTorch training loops
   - Compatible with PyTorch Lightning, Ignite, etc.

3. **Code Quality:**
   - 100% test coverage for core functionality
   - Type hints on all public APIs
   - Comprehensive docstrings

## Testing Strategy

### Unit Tests
- Trajectory discovery with various filters
- Data loading and tensor conversion
- Sequence padding/truncation
- Cache functionality

### Integration Tests
- Multi-worker loading stability
- Memory leak detection over 10k iterations
- Compatibility with different PyTorch versions

### Performance Tests
```python
def benchmark_loading():
    dataset = HandTrajectoryDataset(base_path)
    loader = create_dataloader(dataset, num_workers=4)
    
    start = time.time()
    for batch in loader:
        pass  # Measure pure loading speed
    
    throughput = len(dataset) / (time.time() - start)
    assert throughput > 100  # trajectories/second
```

## Development Timeline

### Week 1: Core Implementation
- Day 1-2: Repository setup, basic Dataset class
- Day 3-4: Trajectory discovery and loading
- Day 5: DataLoader integration and testing

### Week 2: Optimization & Polish
- Day 1-2: Caching and performance optimization
- Day 3: Documentation and examples
- Day 4-5: Testing and benchmarking

## Migration Guide

### From Existing BatchMocapDataLoader
```python
# Old implementation
from mocap_data_loader import BatchMocapDataLoader
loader = BatchMocapDataLoader(
    base_path="/data",
    collector="s02",
    object_type="cube2",
    actions=["01", "02"]
)
data = loader.load_trajectory(loader.get_random_trajectory_path())

# New implementation
from hand_trajectory_loader import HandTrajectoryDataset, create_dataloader
dataset = HandTrajectoryDataset(
    base_path="/data",
    collectors=["s02"],
    object_types=["cube2"],
    action_ids=["01", "02"]
)
dataloader = create_dataloader(dataset, batch_size=1)
data = next(iter(dataloader))
```

## Dependencies

### Required
- `torch >= 1.10.0` - PyTorch framework
- `numpy >= 1.19.0` - Array operations
- `pathlib` - Path handling (stdlib)

### Optional
- `tqdm` - Progress bars for discovery
- `h5py` - Future HDF5 support

## Future Enhancements (Not in MVP)

1. **Format Support:**
   - HDF5 for better compression
   - Zarr for cloud-native storage
   - Streaming from S3/GCS

2. **Advanced Features:**
   - Temporal augmentation (speed variation)
   - Trajectory interpolation
   - Multi-trajectory sequences
   - Online preprocessing pipeline

3. **Tooling:**
   - Dataset statistics CLI
   - Trajectory visualization
   - Data validation utilities

## Appendix: Existing Implementation Issues

### Issue 1: Inefficient Cache Check
```python
# Current - repeated hasattr checks
if not hasattr(self, '_access_counts'):
    self._access_counts = {}

# Fixed - initialize once
def __init__(self):
    self._access_counts = {}
```

### Issue 2: No Parallel Loading
```python
# Current - sequential loading
for path in paths:
    data = load_trajectory(path)

# Fixed - parallel with DataLoader
loader = DataLoader(dataset, num_workers=4)
for batch in loader:
    # Automatically parallel
```

### Issue 3: Tight Coupling
```python
# Current - loader manages trajectories
class BatchMocapDataLoader:
    def load_trajectory()
    def get_random_trajectory()
    def manage_cache()

# Fixed - single responsibility
class HandTrajectoryDataset:
    def __getitem__()  # Only responsible for data access
```

## Conclusion

This minimal implementation provides a solid foundation for efficient MANO trajectory loading while maintaining simplicity and PyTorch compatibility. The focus on core functionality ensures quick delivery while leaving room for future enhancements based on actual usage patterns.