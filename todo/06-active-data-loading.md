# Feature: Active Data Range Loading

**Priority**: High  
**Effort**: Medium (3-4 hours)  
**Impact**: High - Reduces memory usage and focuses training on meaningful data

## Problem

Current data loading behavior is inefficient for training:
1. **Full trajectory loading**: Loads entire sequences including idle frames before/after manipulation
2. **Large default sequence length**: Default max_sequence_length=2048 is excessive for most use cases
3. **Wasted computation**: Models process meaningless idle frames, reducing training efficiency
4. **Memory overhead**: Loading full trajectories consumes unnecessary memory

The raw data contains `useful_data_start_frame` and `terminal_frame` markers that indicate where actual manipulation occurs, but these are only used for metadata, not for data loading.

## Use Cases

1. **RL training**: Focus policy learning on active manipulation phases
2. **Imitation learning**: Train only on frames where manipulation is happening
3. **Memory-constrained environments**: Reduce GPU memory usage by ~50-75%
4. **Faster training**: Skip irrelevant frames to speed up training iterations
5. **Better generalization**: Avoid learning from idle/transition frames

## Solution

Add an option to load only the active data range and reduce default sequence length:

```python
class MANOTrajectoryDataset(Dataset):
    def __init__(
        self,
        base_path: str,
        ...,
        max_sequence_length: int = 1024,  # Reduced from 2048
        load_active_only: bool = True,  # New parameter
        active_padding: int = 10,  # Frames to include before/after active range
        ...
    ):
        self.max_sequence_length = max_sequence_length
        self.load_active_only = load_active_only
        self.active_padding = active_padding
```

### Loading Logic Changes

```python
def _process_trajectory(self, data: Dict[str, Any]) -> Dict[str, torch.Tensor]:
    """Process raw trajectory data into tensors."""
    raw_data = data['raw_data']
    
    # Determine frame range to load
    if self.load_active_only and data['has_useful_frame_info']:
        # Load only active range with padding
        start_frame = max(0, raw_data['useful_data_start_frame'] - self.active_padding)
        end_frame = min(data['num_frames'], raw_data['terminal_frame'] + self.active_padding + 1)
        
        # Slice all data arrays to active range
        hand_pose = raw_data['raw_hand_data']['pose'][start_frame:end_frame]
        hand_shape = raw_data['raw_hand_data']['shape'][start_frame:end_frame]
        hand_trans = raw_data['raw_hand_data']['global_translation'][start_frame:end_frame]
        hand_rot = raw_data['raw_hand_data']['global_rotation'][start_frame:end_frame]
        object_pose = raw_data['obj_pose'][start_frame:end_frame]
        
        # Track the offset for metadata adjustment
        active_offset = start_frame
        active_length = end_frame - start_frame
    else:
        # Load full trajectory (current behavior)
        hand_pose = raw_data['raw_hand_data']['pose']
        hand_shape = raw_data['raw_hand_data']['shape']
        hand_trans = raw_data['raw_hand_data']['global_translation']
        hand_rot = raw_data['raw_hand_data']['global_rotation']
        object_pose = raw_data['obj_pose']
        
        active_offset = 0
        active_length = data['num_frames']
    
    # Continue with existing truncation/padding logic
    # but now operating on potentially shorter sequences
    ...
```

### Metadata Adjustment

When loading only active data, metadata must reflect the new frame indices:

```python
def __getitem__(self, idx: int):
    # ... existing code ...
    
    # Process into tensors
    processed = self._process_trajectory(data)
    
    # Adjust metadata when loading active range only
    if self.load_active_only and data['has_useful_frame_info']:
        # Calculate the offset applied during loading
        original_start = data['raw_data']['useful_data_start_frame']
        actual_start = max(0, original_start - self.active_padding)
        offset = actual_start
        
        # Adjust active frame indices to match loaded tensor indices
        processed['active_start_frame'] = max(0, original_start - offset)
        processed['active_end_frame'] = min(
            processed['attention_mask'].sum().item() - 1,  # Last valid frame in tensor
            data['raw_data']['terminal_frame'] - offset
        )
        
        # Store the offset for reference
        processed['frame_offset'] = offset  # Original frame index = tensor index + offset
    else:
        # Keep existing behavior for full trajectory loading
        if data['has_useful_frame_info']:
            processed['active_start_frame'] = data['raw_data']['useful_data_start_frame']
            processed['active_end_frame'] = data['raw_data']['terminal_frame']
        processed['frame_offset'] = 0
    
    return processed
```

### Metadata Tensors Update

Update the metadata tensor system to handle active range loading:

```python
def _build_metadata_tensors(self):
    # ... existing code ...
    
    # Track whether trajectories use active loading
    self.uses_active_loading = torch.zeros(num_trajs, dtype=torch.bool)
    self.frame_offsets = torch.zeros(num_trajs, dtype=torch.long)

def __getitem__(self, idx: int):
    # ... loading logic ...
    
    # Update metadata tensors
    if self.trajectory_lengths[idx] == -1:
        if self.load_active_only and data['has_useful_frame_info']:
            # Store that this trajectory uses active loading
            self.uses_active_loading[idx] = True
            self.frame_offsets[idx] = active_offset
            
            # Adjusted frame ranges
            self.active_start_frames[idx] = processed['active_start_frame']
            self.active_end_frames[idx] = processed['active_end_frame']
            self.trajectory_lengths[idx] = min(active_length, self.max_sequence_length)
        else:
            # Full trajectory loading
            self.uses_active_loading[idx] = False
            self.frame_offsets[idx] = 0
            # ... existing logic ...
```

## Configuration Examples

```python
# Default: Load only active data with 1024 max length
dataset = MANOTrajectoryDataset(
    base_path="/data",
    # max_sequence_length=1024 (new default)
    # load_active_only=True (default)
)

# Legacy mode: Full trajectory with 2048 max length
dataset = MANOTrajectoryDataset(
    base_path="/data",
    max_sequence_length=2048,
    load_active_only=False
)

# Custom: Active data with larger padding
dataset = MANOTrajectoryDataset(
    base_path="/data",
    load_active_only=True,
    active_padding=30  # Include 30 frames before/after
)

# Memory-optimized: Minimal active data
dataset = MANOTrajectoryDataset(
    base_path="/data",
    max_sequence_length=512,
    load_active_only=True,
    active_padding=5
)
```

## Benefits

1. **Memory efficiency**: Reduce memory usage by 50-75% by skipping idle frames
2. **Faster training**: Process only meaningful data, reducing computation
3. **Better learning**: Focus model attention on actual manipulation
4. **Backward compatible**: Can disable to get original behavior
5. **Flexible**: Configurable padding for different use cases

## Migration Path

1. **Phase 1**: Add feature with default `load_active_only=False` (no breaking changes)
2. **Phase 2**: Test with key examples and benchmarks
3. **Phase 3**: Switch default to `load_active_only=True` after validation
4. **Phase 4**: Update documentation and examples

## Testing

```python
def test_active_data_loading():
    # Test with active loading enabled
    dataset_active = MANOTrajectoryDataset(
        base_path="/data",
        load_active_only=True,
        active_padding=10
    )
    
    # Test with active loading disabled
    dataset_full = MANOTrajectoryDataset(
        base_path="/data",
        load_active_only=False
    )
    
    # Compare loaded data
    sample_active = dataset_active[0]
    sample_full = dataset_full[0]
    
    # Active version should have shorter or equal length
    assert sample_active['attention_mask'].sum() <= sample_full['attention_mask'].sum()
    
    # Verify metadata adjustment
    if 'frame_offset' in sample_active:
        offset = sample_active['frame_offset']
        # Active frames in tensor should correspond to correct original frames
        active_start_tensor = sample_active['active_start_frame']
        active_end_tensor = sample_active['active_end_frame']
        
        # These should be valid indices in the loaded tensor
        assert 0 <= active_start_tensor < sample_active['attention_mask'].sum()
        assert active_start_tensor <= active_end_tensor < sample_active['attention_mask'].sum()

def test_memory_usage():
    import tracemalloc
    
    # Measure memory with full loading
    tracemalloc.start()
    dataset_full = MANOTrajectoryDataset(
        base_path="/data",
        load_active_only=False,
        max_sequence_length=2048
    )
    loader_full = DataLoader(dataset_full, batch_size=32)
    batch_full = next(iter(loader_full))
    mem_full = tracemalloc.get_traced_memory()[0]
    tracemalloc.stop()
    
    # Measure memory with active loading
    tracemalloc.start()
    dataset_active = MANOTrajectoryDataset(
        base_path="/data",
        load_active_only=True,
        max_sequence_length=1024
    )
    loader_active = DataLoader(dataset_active, batch_size=32)
    batch_active = next(iter(loader_active))
    mem_active = tracemalloc.get_traced_memory()[0]
    tracemalloc.stop()
    
    # Active loading should use less memory
    assert mem_active < mem_full * 0.75  # At least 25% reduction
    print(f"Memory reduction: {(1 - mem_active/mem_full)*100:.1f}%")
```

## Performance Impact

Expected improvements with active loading:
- **Memory usage**: 50-75% reduction (from ~8GB to ~2-4GB for 1000 trajectories)
- **Loading speed**: Similar or slightly faster (less data to transfer)
- **Training speed**: 20-40% faster (fewer frames to process)
- **Convergence**: Potentially faster (focused on relevant data)

## Edge Cases

1. **Missing active frame info**: Falls back to full trajectory loading
2. **Active range equals full trajectory**: No change in behavior
3. **Very short active ranges**: Padding ensures minimum context
4. **Active range exceeds max_sequence_length**: Standard truncation applies

## Implementation Checklist

- [ ] Add `load_active_only` and `active_padding` parameters to `__init__`
- [ ] Modify `_process_trajectory` to slice data when active loading enabled
- [ ] Update metadata adjustment logic in `__getitem__`
- [ ] Add `frame_offset` to track relationship between tensor and original indices
- [ ] Update `get_metadata_batch` to include active loading info
- [ ] Reduce default `max_sequence_length` from 2048 to 1024
- [ ] Add comprehensive tests for active loading
- [ ] Update documentation and examples
- [ ] Benchmark memory and performance improvements
- [ ] Ensure backward compatibility with existing code

## Future Enhancements

1. **Dynamic sequence length**: Automatically set max_sequence_length based on active ranges
2. **Smart padding**: Variable padding based on manipulation type
3. **Active range prediction**: ML model to predict active ranges for data without markers
4. **Streaming active data**: Load active ranges on-demand for very large datasets