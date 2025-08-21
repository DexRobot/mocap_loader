# Feature: Add Attention Masks for Padded Sequences

**Priority**: Critical  
**Effort**: Low (2-3 hours)  
**Impact**: High - Essential for proper model training with variable-length sequences

## Problem

The dataset currently pads sequences with zeros but doesn't provide attention masks to distinguish real data from padding. This causes:
- Models learn from meaningless padded frames
- Zero-padded frames appear as "frozen" hands at origin, corrupting temporal semantics
- Transformers and RNNs can't properly handle variable-length sequences

## Current Implementation

In `dataset.py` lines 238-254:
```python
# Current: Pads with zeros, no mask
if num_frames < self.sequence_length:
    pad_length = self.sequence_length - num_frames
    hand_pose = np.pad(hand_pose, ((0, pad_length), (0, 0)), mode='constant')
```

The actual sequence length is tracked (line 263) but no mask is generated.

## Proposed Solution

### 1. Add attention mask to `_process_trajectory`:

```python
def _process_trajectory(self, data: Dict[str, Any]) -> Dict[str, torch.Tensor]:
    # ... existing code ...
    
    # Create attention mask
    actual_length = min(num_frames, self.sequence_length) if self.sequence_length else num_frames
    
    if self.sequence_length:
        attention_mask = torch.zeros(self.sequence_length)
        attention_mask[:actual_length] = 1.0
    else:
        attention_mask = torch.ones(actual_length)
    
    result['attention_mask'] = attention_mask
    result['sequence_length'] = actual_length  # Keep for backward compatibility
    
    return result
```

### 2. Update collate function for dynamic batching:

```python
def collate_variable_length(batch):
    # ... existing code ...
    
    # Add attention mask handling
    if 'attention_mask' not in batch[0]:
        # Generate masks if not present
        max_len = max(s['sequence_length'] for s in batch)
        masks = []
        for sample in batch:
            mask = torch.zeros(max_len)
            mask[:sample['sequence_length']] = 1.0
            masks.append(mask)
        collated['attention_mask'] = torch.stack(masks)
```

### 3. Usage in training:

```python
# In model forward pass
outputs = model(sequences, attention_mask=batch['attention_mask'])

# In loss computation
loss = criterion(predictions, targets)
loss = loss * attention_mask.unsqueeze(-1)  # Mask padded positions
loss = loss.sum() / attention_mask.sum()  # Average over real positions only
```

## Testing Requirements

1. Verify attention mask shape matches sequence shape
2. Confirm mask values are 1 for real data, 0 for padding
3. Test with both fixed and variable-length modes
4. Ensure backward compatibility (old code still works without using masks)

## Documentation Updates

- Add attention_mask to README example
- Update docstrings in `__getitem__`
- Add example showing proper loss masking