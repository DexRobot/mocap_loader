from typing import Optional, List, Dict, Any
import random
import torch
from torch.utils.data import DataLoader, Subset
from .dataset import MANOTrajectoryDataset


def create_dataloader(
    dataset: MANOTrajectoryDataset,
    batch_size: int = 32,
    num_workers: int = 4,
    shuffle: bool = True,
    pin_memory: bool = True,
    persistent_workers: bool = True,
    drop_last: bool = False,
    **kwargs
) -> DataLoader:
    """Create an optimized DataLoader for MANO trajectories.
    
    This function creates a DataLoader with sensible defaults for
    efficient parallel loading of trajectory data.
    
    Args:
        dataset: MANOTrajectoryDataset instance
        batch_size: Number of trajectories per batch
        num_workers: Number of parallel data loading workers
        shuffle: Whether to shuffle data each epoch
        pin_memory: Whether to use pinned memory for faster GPU transfer
        persistent_workers: Whether to keep workers alive between epochs
        drop_last: Whether to drop incomplete last batch
        **kwargs: Additional arguments passed to DataLoader
        
    Returns:
        Configured DataLoader instance
    """
    # Only use persistent workers if num_workers > 0
    if num_workers == 0:
        persistent_workers = False
    
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=pin_memory and torch.cuda.is_available(),
        persistent_workers=persistent_workers,
        drop_last=drop_last,
        **kwargs
    )


def split_dataset(
    dataset: MANOTrajectoryDataset,
    train_ratio: float = 0.8,
    val_ratio: float = 0.1,
    test_ratio: float = 0.1,
    seed: Optional[int] = None,
) -> Dict[str, Subset]:
    """Split dataset into train/val/test subsets.
    
    Args:
        dataset: MANOTrajectoryDataset instance
        train_ratio: Fraction of data for training
        val_ratio: Fraction of data for validation
        test_ratio: Fraction of data for testing
        seed: Random seed for reproducible splits
        
    Returns:
        Dictionary with 'train', 'val', 'test' Subset instances
    """
    assert abs(train_ratio + val_ratio + test_ratio - 1.0) < 1e-6, \
        "Ratios must sum to 1.0"
    
    # Get total number of samples
    total_size = len(dataset)
    indices = list(range(total_size))
    
    # Shuffle indices
    if seed is not None:
        random.seed(seed)
    random.shuffle(indices)
    
    # Calculate split sizes
    train_size = int(total_size * train_ratio)
    val_size = int(total_size * val_ratio)
    
    # Split indices
    train_indices = indices[:train_size]
    val_indices = indices[train_size:train_size + val_size]
    test_indices = indices[train_size + val_size:]
    
    # Create subsets
    return {
        'train': Subset(dataset, train_indices),
        'val': Subset(dataset, val_indices),
        'test': Subset(dataset, test_indices),
    }


def create_action_balanced_sampler(
    dataset: MANOTrajectoryDataset,
    samples_per_action: int = 10,
) -> torch.utils.data.Sampler:
    """Create a sampler that balances samples across action types.
    
    Args:
        dataset: MANOTrajectoryDataset instance
        samples_per_action: Number of samples per action per epoch
        
    Returns:
        Sampler that yields balanced batches
    """
    # Group indices by action
    action_indices = {}
    for idx in range(len(dataset)):
        info = dataset.get_trajectory_info(idx)
        action_id = info['action_id']
        if action_id not in action_indices:
            action_indices[action_id] = []
        action_indices[action_id].append(idx)
    
    # Create balanced sample list
    indices = []
    for action_id, action_idx_list in action_indices.items():
        # Sample with replacement if needed
        if len(action_idx_list) < samples_per_action:
            sampled = random.choices(action_idx_list, k=samples_per_action)
        else:
            sampled = random.sample(action_idx_list, samples_per_action)
        indices.extend(sampled)
    
    # Shuffle final indices
    random.shuffle(indices)
    
    return torch.utils.data.SubsetRandomSampler(indices)


def collate_variable_length(batch: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Custom collate function for variable-length sequences.
    
    This function handles batching of sequences with different lengths
    by padding them to the maximum length in the batch.
    
    Args:
        batch: List of samples from dataset
        
    Returns:
        Batched dictionary with padded tensors
    """
    if not batch:
        return {}
    
    # Find maximum sequence length in batch
    max_seq_len = max(sample['sequence_length'] for sample in batch)
    
    # Prepare output dictionary
    collated = {}
    
    for key in batch[0].keys():
        if key in ['trajectory_id', 'metadata']:
            # Keep as list for non-tensor data
            collated[key] = [sample[key] for sample in batch]
        elif key == 'sequence_length':
            # Stack sequence lengths
            collated[key] = torch.tensor([sample[key] for sample in batch])
        elif isinstance(batch[0][key], torch.Tensor):
            # Pad and stack tensors
            tensors = []
            for sample in batch:
                tensor = sample[key]
                if len(tensor.shape) > 0 and tensor.shape[0] < max_seq_len:
                    # Pad time dimension
                    pad_size = max_seq_len - tensor.shape[0]
                    pad_shape = (pad_size,) + tensor.shape[1:]
                    padding = torch.zeros(pad_shape, dtype=tensor.dtype, device=tensor.device)
                    tensor = torch.cat([tensor, padding], dim=0)
                tensors.append(tensor)
            collated[key] = torch.stack(tensors)
        else:
            # Keep other data as-is
            collated[key] = [sample[key] for sample in batch]
    
    return collated


def get_dataset_statistics(dataset: MANOTrajectoryDataset) -> Dict[str, Any]:
    """Compute statistics about the dataset.
    
    Args:
        dataset: MANOTrajectoryDataset instance
        
    Returns:
        Dictionary with dataset statistics
    """
    stats = {
        'num_trajectories': len(dataset),
        'collectors': set(),
        'object_types': set(),
        'action_ids': set(),
        'sequence_lengths': [],
    }
    
    # Collect statistics
    for idx in range(len(dataset)):
        info = dataset.get_trajectory_info(idx)
        stats['collectors'].add(info['collector'])
        stats['object_types'].add(info['object_type'])
        stats['action_ids'].add(info['action_id'])
        
        # Get sequence length (expensive - loads data)
        sample = dataset[idx]
        stats['sequence_lengths'].append(sample['sequence_length'])
    
    # Convert sets to sorted lists
    stats['collectors'] = sorted(list(stats['collectors']))
    stats['object_types'] = sorted(list(stats['object_types']))
    stats['action_ids'] = sorted(list(stats['action_ids']))
    
    # Compute sequence length statistics
    import numpy as np
    seq_lengths = np.array(stats['sequence_lengths'])
    stats['sequence_stats'] = {
        'min': int(seq_lengths.min()),
        'max': int(seq_lengths.max()),
        'mean': float(seq_lengths.mean()),
        'std': float(seq_lengths.std()),
        'median': float(np.median(seq_lengths)),
    }
    del stats['sequence_lengths']  # Remove raw data
    
    # Get action distribution
    stats['action_distribution'] = dataset.get_action_distribution()
    
    return stats