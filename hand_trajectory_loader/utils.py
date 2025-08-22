from typing import Optional, List, Dict, Any
import random
import torch
from torch.utils.data import DataLoader, Subset
from .dataset import HandTrajectoryDataset


def create_dataloader(
    dataset: HandTrajectoryDataset,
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
        dataset: HandTrajectoryDataset instance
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
    dataset: HandTrajectoryDataset,
    train_ratio: float = 0.8,
    val_ratio: float = 0.1,
    test_ratio: float = 0.1,
    seed: Optional[int] = None,
) -> Dict[str, Subset]:
    """Split dataset into train/val/test subsets.
    
    Args:
        dataset: HandTrajectoryDataset instance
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


def create_manipulation_balanced_sampler(
    dataset: HandTrajectoryDataset,
    samples_per_manipulation: int = 10,
) -> torch.utils.data.Sampler:
    """Create a sampler that balances samples across manipulation types.
    
    Args:
        dataset: HandTrajectoryDataset instance
        samples_per_manipulation: Number of samples per manipulation type per epoch
        
    Returns:
        Sampler that yields balanced batches
    """
    # Group indices by manipulation type
    manipulation_indices = {}
    for idx in range(len(dataset)):
        info = dataset.get_trajectory_info(idx)
        manipulation_type = info['manipulation_type']
        if manipulation_type not in manipulation_indices:
            manipulation_indices[manipulation_type] = []
        manipulation_indices[manipulation_type].append(idx)
    
    # Create balanced sample list
    indices = []
    for manipulation_type, manipulation_idx_list in manipulation_indices.items():
        # Sample with replacement if needed
        if len(manipulation_idx_list) < samples_per_manipulation:
            sampled = random.choices(manipulation_idx_list, k=samples_per_manipulation)
        else:
            sampled = random.sample(manipulation_idx_list, samples_per_manipulation)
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
            # Check if tensors are variable-length (need padding) or pre-padded
            first_shape = batch[0][key].shape[0]
            needs_padding = first_shape != max_seq_len
            
            tensors = []
            for i, sample in enumerate(batch):
                tensor = sample[key]
                
                if needs_padding:
                    # Variable-length mode: pad tensors to max_seq_len
                    if tensor.shape[0] < max_seq_len:
                        pad_size = max_seq_len - tensor.shape[0]
                        pad_shape = (pad_size,) + tensor.shape[1:]
                        padding = torch.zeros(pad_shape, dtype=tensor.dtype, device=tensor.device)
                        tensor = torch.cat([tensor, padding], dim=0)
                    elif tensor.shape[0] > max_seq_len:
                        # Truncate if needed
                        tensor = tensor[:max_seq_len]
                else:
                    # Pre-padded mode: verify all tensors have expected shape
                    if tensor.shape[0] != max_seq_len:
                        raise RuntimeError(
                            f"Inconsistent tensor shapes in batch. First sample has shape[0]={first_shape}, "
                            f"but sample {i} has shape[0]={tensor.shape[0]}. "
                            f"All tensors in a batch must have the same first dimension."
                        )
                
                tensors.append(tensor)
            collated[key] = torch.stack(tensors)
        else:
            # Keep other data as-is
            collated[key] = [sample[key] for sample in batch]
    
    return collated


def get_dataset_statistics(
    dataset: HandTrajectoryDataset,
    compute_length_stats: bool = False
) -> Dict[str, Any]:
    """Compute statistics about the dataset.
    
    Args:
        dataset: HandTrajectoryDataset instance
        compute_length_stats: Whether to compute sequence length statistics.
            This requires loading all trajectories and can be slow for large datasets.
        
    Returns:
        Dictionary with dataset statistics
    """
    stats = {
        'num_trajectories': len(dataset),
        'operators': set(),
        'objects': set(),
        'manipulation_types': set(),
    }
    
    # Collect basic statistics (fast - no data loading)
    for idx in range(len(dataset)):
        info = dataset.get_trajectory_info(idx)
        stats['operators'].add(info['operator'])
        stats['objects'].add(info['object'])
        stats['manipulation_types'].add(info['manipulation_type'])
    
    # Convert sets to sorted lists
    stats['operators'] = sorted(list(stats['operators']))
    stats['objects'] = sorted(list(stats['objects']))
    stats['manipulation_types'] = sorted(list(stats['manipulation_types']))
    
    # Get manipulation type distribution
    stats['manipulation_distribution'] = dataset.get_manipulation_distribution()
    
    # Optionally compute sequence length statistics (expensive - loads all data)
    if compute_length_stats:
        sequence_lengths = []
        for idx in range(len(dataset)):
            sample = dataset[idx]
            sequence_lengths.append(sample['sequence_length'])
        
        # Compute sequence length statistics
        import numpy as np
        seq_lengths = np.array(sequence_lengths)
        stats['sequence_stats'] = {
            'min': int(seq_lengths.min()),
            'max': int(seq_lengths.max()),
            'mean': float(seq_lengths.mean()),
            'std': float(seq_lengths.std()),
            'median': float(np.median(seq_lengths)),
        }
    
    return stats