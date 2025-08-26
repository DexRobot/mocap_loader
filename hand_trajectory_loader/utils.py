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
