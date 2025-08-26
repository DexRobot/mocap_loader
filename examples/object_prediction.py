#!/usr/bin/env python3
"""Object trajectory prediction from hand-object interaction history.

This example demonstrates a more meaningful supervised learning task:
predicting future object motion based on past hand manipulation.
"""

import argparse
import os
from pathlib import Path
import numpy as np

import torch
import torch.nn as nn
import torch.optim as optim
from tqdm import tqdm

from hand_trajectory_loader import HandTrajectoryDataset, create_dataloader
from hand_trajectory_loader.utils import split_dataset


class ObjectTrajectoryPredictor(nn.Module):
    """Predict future object trajectory from hand-object interaction history."""
    
    def __init__(self, window_size=32, future_steps=16, hidden_dim=256):
        """
        Args:
            window_size: Number of past frames to observe
            future_steps: Number of future frames to predict
            hidden_dim: Hidden layer dimension
        """
        super().__init__()
        self.window_size = window_size
        self.future_steps = future_steps
        
        # Input: mano rotations (15*3=45) + trans (3) + rot (3) + object pose (6)
        input_dim = 15 * 3 + 3 + 3 + 6  # = 57 per frame
        
        # Temporal encoder using LSTM
        self.encoder = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=2,
            batch_first=True,
            dropout=0.1
        )
        
        # Predict future object trajectory
        self.predictor = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, future_steps * 6)  # Predict position + rotation
        )
    
    def forward(self, mano_rotations, mano_translation, mano_global_rotation, object_pose):
        """
        Args:
            mano_rotations: [B, window_size, 15, 3] MANO joint rotations
            mano_translation: [B, window_size, 3]
            mano_global_rotation: [B, window_size, 3]
            object_pose: [B, window_size, 6]
        Returns:
            predicted_object_trajectory: [B, future_steps, 6]
        """
        B = mano_rotations.shape[0]
        
        # Flatten mano_rotations for concatenation: [B, window_size, 15, 3] -> [B, window_size, 45]
        mano_rotations_flat = mano_rotations.view(B, self.window_size, -1)
        
        # Concatenate all features
        features = torch.cat([mano_rotations_flat, mano_translation, mano_global_rotation, object_pose], dim=-1)
        
        # Encode temporal sequence
        lstm_out, (hidden, cell) = self.encoder(features)
        
        # Use last hidden state to predict future
        last_hidden = lstm_out[:, -1]  # [B, hidden_dim]
        predictions = self.predictor(last_hidden)
        
        # Reshape to [B, future_steps, 6]
        return predictions.view(B, self.future_steps, 6)


def create_sliding_windows(batch, window_size=32, future_steps=16, stride=8):
    """Create sliding windows from batch for training.
    
    Args:
        batch: Dataset batch with sequences
        window_size: Number of past frames to use as input
        future_steps: Number of future frames to predict
        stride: Sliding window stride
    
    Returns:
        List of window dictionaries
    """
    mano_rotations = batch['mano_rotations']
    mano_translation = batch['mano_translation']
    mano_global_rotation = batch['mano_global_rotation']
    object_pose = batch['object_pose']
    attention_mask = batch['attention_mask']
    
    windows = []
    
    for b in range(mano_rotations.shape[0]):
        seq_len = batch['sequence_length'][b].item()
        
        # Create sliding windows with stride
        for i in range(0, seq_len - window_size - future_steps, stride):
            # Check if entire window is valid (not padded)
            window_end = i + window_size + future_steps
            if window_end <= seq_len:
                windows.append({
                    'mano_rotations': mano_rotations[b, i:i+window_size],
                    'mano_translation': mano_translation[b, i:i+window_size],
                    'mano_global_rotation': mano_global_rotation[b, i:i+window_size],
                    'object_pose': object_pose[b, i:i+window_size],
                    'target_object': object_pose[b, i+window_size:i+window_size+future_steps]
                })
    
    return windows


def train_epoch(model, dataloader, optimizer, criterion, device, window_size, future_steps):
    """Train for one epoch."""
    model.train()
    total_loss = 0
    num_windows = 0
    
    pbar = tqdm(dataloader, desc="Training")
    for batch in pbar:
        # Create sliding windows from batch
        windows = create_sliding_windows(batch, window_size, future_steps)
        
        if not windows:
            continue
        
        # Stack windows into batch
        window_batch_size = min(32, len(windows))  # Process in smaller batches
        
        for i in range(0, len(windows), window_batch_size):
            window_batch = windows[i:i+window_batch_size]
            
            # Stack tensors
            mano_rotations = torch.stack([w['mano_rotations'] for w in window_batch]).to(device)
            mano_translation = torch.stack([w['mano_translation'] for w in window_batch]).to(device)
            mano_global_rotation = torch.stack([w['mano_global_rotation'] for w in window_batch]).to(device)
            object_pose = torch.stack([w['object_pose'] for w in window_batch]).to(device)
            target_object = torch.stack([w['target_object'] for w in window_batch]).to(device)
            
            # Forward pass
            pred_object = model(mano_rotations, mano_translation, mano_global_rotation, object_pose)
            
            # Compute loss
            loss = criterion(pred_object, target_object)
            
            # Backward pass
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            
            total_loss += loss.item() * len(window_batch)
            num_windows += len(window_batch)
            
            # Update progress bar
            pbar.set_postfix({'loss': f'{loss.item():.4f}'})
    
    return total_loss / num_windows if num_windows > 0 else 0


def validate(model, dataloader, criterion, device, window_size, future_steps):
    """Validate the model."""
    model.eval()
    total_loss = 0
    num_windows = 0
    
    with torch.no_grad():
        for batch in tqdm(dataloader, desc="Validation"):
            # Create sliding windows from batch
            windows = create_sliding_windows(batch, window_size, future_steps, stride=16)
            
            if not windows:
                continue
            
            # Process all windows
            for window in windows:
                mano_rotations = window['mano_rotations'].unsqueeze(0).to(device)
                mano_translation = window['mano_translation'].unsqueeze(0).to(device)
                mano_global_rotation = window['mano_global_rotation'].unsqueeze(0).to(device)
                object_pose = window['object_pose'].unsqueeze(0).to(device)
                target_object = window['target_object'].unsqueeze(0).to(device)
                
                # Forward pass
                pred_object = model(mano_rotations, mano_translation, mano_global_rotation, object_pose)
                
                # Compute loss
                loss = criterion(pred_object, target_object)
                
                total_loss += loss.item()
                num_windows += 1
    
    return total_loss / num_windows if num_windows > 0 else 0


def main():
    parser = argparse.ArgumentParser(description='Train object trajectory predictor')
    parser.add_argument('--data-path', type=str, 
                        default=None,
                        help='Path to mocap data directory (defaults to MANO_DATASET_PATH env var)')
    parser.add_argument('--batch-size', type=int, default=8,
                        help='Batch size for training')
    parser.add_argument('--num-epochs', type=int, default=20,
                        help='Number of training epochs')
    parser.add_argument('--learning-rate', type=float, default=1e-3,
                        help='Learning rate')
    parser.add_argument('--window-size', type=int, default=32,
                        help='Number of past frames to observe')
    parser.add_argument('--future-steps', type=int, default=16,
                        help='Number of future frames to predict')
    parser.add_argument('--max-sequence-length', type=int, default=1536,
                        help='Maximum sequence length (default: 1536, covers ~95%%)')
    args = parser.parse_args()
    
    # Configuration
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    # Check data path
    if args.data_path:
        base_path = Path(args.data_path)
        if not base_path.exists():
            print(f"Error: Data path does not exist: {base_path}")
            return
        base_path_str = str(base_path)
    else:
        # Try to use environment variable
        base_path_str = os.environ.get('MANO_DATASET_PATH')
        if base_path_str:
            print(f"Using MANO_DATASET_PATH environment variable: {base_path_str}")
        else:
            print("Error: No data path provided. Either:")
            print("  1. Set MANO_DATASET_PATH environment variable")
            print("  2. Use --data-path argument")
            return
    
    # Create dataset
    print("\nLoading dataset...")
    dataset = HandTrajectoryDataset(
        base_path=base_path_str,
        operators=["s02"],  # Use s02 which has most data
        objects=["cube2"],  # Focus on one object type
        manipulation_types=["01", "02", "03"],
        max_sequence_length=args.max_sequence_length,
        device="cpu",  # Keep on CPU for DataLoader
        verbose=True,
    )
    
    print(f"\nDataset loaded with {len(dataset)} trajectories")
    print(f"Using window_size={args.window_size}, future_steps={args.future_steps}")
    
    # Split dataset
    print("\nSplitting dataset...")
    splits = split_dataset(dataset, train_ratio=0.7, val_ratio=0.15, test_ratio=0.15)
    
    # Create dataloaders
    train_loader = create_dataloader(
        splits['train'],
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=4,
    )
    
    val_loader = create_dataloader(
        splits['val'],
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=2,
    )
    
    test_loader = create_dataloader(
        splits['test'],
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=2,
    )
    
    print(f"Train size: {len(splits['train'])}")
    print(f"Val size: {len(splits['val'])}")
    print(f"Test size: {len(splits['test'])}")
    
    # Create model
    print("\nInitializing model...")
    model = ObjectTrajectoryPredictor(
        window_size=args.window_size,
        future_steps=args.future_steps,
        hidden_dim=256
    ).to(device)
    
    optimizer = optim.Adam(model.parameters(), lr=args.learning_rate)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=5, factor=0.5)
    criterion = nn.MSELoss()
    
    # Training loop
    print("\nStarting training...")
    best_val_loss = float('inf')
    
    for epoch in range(args.num_epochs):
        print(f"\n--- Epoch {epoch+1}/{args.num_epochs} ---")
        
        # Train
        train_loss = train_epoch(
            model, train_loader, optimizer, criterion, device,
            args.window_size, args.future_steps
        )
        print(f"Train loss: {train_loss:.6f}")
        
        # Validate
        val_loss = validate(
            model, val_loader, criterion, device,
            args.window_size, args.future_steps
        )
        print(f"Val loss: {val_loss:.6f}")
        
        # Learning rate scheduling
        scheduler.step(val_loss)
        
        # Save best model
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_loss': val_loss,
                'args': args
            }, 'best_object_predictor.pth')
            print(f"Saved best model (val_loss: {val_loss:.6f})")
    
    # Test final model
    print("\n--- Final Testing ---")
    checkpoint = torch.load('best_object_predictor.pth')
    model.load_state_dict(checkpoint['model_state_dict'])
    test_loss = validate(
        model, test_loader, criterion, device,
        args.window_size, args.future_steps
    )
    print(f"Test loss: {test_loss:.6f}")
    
    print("\nTraining complete!")
    print(f"Best validation loss: {best_val_loss:.6f}")
    print(f"Final test loss: {test_loss:.6f}")


if __name__ == "__main__":
    main()