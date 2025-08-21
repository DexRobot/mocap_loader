#!/usr/bin/env python3
"""Example training loop integration with MANOTrajectoryDataset."""

import argparse
import tempfile
import shutil
from pathlib import Path
import numpy as np

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

from mano_dataset import MANOTrajectoryDataset, create_dataloader
from mano_dataset.utils import split_dataset, get_dataset_statistics


def create_mock_dataset(base_path: Path, num_trajectories: int = 20):
    """Create mock dataset for testing.
    
    Args:
        base_path: Path to create mock data in
        num_trajectories: Number of mock trajectories to create
    """
    print(f"Creating mock dataset at {base_path}...")
    
    # Create directory structure
    operators = ["s01", "s02"]
    objects = ["cube2", "cylinder"]
    manipulation_types = ["01", "02", "03"]
    
    trajectories_created = 0
    
    for operator in operators:
        for obj in objects:
            for manipulation in manipulation_types:
                if trajectories_created >= num_trajectories:
                    return
                    
                # Create trajectory directory
                seq = trajectories_created % 3  # Vary sequence numbers
                traj_name = f"{obj}_{manipulation}_{seq:03d}"
                traj_dir = base_path / operator / obj / traj_name
                traj_dir.mkdir(parents=True, exist_ok=True)
                
                # Create NPY file with mock data
                npy_file = traj_dir / f"{traj_name}_mano.npy"
                
                # Generate mock data with realistic dimensions
                num_frames = np.random.randint(50, 200)
                
                # Main data dictionary structure matching expected format
                mock_data = {
                    # Required top-level keys
                    "verts": np.random.randn(num_frames, 778, 3).astype(np.float32),
                    "joints": np.random.randn(num_frames, 21, 3).astype(np.float32),
                    "obj_pose": np.random.randn(num_frames, 6).astype(np.float32) * 0.1,
                    "timestamp": np.arange(num_frames).astype(np.float32),
                    "raw_hand_data": {
                        "pose": np.random.randn(num_frames, 45).astype(np.float32) * 0.1,
                        "global_translation": np.random.randn(num_frames, 3).astype(np.float32) * 0.01,
                        "global_rotation": np.random.randn(num_frames, 3).astype(np.float32) * 0.1,
                        "shape": np.random.randn(10).astype(np.float32) * 0.1,
                    },
                    # Optional keys
                    "useful_data_start_frame": 10,
                    "terminal_frame": num_frames - 10,
                    "num_frames": num_frames,
                }
                
                np.save(npy_file, mock_data, allow_pickle=True)
                trajectories_created += 1
                
    print(f"Created {trajectories_created} mock trajectories")


class SimpleMANOPredictor(nn.Module):
    """Simple model to predict next frame MANO parameters."""
    
    def __init__(self, pose_dim=45, hidden_dim=256):
        super().__init__()
        
        # Store pose dimension
        self.pose_dim = pose_dim
        
        # Encoder for current frame
        input_dim = pose_dim + 10 + 3 + 3  # pose + shape + trans + rot
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
        )
        
        # Predictor for next frame
        self.predictor = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, pose_dim + 3 + 3),  # predict pose + trans + rot
        )
    
    def forward(self, hand_pose, hand_shape, hand_trans, hand_rot):
        """Forward pass to predict next frame.
        
        Args:
            hand_pose: [B, T, pose_dim] MANO pose parameters
            hand_shape: [B, T, 10] MANO shape parameters
            hand_trans: [B, T, 3] Global translation
            hand_rot: [B, T, 3] Global rotation
            
        Returns:
            Predicted pose, translation, and rotation for next frame
        """
        B, T, _ = hand_pose.shape
        
        # For simplicity, just use last frame to predict next
        last_frame = torch.cat([
            hand_pose[:, -1],
            hand_shape[:, -1],
            hand_trans[:, -1],
            hand_rot[:, -1],
        ], dim=-1)
        
        # Encode and predict
        features = self.encoder(last_frame)
        predictions = self.predictor(features)
        
        # Split predictions
        pred_pose = predictions[:, :self.pose_dim]
        pred_trans = predictions[:, self.pose_dim:self.pose_dim+3]
        pred_rot = predictions[:, self.pose_dim+3:]
        
        return pred_pose, pred_trans, pred_rot


def train_epoch(model, dataloader, optimizer, criterion, device):
    """Train for one epoch."""
    model.train()
    total_loss = 0
    num_batches = 0
    
    pbar = tqdm(dataloader, desc="Training")
    for batch in pbar:
        # Move data to device
        hand_pose = batch['hand_pose'].to(device)
        hand_shape = batch['hand_shape'].to(device)
        hand_trans = batch['hand_trans'].to(device)
        hand_rot = batch['hand_rot'].to(device)
        seq_lengths = batch['sequence_length']
        
        # Skip if sequence too short
        min_seq_len = seq_lengths.min().item()
        if min_seq_len < 2:
            continue
        
        # Use all frames except last as input
        input_pose = hand_pose[:, :-1]
        input_shape = hand_shape[:, :-1]
        input_trans = hand_trans[:, :-1]
        input_rot = hand_rot[:, :-1]
        
        # Target is last frame
        target_pose = hand_pose[:, -1]
        target_trans = hand_trans[:, -1]
        target_rot = hand_rot[:, -1]
        
        # Forward pass
        pred_pose, pred_trans, pred_rot = model(
            input_pose, input_shape, input_trans, input_rot
        )
        
        # Compute loss
        loss_pose = criterion(pred_pose, target_pose)
        loss_trans = criterion(pred_trans, target_trans)
        loss_rot = criterion(pred_rot, target_rot)
        loss = loss_pose + loss_trans + loss_rot
        
        # Backward pass
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        
        # Track loss
        total_loss += loss.item()
        num_batches += 1
        
        # Update progress bar
        pbar.set_postfix({'loss': f'{loss.item():.4f}'})
    
    return total_loss / num_batches if num_batches > 0 else 0


def validate(model, dataloader, criterion, device):
    """Validate the model."""
    model.eval()
    total_loss = 0
    num_batches = 0
    
    with torch.no_grad():
        for batch in tqdm(dataloader, desc="Validation"):
            # Move data to device
            hand_pose = batch['hand_pose'].to(device)
            hand_shape = batch['hand_shape'].to(device)
            hand_trans = batch['hand_trans'].to(device)
            hand_rot = batch['hand_rot'].to(device)
            seq_lengths = batch['sequence_length']
            
            # Skip if sequence too short
            min_seq_len = seq_lengths.min().item()
            if min_seq_len < 2:
                continue
            
            # Prepare input and target
            input_pose = hand_pose[:, :-1]
            input_shape = hand_shape[:, :-1]
            input_trans = hand_trans[:, :-1]
            input_rot = hand_rot[:, :-1]
            
            target_pose = hand_pose[:, -1]
            target_trans = hand_trans[:, -1]
            target_rot = hand_rot[:, -1]
            
            # Forward pass
            pred_pose, pred_trans, pred_rot = model(
                input_pose, input_shape, input_trans, input_rot
            )
            
            # Compute loss
            loss_pose = criterion(pred_pose, target_pose)
            loss_trans = criterion(pred_trans, target_trans)
            loss_rot = criterion(pred_rot, target_rot)
            loss = loss_pose + loss_trans + loss_rot
            
            total_loss += loss.item()
            num_batches += 1
    
    return total_loss / num_batches if num_batches > 0 else 0


def main():
    # Parse command-line arguments
    parser = argparse.ArgumentParser(description='Train a simple MANO trajectory predictor')
    parser.add_argument('--data-path', type=str, default=None,
                        help='Path to mocap data directory (uses mock data if not provided)')
    parser.add_argument('--use-mock', action='store_true',
                        help='Force use of mock data for testing')
    parser.add_argument('--batch-size', type=int, default=16,
                        help='Batch size for training')
    parser.add_argument('--num-epochs', type=int, default=10,
                        help='Number of training epochs')
    parser.add_argument('--learning-rate', type=float, default=1e-3,
                        help='Learning rate')
    parser.add_argument('--num-workers', type=int, default=2,
                        help='Number of data loading workers')
    parser.add_argument('--sequence-length', type=int, default=100,
                        help='Fixed sequence length for batching')
    parser.add_argument('--compute-length-stats', action='store_true',
                        help='Compute detailed sequence length statistics (slower initialization)')
    args = parser.parse_args()
    
    # Configuration
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # Determine data path
    if args.use_mock or args.data_path is None:
        # Use mock data
        temp_dir = tempfile.mkdtemp(prefix="mano_training_")
        base_path = Path(temp_dir)
        create_mock_dataset(base_path, num_trajectories=30)
        print(f"\nUsing mock data at: {base_path}")
        print("Note: This is synthetic data for demonstration purposes.")
        cleanup_mock = True
    else:
        base_path = Path(args.data_path)
        if not base_path.exists():
            print(f"Error: Data path does not exist: {base_path}")
            print("Please provide a valid data path or use --use-mock for testing")
            return
        cleanup_mock = False
    
    # Create dataset
    print("\nLoading dataset...")
    try:
        dataset = MANOTrajectoryDataset(
            base_path=str(base_path),
            operators=["s02", "s03"],  # Use real operators that exist
            objects=["cube2"],  # Specify object to reduce dataset size
            manipulation_types=["01", "02", "03"],  # Specify manipulation types
            sequence_length=args.sequence_length,
            device="cpu",  # Load on CPU, move to GPU in training
            verbose=True,  # Show progress
        )
    except Exception as e:
        print(f"Error loading dataset: {e}")
        if cleanup_mock:
            shutil.rmtree(base_path)
        return
    
    # Print dataset statistics
    print("\nDataset Statistics:")
    stats = get_dataset_statistics(dataset, compute_length_stats=args.compute_length_stats)
    print(f"  Total trajectories: {stats['num_trajectories']}")
    print(f"  Operators: {stats['operators']}")
    print(f"  Objects: {stats['objects']}")
    print(f"  Manipulation types: {stats['manipulation_types']}")
    if 'sequence_stats' in stats:
        print(f"  Sequence length: {stats['sequence_stats']}")
    else:
        print(f"  Sequence length: Fixed at {args.sequence_length} (use --compute-length-stats for detailed stats)")
    
    # Split dataset
    print("\nSplitting dataset...")
    splits = split_dataset(dataset, train_ratio=0.7, val_ratio=0.15, test_ratio=0.15)
    
    # Create dataloaders
    train_loader = create_dataloader(
        splits['train'],
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
    )
    
    val_loader = create_dataloader(
        splits['val'],
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=max(1, args.num_workers // 2),
    )
    
    test_loader = create_dataloader(
        splits['test'],
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=max(1, args.num_workers // 2),
    )
    
    print(f"Train size: {len(splits['train'])}")
    print(f"Val size: {len(splits['val'])}")
    print(f"Test size: {len(splits['test'])}")
    
    # Detect pose dimension from first batch
    print("\nDetecting pose dimension...")
    for batch in train_loader:
        pose_dim = batch['hand_pose'].shape[-1]
        print(f"Detected pose dimension: {pose_dim}")
        break
    
    # Create model
    print("\nInitializing model...")
    model = SimpleMANOPredictor(pose_dim=pose_dim).to(device)
    optimizer = optim.Adam(model.parameters(), lr=args.learning_rate)
    criterion = nn.MSELoss()
    
    # Setup tensorboard
    writer = SummaryWriter('runs/mano_training')
    
    # Training loop
    print("\nStarting training...")
    best_val_loss = float('inf')
    
    for epoch in range(args.num_epochs):
        print(f"\n--- Epoch {epoch+1}/{args.num_epochs} ---")
        
        # Train
        train_loss = train_epoch(model, train_loader, optimizer, criterion, device)
        print(f"Train loss: {train_loss:.4f}")
        writer.add_scalar('Loss/train', train_loss, epoch)
        
        # Validate
        val_loss = validate(model, val_loader, criterion, device)
        print(f"Val loss: {val_loss:.4f}")
        writer.add_scalar('Loss/val', val_loss, epoch)
        
        # Save best model
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(model.state_dict(), 'best_model.pth')
            print(f"Saved best model (val_loss: {val_loss:.4f})")
    
    # Test final model
    print("\n--- Final Testing ---")
    model.load_state_dict(torch.load('best_model.pth'))
    test_loss = validate(model, test_loader, criterion, device)
    print(f"Test loss: {test_loss:.4f}")
    
    writer.close()
    print("\nTraining complete!")
    
    # Cleanup mock data if used
    if cleanup_mock:
        print(f"\nCleaning up mock data at {base_path}...")
        shutil.rmtree(base_path)


if __name__ == "__main__":
    main()