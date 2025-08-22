"""Example of using batched metadata access for conditional training."""

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from pathlib import Path

from hand_trajectory_loader import HandTrajectoryDataset


class ConditionalPolicy(nn.Module):
    """Example conditional policy that uses metadata for conditioning."""
    
    def __init__(self, num_operators, num_objects, num_manipulations):
        super().__init__()
        
        # Embeddings for metadata
        self.operator_embed = nn.Embedding(num_operators, 32)
        self.object_embed = nn.Embedding(num_objects, 32)
        self.manipulation_embed = nn.Embedding(num_manipulations, 32)
        
        # Simple policy network
        self.policy = nn.Sequential(
            nn.Linear(45 + 32 * 3, 256),  # hand_pose + 3 embeddings
            nn.ReLU(),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, 45),  # Output next hand pose
        )
    
    def forward(self, hand_pose, metadata_tensors):
        """Forward pass with metadata conditioning.
        
        Args:
            hand_pose: [B, 45] hand pose parameters
            metadata_tensors: Dict with operator_id, object_id, manipulation_id tensors
        """
        # Extract metadata
        operator_ids = metadata_tensors['operator_id']
        object_ids = metadata_tensors['object_id']
        manipulation_ids = metadata_tensors['manipulation_id']
        
        # Get embeddings
        operator_emb = self.operator_embed(operator_ids)
        object_emb = self.object_embed(object_ids)
        manipulation_emb = self.manipulation_embed(manipulation_ids)
        
        # Concatenate with hand pose
        features = torch.cat([
            hand_pose, 
            operator_emb, 
            object_emb, 
            manipulation_emb
        ], dim=-1)
        
        return self.policy(features)


def main():
    """Demonstrate metadata usage in training."""
    
    # Create dataset
    base_path = "/data/hand_pose_data/mano_mocap"
    if not Path(base_path).exists():
        print(f"Dataset path {base_path} not found.")
        print("Using mock data for demonstration...")
        
        # Create mock dataset for demo
        import tempfile
        import numpy as np
        
        with tempfile.TemporaryDirectory() as tmpdir:
            base = Path(tmpdir)
            
            # Create minimal test structure
            for op in ['s01', 's02']:
                for obj in ['cube2', 'cylinder']:
                    for manip in ['01', '02']:
                        traj_dir = base / op / obj / f'{obj}_{manip}_001'
                        traj_dir.mkdir(parents=True)
                        
                        # Create test data
                        test_data = {
                            'verts': np.zeros((100, 778, 3)),
                            'joints': np.zeros((100, 21, 3)),
                            'obj_pose': np.zeros((100, 7)),
                            'raw_hand_data': {
                                'pose': np.random.randn(100, 45) * 0.1,
                                'global_translation': np.zeros((100, 3)),
                                'global_rotation': np.zeros((100, 3)),
                                'shape': np.zeros(10),
                            },
                            'timestamp': np.arange(100),
                        }
                        
                        np.save(traj_dir / f'{obj}_{manip}_001_mano.npy', test_data)
            
            dataset = HandTrajectoryDataset(
                base_path=str(base),
                max_sequence_length=128,
                verbose=True
            )
            
            print(f"\n{'='*60}")
            print("METADATA TENSOR FUNCTIONALITY DEMONSTRATION")
            print(f"{'='*60}\n")
            
            # Show metadata mappings
            print("Metadata Mappings:")
            print(f"  Operators: {dataset.operator_to_id}")
            print(f"  Objects: {dataset.object_to_id}")
            print(f"  Manipulations: {dataset.manipulation_to_id}")
            
            # Create conditional policy
            policy = ConditionalPolicy(
                num_operators=len(dataset.operator_to_id),
                num_objects=len(dataset.object_to_id),
                num_manipulations=len(dataset.manipulation_to_id)
            )
            
            # Create dataloader
            dataloader = DataLoader(dataset, batch_size=4, shuffle=True)
            
            # Training loop example
            print("\n\nTraining Loop Example:")
            print("-" * 40)
            
            for i, batch in enumerate(dataloader):
                if i >= 2:  # Just show 2 batches for demo
                    break
                
                # Extract data
                hand_pose = batch['mano_rotations'][:, 0, :]  # First timestep
                metadata = batch['metadata_tensors']
                
                print(f"\nBatch {i+1}:")
                print(f"  Hand pose shape: {hand_pose.shape}")
                print(f"  Metadata tensors:")
                
                # Show metadata for each sample in batch
                for j in range(min(4, len(hand_pose))):
                    op_id = metadata['operator_id'][j].item()
                    obj_id = metadata['object_id'][j].item()
                    manip_id = metadata['manipulation_id'][j].item()
                    traj_len = metadata['trajectory_length'][j].item()
                    
                    op_name = dataset.id_to_operator[op_id]
                    obj_name = dataset.id_to_object[obj_id]
                    manip_name = dataset.id_to_manipulation[manip_id]
                    
                    print(f"    Sample {j}: operator={op_name}, object={obj_name}, "
                          f"manipulation={manip_name}, length={traj_len}")
                
                # Forward pass through policy
                next_pose = policy(hand_pose, metadata)
                print(f"  Policy output shape: {next_pose.shape}")
            
            # Demonstrate batched metadata access
            print("\n\nBatched Metadata Access:")
            print("-" * 40)
            
            indices = torch.tensor([0, 1, 2, 3])
            metadata_batch = dataset.get_metadata_batch(indices)
            
            print(f"Metadata for trajectories {indices.tolist()}:")
            print(f"  Operator IDs: {metadata_batch['operator_ids']}")
            print(f"  Object IDs: {metadata_batch['object_ids']}")
            print(f"  Manipulation IDs: {metadata_batch['manipulation_ids']}")
            print(f"  Trajectory lengths: {metadata_batch['trajectory_lengths']}")
            
            # Demonstrate filtering by metadata
            print("\n\nFiltering by Metadata:")
            print("-" * 40)
            
            # Find all cube2 trajectories
            cube_mask = metadata_batch['object_ids'] == dataset.object_to_id.get('cube2', 0)
            cube_indices = indices[cube_mask]
            print(f"Trajectories with 'cube2': {cube_indices.tolist()}")
            
            # Find all manipulation type 01
            manip_01_mask = metadata_batch['manipulation_ids'] == dataset.manipulation_to_id.get('01', 0)
            manip_01_indices = indices[manip_01_mask]
            print(f"Trajectories with manipulation '01': {manip_01_indices.tolist()}")
            
            print(f"\n{'='*60}")
            print("DEMONSTRATION COMPLETE")
            print(f"{'='*60}")


if __name__ == "__main__":
    main()