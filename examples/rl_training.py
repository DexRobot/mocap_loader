"""Example of using RLTrajectoryBuffer for parallel RL training.

This example demonstrates how to use the RLTrajectoryBuffer for efficient
trajectory management in parallel RL environments, similar to Isaac Gym.
"""

import argparse
import os
import time
from pathlib import Path

import torch
from torch import nn

from hand_trajectory_loader import HandTrajectoryDataset
from hand_trajectory_loader.rl_buffer import RLTrajectoryBuffer


class SimplePolicy(nn.Module):
    """Dummy policy network for demonstration."""
    
    def __init__(self, input_dim: int = 45, output_dim: int = 20):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 256),
            nn.ReLU(),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, output_dim),
            nn.Tanh()
        )
    
    def forward(self, x):
        return self.net(x)


def simulate_rl_training(args):
    """Simulate an RL training loop with the trajectory buffer."""
    
    # Configuration
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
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
    
    # Initialize dataset
    dataset = HandTrajectoryDataset(
        base_path=base_path_str,
        operators=args.operators.split(',') if args.operators else None,
        objects=args.objects.split(',') if args.objects else None,
        manipulation_types=args.manipulation_types.split(',') if args.manipulation_types else None,
        max_sequence_length=args.max_trajectory_length,
        device="cpu",  # Dataset always on CPU
        verbose=False
    )
    
    # Initialize RL trajectory buffer
    buffer = RLTrajectoryBuffer(
        dataset=dataset,
        num_envs=args.num_envs,
        max_trajectory_length=args.max_trajectory_length,
        device=device,
        verbose=False
    )
    
    # Initialize policy with correct input dimension
    hand_pose_dim = buffer.hand_pose_dim
    policy = SimplePolicy(input_dim=hand_pose_dim, output_dim=20).to(device)
    
    # Training metrics
    total_resets = 0
    step_times = []
    
    print("Starting training loop...")
    print("-" * 50)
    
    # Get initial metadata for logging purposes
    metadata = buffer.get_current_metadata()
    print(f"Initial batch metadata - unique operators: {torch.unique(metadata['operator_id']).tolist()}")
    print(f"Initial batch metadata - unique objects: {torch.unique(metadata['object_id']).tolist()}")
    
    # Simulated training loop
    for step in range(args.num_steps):
        step_start = time.time()
        
        # Get current observations (pure GPU operation, no metadata for efficiency)
        obs, dones = buffer.step(auto_reset=True)
        
        # Count resets
        num_resets = dones.sum().item()
        total_resets += num_resets
        
        # Access metadata only when needed (e.g., after resets for logging)
        if num_resets > 0 and step % 100 == 0:
            # Get metadata for environments that just reset
            metadata = buffer.get_current_metadata()
            done_envs = torch.where(dones)[0]
            if len(done_envs) > 0:
                # Log metadata for first reset environment as example
                env_idx = done_envs[0].item()
                print(f"  Reset env {env_idx}: operator={metadata['operator_id'][env_idx].item()}, "
                      f"object={metadata['object_id'][env_idx].item()}, "
                      f"traj_len={metadata['trajectory_length'][env_idx].item()}")
        
        # Get hand pose for policy input
        hand_pose = obs['mano_rotations']  # [num_envs, 15, 3]
        # Flatten for neural network input
        hand_pose_flat = hand_pose.reshape(hand_pose.shape[0], -1)  # [num_envs, 45]
        
        # Compute actions using policy
        with torch.no_grad():
            actions = policy(hand_pose_flat)  # [num_envs, 20]
        
        # In a real scenario, you would:
        # 1. Apply actions to physics simulation
        # 2. Step the simulation
        # 3. Compute rewards
        # 4. Update policy
        
        step_time = time.time() - step_start
        step_times.append(step_time)
        
        # Print progress
        if step % 100 == 0:
            avg_step_time = sum(step_times[-100:]) / min(100, len(step_times))
            
            print(f"Step {step:4d} | "
                  f"Resets: {num_resets:3d} (total: {total_resets:5d}) | "
                  f"Step time: {avg_step_time*1000:.2f}ms")
    
    print("-" * 50)
    print("\nTraining complete!")
    print(f"Total resets: {total_resets}")
    print(f"Average resets per step: {total_resets/args.num_steps:.2f}")
    print(f"Average step time: {sum(step_times)/len(step_times)*1000:.2f}ms")



def main():
    parser = argparse.ArgumentParser(description='RL training with MANO trajectory buffer')
    
    # Data path argument (optional if MANO_DATASET_PATH env var is set)
    parser.add_argument('--data-path', type=str, default=None,
                        help='Path to mocap data directory (defaults to MANO_DATASET_PATH env var)')
    
    # Optional arguments
    parser.add_argument('--num-envs', type=int, default=256,
                        help='Number of parallel environments (default: 256)')
    parser.add_argument('--num-steps', type=int, default=1000,
                        help='Number of training steps (default: 1000)')
    parser.add_argument('--max-trajectory-length', type=int, default=300,
                        help='Maximum trajectory length (default: 300)')
    
    # Dataset filtering
    parser.add_argument('--operators', type=str, default=None,
                        help='Comma-separated list of operators (e.g., "s01,s02")')
    parser.add_argument('--objects', type=str, default=None,
                        help='Comma-separated list of objects (e.g., "cube2,cylinder")')
    parser.add_argument('--manipulation-types', type=str, default=None,
                        help='Comma-separated manipulation types (e.g., "01,02,03")')
    
    args = parser.parse_args()
    
    # Run training simulation
    simulate_rl_training(args)


if __name__ == "__main__":
    main()