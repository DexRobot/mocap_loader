"""Example of using RLTrajectoryBuffer for parallel RL training.

This example demonstrates how to use the RLTrajectoryBuffer for efficient
trajectory management in parallel RL environments, similar to Isaac Gym.
"""

import argparse
import time
from pathlib import Path

import torch
from torch import nn

from mano_dataset import MANOTrajectoryDataset
from mano_dataset.rl_buffer import RLTrajectoryBuffer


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
    
    print(f"Running RL training simulation")
    print(f"Device: {device}")
    print(f"Number of environments: {args.num_envs}")
    print()
    
    # Check data path
    base_path = Path(args.data_path)
    if not base_path.exists():
        print(f"Error: Data path does not exist: {base_path}")
        print("Please provide a valid data path using --data-path")
        return
    
    # Initialize dataset
    print("Loading dataset...")
    dataset = MANOTrajectoryDataset(
        base_path=str(base_path),
        operators=args.operators.split(',') if args.operators else None,
        objects=args.objects.split(',') if args.objects else None,
        manipulation_types=args.manipulation_types.split(',') if args.manipulation_types else None,
        max_sequence_length=args.max_trajectory_length,
        device="cpu",  # Dataset always on CPU
        verbose=args.verbose
    )
    
    print(f"Dataset loaded with {len(dataset)} trajectories")
    
    # Initialize RL trajectory buffer
    buffer = RLTrajectoryBuffer(
        dataset=dataset,
        num_envs=args.num_envs,
        max_trajectory_length=args.max_trajectory_length,
        device=device,
        verbose=args.verbose
    )
    
    print("\nBuffer initialized")
    print()
    
    # Initialize policy with correct input dimension
    hand_pose_dim = buffer.hand_pose_dim
    policy = SimplePolicy(input_dim=hand_pose_dim, output_dim=20).to(device)
    
    # Training metrics
    total_resets = 0
    step_times = []
    
    print("Starting training loop...")
    print("-" * 50)
    
    # Simulated training loop
    for step in range(args.num_steps):
        step_start = time.time()
        
        # Get current observations (pure GPU operation)
        obs, dones = buffer.step(auto_reset=True)
        
        # Count resets
        num_resets = dones.sum().item()
        total_resets += num_resets
        
        # Get hand pose for policy input
        hand_pose = obs['hand_pose']  # [num_envs, hand_pose_dim]
        
        # Compute actions using policy
        with torch.no_grad():
            actions = policy(hand_pose)  # [num_envs, 20]
        
        # In a real scenario, you would:
        # 1. Apply actions to physics simulation
        # 2. Step the simulation
        # 3. Compute rewards
        # 4. Update policy
        
        step_time = time.time() - step_start
        step_times.append(step_time)
        
        # Print progress
        if step % 100 == 0:
            stats = buffer.get_stats()
            avg_step_time = sum(step_times[-100:]) / min(100, len(step_times))
            
            print(f"Step {step:4d} | "
                  f"Resets: {num_resets:3d} (total: {total_resets:5d}) | "
                  f"Mean progress: {stats['mean_progress']:.2f} | "
                  f"Step time: {avg_step_time*1000:.2f}ms")
    
    print("-" * 50)
    print("\nTraining complete!")
    print(f"Total resets: {total_resets}")
    print(f"Average resets per step: {total_resets/args.num_steps:.2f}")
    print(f"Average step time: {sum(step_times)/len(step_times)*1000:.2f}ms")
    
    if args.demo_features:
        # Demonstrate window observations
        print("\n" + "="*50)
        print("Demonstrating trajectory window feature...")
        print("="*50)
        
        # Get a window of past observations
        window_obs = buffer.get_trajectory_window(window_size=10, centered=False)
        print(f"\nPast window observations shape: {window_obs['hand_pose'].shape}")
        print(f"  (num_envs={args.num_envs}, window_size=10, hand_pose_dim={buffer.hand_pose_dim})")
        
        # Get centered window
        centered_window = buffer.get_trajectory_window(window_size=11, centered=True)
        print(f"\nCentered window observations shape: {centered_window['hand_pose'].shape}")
        print(f"  (5 past, current, 5 future frames)")
        
        # Get observations at specific timestep
        specific_obs = buffer.get_observations_at_timestep(timestep=50)
        print(f"\nObservations at timestep 50 shape: {specific_obs['hand_pose'].shape}")


def benchmark_performance(args):
    """Benchmark the performance of the RL buffer."""
    
    print("\n" + "="*50)
    print("Performance Benchmark")
    print("="*50)
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # Check data path
    base_path = Path(args.data_path)
    if not base_path.exists():
        print(f"Error: Data path does not exist: {base_path}")
        return
    
    # Load dataset
    print("Loading dataset for benchmark...")
    dataset = MANOTrajectoryDataset(
        base_path=str(base_path),
        operators=args.operators.split(',') if args.operators else None,
        objects=args.objects.split(',') if args.objects else None,
        manipulation_types=args.manipulation_types.split(',') if args.manipulation_types else None,
        max_sequence_length=args.max_trajectory_length,
        device="cpu",
        verbose=False
    )
    print(f"Dataset loaded with {len(dataset)} trajectories")
    
    # Test different numbers of environments
    env_counts = [64, 256, 1024, 4096] if device.type == "cuda" else [16, 64, 256]
    
    for num_envs in env_counts:
        print(f"\nTesting with {num_envs} environments...")
        
        buffer = RLTrajectoryBuffer(
            dataset=dataset,
            num_envs=num_envs,
            max_trajectory_length=args.max_trajectory_length,
            device=device,
            verbose=False
        )
        
        # Warmup
        for _ in range(10):
            buffer.step()
        
        # Benchmark stepping
        if device.type == "cuda":
            torch.cuda.synchronize()
        
        start_time = time.time()
        num_benchmark_steps = 100
        
        for _ in range(num_benchmark_steps):
            obs, dones = buffer.step()
            # Simulate some computation with observations
            _ = obs['hand_pose'].mean()
        
        if device.type == "cuda":
            torch.cuda.synchronize()
        
        elapsed = time.time() - start_time
        fps = (num_benchmark_steps * num_envs) / elapsed
        
        print(f"  Step time: {elapsed/num_benchmark_steps*1000:.2f}ms")
        print(f"  Throughput: {fps:.0f} env-steps/second")
        
        # Benchmark batch reset
        all_envs = torch.arange(num_envs)
        
        if device.type == "cuda":
            torch.cuda.synchronize()
        
        reset_start = time.time()
        buffer.reset_envs(all_envs)
        
        if device.type == "cuda":
            torch.cuda.synchronize()
        
        reset_time = time.time() - reset_start
        print(f"  Full reset time: {reset_time*1000:.2f}ms")
        print(f"  Reset throughput: {num_envs/reset_time:.0f} envs/second")


def main():
    parser = argparse.ArgumentParser(description='RL training with MANO trajectory buffer')
    
    # Required arguments
    parser.add_argument('--data-path', type=str, required=True,
                        help='Path to mocap data directory (required)')
    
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
    
    # Flags
    parser.add_argument('--benchmark', action='store_true',
                        help='Run performance benchmark')
    parser.add_argument('--demo-features', action='store_true',
                        help='Demonstrate window features')
    parser.add_argument('--verbose', action='store_true',
                        help='Enable verbose output')
    
    args = parser.parse_args()
    
    print("MANO RL Trajectory Buffer Demo")
    print("=" * 50)
    
    # Run training simulation
    simulate_rl_training(args)
    
    # Run performance benchmark if requested
    if args.benchmark:
        benchmark_performance(args)
    
    print("\n" + "="*50)
    print("Demo complete!")
    print("="*50)


if __name__ == "__main__":
    main()