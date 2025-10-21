#!/usr/bin/env python3
"""Visualize hand trajectories using HandTrajectoryDataset

This standalone script loads trajectories from Lance/Parquet datasets
and visualizes them with Open3D.

Dependencies:
    - hand_trajectory_loader
    - open3d
    - trimesh
    - scipy
    - torch
    - numpy

Example:
    python examples/visualize_trajectory.py dataset.parquet 0 \\
        --mano-model assets/mano/models/MANO_RIGHT.pkl \\
        --object assets/objects/cube1.stl \\
        --show-joints \\
        --max-sequence-length 2048
"""

import argparse
import numpy as np
import open3d as o3d
import trimesh
import time
import sys
import pickle
import torch
from pathlib import Path

# Add parent directory to path to import hand_trajectory_loader
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from hand_trajectory_loader import HandTrajectoryDataset


class TrajectoryVisualizer:
    """Visualizer for hand trajectories loaded from HandTrajectoryDataset"""

    def __init__(
        self,
        dataset_path: str,
        trajectory_idx: int = 0,
        mano_model_path: str = None,
        object_path: str = None,
        show_joints: bool = True,
        marker_size: float = 0.005,
        fps: float = 60,
        max_sequence_length: int = 2048
    ):
        """Initialize trajectory visualizer

        Args:
            dataset_path: Path to Lance or Parquet dataset
            trajectory_idx: Index of trajectory to visualize
            mano_model_path: Path to MANO model .pkl file (required)
            object_path: Path to object STL file (optional)
            show_joints: Show red spheres at MANO joints
            marker_size: Size of marker spheres in meters
            fps: Animation FPS
            max_sequence_length: Maximum sequence length for dataloader (default: 2048 for full visualization)
        """
        self.dataset_path = dataset_path
        self.trajectory_idx = trajectory_idx
        self.mano_model_path = mano_model_path
        self.object_path = object_path
        self.show_joints = show_joints
        self.marker_size = marker_size
        self.fps = fps
        self.max_sequence_length = max_sequence_length

        # Data to be loaded
        self.mano_faces = None
        self.dataset = None
        self.trajectory_data = None
        self.obj_mesh = None

    @staticmethod
    def load_mano_faces(mano_path: str) -> np.ndarray:
        """Load MANO model faces from pickle file"""
        with open(mano_path, 'rb') as f:
            mano_data = pickle.load(f, encoding='latin1')
        return mano_data['f']

    @staticmethod
    def create_hand_mesh(vertices, faces, color=[1, 0.7, 0.7]):
        """Create Open3D triangle mesh for hand"""
        mesh = o3d.geometry.TriangleMesh()
        mesh.vertices = o3d.utility.Vector3dVector(vertices)
        mesh.triangles = o3d.utility.Vector3iVector(faces)
        mesh.compute_vertex_normals()
        mesh.paint_uniform_color(color)
        return mesh

    @staticmethod
    def create_sphere_markers(positions, radius=0.005, color=[1, 0, 0]):
        """Create sphere markers at joint positions"""
        spheres = []
        for pos in positions:
            sphere = o3d.geometry.TriangleMesh.create_sphere(radius=radius)
            sphere.paint_uniform_color(color)
            sphere.translate(pos)
            sphere.compute_vertex_normals()
            spheres.append(sphere)
        return spheres

    @staticmethod
    def load_object_mesh(obj_path: str) -> trimesh.Trimesh:
        """Load object mesh from STL file and convert units from mm to m"""
        mesh = trimesh.load(obj_path)
        if isinstance(mesh, trimesh.Trimesh):
            mesh.vertices = mesh.vertices * 0.001
        return mesh

    @staticmethod
    def rotation_angles_to_matrix(rot_angles: np.ndarray) -> np.ndarray:
        """Convert Euler angles (in radians) to rotation matrix"""
        rx, ry, rz = rot_angles
        Rx = np.array([[1, 0, 0], [0, np.cos(rx), -np.sin(rx)], [0, np.sin(rx), np.cos(rx)]])
        Ry = np.array([[np.cos(ry), 0, np.sin(ry)], [0, 1, 0], [-np.sin(ry), 0, np.cos(ry)]])
        Rz = np.array([[np.cos(rz), -np.sin(rz), 0], [np.sin(rz), np.cos(rz), 0], [0, 0, 1]])
        return Rz @ Ry @ Rx

    @staticmethod
    def create_object_mesh(obj_mesh: trimesh.Trimesh, obj_pose: np.ndarray, color=[0, 0.7, 0.7]):
        """Create object mesh with the given pose"""
        position = obj_pose[:3].copy()
        rotation_rad = obj_pose[3:]
        o3d_mesh = o3d.geometry.TriangleMesh()
        o3d_mesh.vertices = o3d.utility.Vector3dVector(np.asarray(obj_mesh.vertices))
        o3d_mesh.triangles = o3d.utility.Vector3iVector(np.asarray(obj_mesh.faces))
        o3d_mesh.compute_vertex_normals()
        rot_matrix = TrajectoryVisualizer.rotation_angles_to_matrix(rotation_rad)
        o3d_mesh.rotate(rot_matrix, center=(0, 0, 0))
        o3d_mesh.translate(position)
        o3d_mesh.paint_uniform_color(color)
        return o3d_mesh

    @staticmethod
    def create_ground_plane_and_axes(size=0.5, view_range=1.0):
        """Create XYZ axes for reference and invisible bounding box for viewport range"""
        geometries = []
        axes = o3d.geometry.TriangleMesh.create_coordinate_frame(size=size * 0.15, origin=[0, 0, 0])
        geometries.append(axes)
        bbox_points = np.array([
            [-view_range, -view_range, -view_range], [view_range, -view_range, -view_range],
            [-view_range, view_range, -view_range], [view_range, view_range, -view_range],
            [-view_range, -view_range, view_range], [view_range, -view_range, view_range],
            [-view_range, view_range, view_range], [view_range, view_range, view_range]
        ])
        bbox_pcd = o3d.geometry.PointCloud()
        bbox_pcd.points = o3d.utility.Vector3dVector(bbox_points)
        geometries.append(bbox_pcd)
        return geometries

    def load_data(self):
        """Load all data required for visualization"""
        print("=" * 70)
        print("Hand Trajectory Visualization")
        print("=" * 70)

        # Load MANO model faces
        print(f"\n📁 Loading MANO model...")
        if not self.mano_model_path:
            raise ValueError("MANO model path is required. Use --mano-model argument.")
        if not Path(self.mano_model_path).exists():
            raise FileNotFoundError(f"MANO model file not found: {self.mano_model_path}")

        self.mano_faces = self.load_mano_faces(self.mano_model_path)
        print(f"   ✓ MANO faces loaded: {self.mano_faces.shape}")

        # Load dataset
        print(f"\n📁 Loading dataset...")
        self.dataset = HandTrajectoryDataset(
            lance_path=self.dataset_path,
            max_sequence_length=self.max_sequence_length,
            device="cpu",
            verbose=True
        )
        print(f"   ✓ Dataset loaded: {len(self.dataset)} trajectories")

        # Load trajectory
        if self.trajectory_idx >= len(self.dataset):
            raise ValueError(f"Trajectory index {self.trajectory_idx} out of range (0-{len(self.dataset)-1})")

        print(f"\n📁 Loading trajectory {self.trajectory_idx}...")
        self.trajectory_data = self.dataset[self.trajectory_idx]

        # Convert tensors to numpy
        for key in self.trajectory_data:
            if isinstance(self.trajectory_data[key], torch.Tensor):
                self.trajectory_data[key] = self.trajectory_data[key].numpy()

        # Extract key data
        num_frames = self.trajectory_data['sequence_length']
        attention_mask = self.trajectory_data['attention_mask']
        valid_frames = int(attention_mask.sum())

        print(f"   ✓ Trajectory data loaded")
        print(f"     Total frames: {num_frames}")
        print(f"     Valid frames: {valid_frames}")
        print(f"     FPS: {self.trajectory_data['fps']}")

        # Check if mesh_vertices available
        if 'mesh_vertices' in self.trajectory_data:
            print(f"     Mesh vertices: {self.trajectory_data['mesh_vertices'].shape}")
        else:
            print(f"     ⚠️  No mesh_vertices in dataloader output")

        # Check if hand_joints available
        if 'hand_joints' in self.trajectory_data:
            print(f"     Hand joints: {self.trajectory_data['hand_joints'].shape}")
        else:
            print(f"     ⚠️  No hand_joints in dataloader output")

        # Load object mesh if provided
        if self.object_path:
            try:
                self.obj_mesh = self.load_object_mesh(self.object_path)
                print(f"   ✓ Object mesh: {self.object_path}")
                print(f"     Vertices: {len(self.obj_mesh.vertices)}")
                print(f"     Faces: {len(self.obj_mesh.faces)}")
            except Exception as e:
                print(f"\n⚠️  Warning: Could not load object mesh: {e}")
                self.object_path = None

    def run(self):
        """Run the visualization"""
        self.load_data()

        # Extract data
        attention_mask = self.trajectory_data['attention_mask']
        valid_frames = int(attention_mask.sum())

        # Get mesh vertices and joints
        if 'mesh_vertices' not in self.trajectory_data:
            raise ValueError("mesh_vertices not available in dataloader output. "
                           "Make sure the dataset includes mesh_vertices data.")

        mesh_vertices = self.trajectory_data['mesh_vertices']  # [T, 778, 3] in local space
        mano_translation = self.trajectory_data['mano_translation']  # [T, 3]
        mano_global_rotation = self.trajectory_data['mano_global_rotation']  # [T, 3]
        object_pose = self.trajectory_data['object_pose']  # [T, 6]

        # Get joints if available
        hand_joints = self.trajectory_data.get('hand_joints', None)  # [T, 21, 3] if available

        print(f"\n🎬 Starting visualization...")
        print(f"   FPS: {self.trajectory_data['fps']}")
        print(f"\n   Visualization elements:")
        print(f"   • Hand mesh: Yes")
        print(f"   • Object mesh: {'Yes' if self.obj_mesh is not None else 'No'}")
        print(f"   • MANO joints (red): {'Yes' if (self.show_joints and hand_joints is not None) else 'No'}")
        print(f"   • Marker size: {self.marker_size}m")
        print(f"\n   Controls:")
        print(f"   • SPACE - Pause/Resume animation")
        print(f"   • M - Toggle hand mesh visibility")
        print(f"   • O - Toggle object mesh visibility")
        print(f"   • Q - Quit (or close window)")
        print("=" * 70 + "\n")

        vis = o3d.visualization.VisualizerWithKeyCallback()
        vis.create_window(window_name="Hand Trajectory Visualization", width=1600, height=1200)

        # State
        state = {'paused': True, 'show_mesh': True, 'show_object': True}

        def toggle_pause(vis, action, mods):
            if action == 1:
                state['paused'] = not state['paused']
                status = "PAUSED" if state['paused'] else "PLAYING"
                print(f"\n   🎬 {status}")
            return True

        def toggle_mesh(vis, action, mods):
            if action == 1:
                state['show_mesh'] = not state['show_mesh']
                status = "VISIBLE" if state['show_mesh'] else "HIDDEN"
                print(f"\n   👁️  Hand Mesh {status}")
            return True

        def toggle_object(vis, action, mods):
            if action == 1:
                state['show_object'] = not state['show_object']
                status = "VISIBLE" if state['show_object'] else "HIDDEN"
                print(f"\n   👁️  Object Mesh {status}")
            return True

        vis.register_key_action_callback(32, toggle_pause)
        vis.register_key_action_callback(77, toggle_mesh)
        vis.register_key_action_callback(79, toggle_object)

        # Add static elements
        for geom in self.create_ground_plane_and_axes(size=0.5):
            vis.add_geometry(geom)

        # Set up camera
        try:
            ctr = vis.get_view_control()
            if ctr is not None:
                ctr.set_front([0, -1, -0.5])
                ctr.set_lookat([0, 0, 0])
                ctr.set_up([0, 1, 0])
                ctr.set_zoom(0.8)
        except Exception as e:
            print(f"   ⚠️  Could not set camera view: {e}")

        # Rendering options
        render_option = vis.get_render_option()
        render_option.light_on = True
        render_option.point_size = 2.0
        render_option.background_color = [0.1, 0.1, 0.1]
        render_option.mesh_color_option = o3d.visualization.MeshColorOption.Color

        # Animation loop
        frame_idx = 0
        hand_mesh = None
        object_mesh_o3d = None
        joint_spheres = []

        while True:
            # Remove previous geometries
            if hand_mesh is not None:
                vis.remove_geometry(hand_mesh, reset_bounding_box=False)
            if object_mesh_o3d is not None:
                vis.remove_geometry(object_mesh_o3d, reset_bounding_box=False)
            for sphere in joint_spheres:
                vis.remove_geometry(sphere, reset_bounding_box=False)
            joint_spheres.clear()

            # Transform mesh vertices to global space
            from scipy.spatial.transform import Rotation as R
            rot_global = R.from_rotvec(mano_global_rotation[frame_idx])
            trans_global = mano_translation[frame_idx]

            vertices_global = (rot_global.as_matrix() @ mesh_vertices[frame_idx].T).T + trans_global

            # Create hand mesh
            if state['show_mesh']:
                hand_mesh = self.create_hand_mesh(vertices_global, self.mano_faces, color=[1, 0.7, 0.7])
                vis.add_geometry(hand_mesh, reset_bounding_box=False)

            # Create object mesh
            if state['show_object'] and self.obj_mesh is not None:
                object_mesh_o3d = self.create_object_mesh(self.obj_mesh, object_pose[frame_idx], color=[0, 0.7, 0.7])
                vis.add_geometry(object_mesh_o3d, reset_bounding_box=False)

            # Add joint spheres
            if self.show_joints and hand_joints is not None:
                joints_global = (rot_global.as_matrix() @ hand_joints[frame_idx].T).T + trans_global
                joint_spheres_temp = self.create_sphere_markers(joints_global, radius=self.marker_size, color=[1, 0, 0])
                for sphere in joint_spheres_temp:
                    joint_spheres.append(sphere)
                    vis.add_geometry(sphere, reset_bounding_box=False)

            vis.poll_events()
            vis.update_renderer()

            pause_indicator = " (PAUSED)" if state['paused'] else ""
            print(f"\rFrame {frame_idx + 1}/{valid_frames}{pause_indicator}", end="", flush=True)

            if not state['paused']:
                frame_idx = (frame_idx + 1) % valid_frames

            if not vis.poll_events():
                break

            time.sleep(1.0 / self.fps)

        vis.destroy_window()
        print("\n\n✅ Visualization complete!")
        print("=" * 70)


def main():
    parser = argparse.ArgumentParser(
        description='Visualize hand trajectories from Lance/Parquet datasets',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Example:
  python examples/visualize_trajectory.py dataset.parquet 0 \\
    --mano-model assets/mano/models/MANO_RIGHT.pkl \\
    --object assets/objects/cube1.stl \\
    --show-joints \\
    --max-sequence-length 2048

Notes:
  - MANO models and object meshes are available in the assets submodule
  - Default max-sequence-length is 2048 for full visualization
  - Use larger values if your trajectories are longer
        """
    )

    parser.add_argument('dataset_path',
                       help='Path to Lance or Parquet dataset')
    parser.add_argument('trajectory_idx', type=int, default=0, nargs='?',
                       help='Index of trajectory to visualize (default: 0)')
    parser.add_argument('--mano-model', required=True,
                       help='Path to MANO model .pkl file (required)')
    parser.add_argument('--object', required=False,
                       help='Path to object STL file (optional)')
    parser.add_argument('--show-joints', action='store_true',
                       help='Show red spheres at MANO joints (21 points)')
    parser.add_argument('--marker-size', type=float, default=0.005,
                       help='Size of marker spheres in meters (default: 0.005)')
    parser.add_argument('--fps', type=float, default=60,
                       help='Animation FPS (default: 60)')
    parser.add_argument('--max-sequence-length', type=int, default=2048,
                       help='Maximum sequence length for dataloader (default: 2048, use larger for longer trajectories)')

    args = parser.parse_args()

    try:
        visualizer = TrajectoryVisualizer(
            dataset_path=args.dataset_path,
            trajectory_idx=args.trajectory_idx,
            mano_model_path=args.mano_model,
            object_path=args.object,
            show_joints=args.show_joints,
            marker_size=args.marker_size,
            fps=args.fps,
            max_sequence_length=args.max_sequence_length
        )
        visualizer.run()
        return 0
    except Exception as e:
        print(f"\n❌ Error: {e}")
        import traceback
        traceback.print_exc()
        return 1


if __name__ == '__main__':
    sys.exit(main())
