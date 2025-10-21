#!/usr/bin/env python3
"""
Download DexCanvas dataset from HuggingFace Hub

This script downloads the DexCanvas dataset and sets up the local environment
for use with HandTrajectoryDataset.
"""

import argparse
import os
import sys
from pathlib import Path
from typing import Optional

try:
    from huggingface_hub import hf_hub_download, login, whoami
    from tqdm import tqdm
except ImportError:
    print("Error: Required packages not installed.", file=sys.stderr)
    print("Install with: pip install huggingface_hub tqdm", file=sys.stderr)
    sys.exit(1)

try:
    import pyarrow.parquet as pq
except ImportError:
    pq = None


class DatasetDownloader:
    """Download and manage DexCanvas datasets from HuggingFace Hub"""

    def __init__(
        self,
        repo_id: str,
        output_dir: Optional[str] = None,
        revision: str = "main",
        token: Optional[str] = None
    ):
        """
        Initialize downloader

        Args:
            repo_id: HuggingFace repository ID (e.g., "DEXROBOT/DexCanvas")
            output_dir: Local directory to save dataset (default: ~/.dexcanvas/datasets/)
            revision: Git revision (branch/tag/commit)
            token: HuggingFace API token
        """
        self.repo_id = repo_id
        self.revision = revision

        # Set default output directory
        if output_dir is None:
            self.output_dir = Path.home() / ".dexcanvas" / "datasets"
        else:
            self.output_dir = Path(output_dir)

        self.output_dir.mkdir(parents=True, exist_ok=True)

        # Authenticate if token provided
        if token:
            login(token=token)
        elif os.environ.get('HF_TOKEN'):
            login(token=os.environ['HF_TOKEN'])

    def download(self, filename: str = "mocap_ver0.1.parquet") -> Path:
        """
        Download dataset from HuggingFace

        Args:
            filename: Name of the file to download

        Returns:
            Path to downloaded file
        """
        print(f"Downloading {self.repo_id} (revision: {self.revision})...")
        print(f"Output directory: {self.output_dir}")

        try:
            # Download file with progress tracking
            local_path = hf_hub_download(
                repo_id=self.repo_id,
                filename=filename,
                repo_type="dataset",
                revision=self.revision,
                cache_dir=self.output_dir / "cache",
                local_dir=self.output_dir,
                local_dir_use_symlinks=False
            )

            local_path = Path(local_path)
            print(f"✓ Download complete: {local_path}")

            return local_path

        except Exception as e:
            print(f"✗ Download failed: {e}", file=sys.stderr)
            print("\nTroubleshooting:", file=sys.stderr)
            print("  1. Check repository ID is correct", file=sys.stderr)
            print("  2. For private datasets, login with: huggingface-cli login", file=sys.stderr)
            print("  3. Or provide token: --token YOUR_TOKEN", file=sys.stderr)
            sys.exit(1)

    def verify(self, dataset_path: Path) -> bool:
        """
        Verify dataset integrity

        Args:
            dataset_path: Path to dataset file

        Returns:
            True if valid, False otherwise
        """
        if not dataset_path.exists():
            print(f"✗ File not found: {dataset_path}", file=sys.stderr)
            return False

        print(f"Verifying dataset: {dataset_path}")

        # Check file size
        size_mb = dataset_path.stat().st_size / (1024 * 1024)
        print(f"  File size: {size_mb:.1f} MB")

        if size_mb < 0.1:
            print("  ✗ Warning: File size too small, may be corrupted", file=sys.stderr)
            return False

        # Verify Parquet format if pyarrow available
        if pq and dataset_path.suffix == '.parquet':
            try:
                table = pq.read_table(dataset_path)
                num_rows = table.num_rows
                num_cols = len(table.schema)
                print(f"  Rows: {num_rows}, Columns: {num_cols}")
                print(f"  Schema: {table.schema.names[:5]}{'...' if num_cols > 5 else ''}")
                print("  ✓ Parquet format valid")
            except Exception as e:
                print(f"  ✗ Parquet validation failed: {e}", file=sys.stderr)
                return False
        else:
            print("  ⚠ Skipping format validation (pyarrow not available)")

        print("✓ Verification passed")
        return True

    def setup_environment(self, dataset_path: Path):
        """
        Print instructions to set up environment

        Args:
            dataset_path: Path to dataset file
        """
        print("\n" + "=" * 60)
        print("Environment Setup")
        print("=" * 60)
        print("\nTo use this dataset with HandTrajectoryDataset, set:\n")
        print(f'  export MANO_DATASET_PATH="{dataset_path.absolute()}"')
        print("\nAdd to your shell profile (~/.bashrc or ~/.zshrc):\n")
        print(f'  echo \'export MANO_DATASET_PATH="{dataset_path.absolute()}"\' >> ~/.bashrc')
        print("\nOr pass directly when creating dataset:")
        print("  from hand_trajectory_loader import HandTrajectoryDataset")
        print(f'  dataset = HandTrajectoryDataset(lance_path="{dataset_path.absolute()}")')
        print("=" * 60)


def main():
    parser = argparse.ArgumentParser(
        description='Download DexCanvas dataset from HuggingFace Hub',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Download latest version
  python scripts/download_dataset.py --repo-id DEXROBOT/DexCanvas

  # Download to specific directory
  python scripts/download_dataset.py \\
      --repo-id DEXROBOT/DexCanvas \\
      --output-dir ./data

  # Download specific version
  python scripts/download_dataset.py \\
      --repo-id DEXROBOT/DexCanvas \\
      --revision v0.1

  # Verify existing dataset
  python scripts/download_dataset.py \\
      --verify-only \\
      --dataset-path ~/.dexcanvas/datasets/data.parquet

  # Download with authentication
  python scripts/download_dataset.py \\
      --repo-id DEXROBOT/DexCanvas \\
      --token YOUR_HF_TOKEN
        """
    )

    # Download options
    parser.add_argument(
        '--repo-id',
        type=str,
        help='HuggingFace repository ID (e.g., DEXROBOT/DexCanvas)'
    )
    parser.add_argument(
        '--output-dir',
        type=str,
        help='Output directory (default: ~/.dexcanvas/datasets/)'
    )
    parser.add_argument(
        '--revision',
        type=str,
        default='main',
        help='Git revision (branch/tag/commit, default: main)'
    )
    parser.add_argument(
        '--filename',
        type=str,
        default='mocap_ver0.1.parquet',
        help='Filename to download (default: mocap_ver0.1.parquet)'
    )
    parser.add_argument(
        '--token',
        type=str,
        help='HuggingFace API token (for private datasets)'
    )

    # Verify options
    parser.add_argument(
        '--verify-only',
        action='store_true',
        help='Only verify existing dataset, do not download'
    )
    parser.add_argument(
        '--dataset-path',
        type=str,
        help='Path to dataset file for verification'
    )

    # Environment setup
    parser.add_argument(
        '--setup-env',
        action='store_true',
        help='Show environment variable setup instructions'
    )

    args = parser.parse_args()

    # Verify only mode
    if args.verify_only:
        if not args.dataset_path:
            parser.error("--verify-only requires --dataset-path")

        dataset_path = Path(args.dataset_path).expanduser()
        downloader = DatasetDownloader(repo_id="dummy", output_dir=None)

        if downloader.verify(dataset_path):
            if args.setup_env:
                downloader.setup_environment(dataset_path)
            sys.exit(0)
        else:
            sys.exit(1)

    # Download mode
    if not args.repo_id:
        parser.error("--repo-id is required for download")

    downloader = DatasetDownloader(
        repo_id=args.repo_id,
        output_dir=args.output_dir,
        revision=args.revision,
        token=args.token
    )

    # Download
    dataset_path = downloader.download(filename=args.filename)

    # Verify
    if not downloader.verify(dataset_path):
        sys.exit(1)

    # Setup environment
    downloader.setup_environment(dataset_path)


if __name__ == '__main__':
    main()
