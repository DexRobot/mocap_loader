from abc import ABC, abstractmethod
from typing import Dict, Any, Optional


class DataAdapter(ABC):
    """Abstract base class for trajectory data adapters.

    Adapters handle loading different file formats and data structures,
    converting them to a standardized internal format.
    """

    @staticmethod
    @abstractmethod
    def open_dataset(path: str):
        """Open a dataset from the given path.

        Args:
            path: Path to dataset file

        Returns:
            Dataset object that can be used with load()
        """
        pass

    @abstractmethod
    def load(self, dataset, row_idx: int, raw_data: Optional[Dict] = None) -> Dict[str, Any]:
        """Load and convert trajectory data to standard format.

        Args:
            dataset: Dataset object (from open_dataset)
            row_idx: Row index of the trajectory in the dataset
            raw_data: Optional pre-loaded raw data to avoid re-reading

        Returns:
            Dictionary with standardized fields:
                - mano_pose: np.ndarray [T, 45] - MANO pose parameters
                - mano_shape: np.ndarray [10] or [T, 10] - MANO shape parameters
                - mano_translation: np.ndarray [T, 3] - Global translation
                - mano_global_rotation: np.ndarray [T, 3] - Global rotation
                - object_pose: np.ndarray [T, 6] - Object 6D pose
                - timestamp: np.ndarray [T] - Frame timestamps
                - fps: float - Frame rate in Hz
                - num_frames: int - Total number of frames
                - active_start_frame: int - Start of active manipulation
                - active_end_frame: int - End of active manipulation
                - verts: np.ndarray [T, 778, 3] - Optional hand vertices
                - joints: np.ndarray [T, 21, 3] - Optional hand joints
        """
        pass

    @staticmethod
    @abstractmethod
    def can_handle(path: str, data: Optional[Dict] = None) -> bool:
        """Check if this adapter can handle the given data.

        Args:
            path: File path
            data: Optional pre-loaded data for structure detection

        Returns:
            True if this adapter can handle the data
        """
        pass
