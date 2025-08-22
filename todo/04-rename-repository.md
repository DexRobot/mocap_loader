# Task: Rename Repository and Package

**Priority**: High (do first to avoid confusion)  
**Effort**: 30 minutes  
**Impact**: High - Accurate naming

## Problem

- "MANO" is misleading - data is from real humans, not MANO model
- "dataset" is too generic - this is a data loader

## New Name

`hand_trajectory_loader`

## Changes Required

1. **Rename directories**:
   ```bash
   mv mano_dataset/ hand_trajectory_loader/
   ```

2. **Update imports** in all files:
   ```python
   # Old
   from hand_trajectory_loader import HandTrajectoryDataset
   
   # New  
   from hand_trajectory_loader import HandTrajectoryDataset
   ```

3. **Rename main class**:
   ```python
   HandTrajectoryDataset → HandTrajectoryDataset
   ```

4. **Update setup.py**:
   ```python
   name='hand-trajectory-loader'
   ```

5. **Search and replace**:
   ```bash
   # Fix all imports
   find . -type f -name "*.py" -exec sed -i 's/mano_dataset/hand_trajectory_loader/g' {} +
   find . -type f -name "*.py" -exec sed -i 's/HandTrajectoryDataset/HandTrajectoryDataset/g' {} +
   ```

6. **Run tests** to make sure nothing broke

That's it. No migration guides, no backwards compatibility, just rename and move on.