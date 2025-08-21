# PRD: MANO Parameter Naming and Structure Improvement

## Problem Statement

The current naming convention for MANO hand model parameters in the codebase is misleading and causes confusion:

- **Current name**: `hand_pose` suggests 3D positions or full pose information
- **Actual content**: 45 axis-angle rotation parameters (15 joints × 3 values each)
- **Developer confusion**: The name doesn't convey that these are rotations, not positions

This naming ambiguity makes the codebase harder to understand and maintain, especially for developers unfamiliar with MANO's internal representation.

## Background

### MANO Model Structure
- MANO represents hand articulation through 15 joints with 3 rotational degrees of freedom each
- Parameters are in axis-angle format: 3D vectors where direction = rotation axis, magnitude = rotation angle
- Values range within [-π, π] radians
- The 45 parameters are hierarchical joint rotations, not Cartesian positions

### Current Implementation
- Data stored as `[B, T, 45]` tensors throughout the codebase
- Named `hand_pose` in dataset outputs, batch dictionaries, and model inputs
- Used in ~60+ locations across examples, tests, and core dataset code

## Proposed Solution

### 1. Naming Improvements

**Primary change**: Rename `hand_pose` → `mano_rotations`

**Rationale**:
- "rotations" clearly indicates these are angular parameters
- "mano" prefix maintains connection to the MANO model
- Removes ambiguity about whether these are positions or rotations

**Alternative names considered**:
- `joint_rotations`: Clear but less specific to MANO
- `mano_joint_angles`: Slightly misleading (axis-angle ≠ euler angles)
- `articulation_params`: Too generic

### 2. Optional Structural Reshape

**Current**: `[B, T, 45]` - Flat representation
**Proposed option**: `[B, T, 15, 3]` - Structured representation

**Benefits of reshape**:
- Makes joint structure explicit in tensor shape
- Enables per-joint operations without manual indexing
- Self-documenting tensor dimensions

**Implementation approach**:
```python
# Store internally as [B, T, 15, 3]
mano_rotations = data['mano_rotations']  # [B, T, 15, 3]

# Reshape for MANO forward pass
mano_input = mano_rotations.reshape(B, T, -1)  # [B, T, 45]
```

### 3. Migration Strategy

#### Phase 1: Add Compatibility Layer (v0.3.0)
- Add `mano_rotations` field alongside existing `hand_pose`
- Emit deprecation warning when `hand_pose` is accessed
- Update documentation with clear explanation

```python
def __getitem__(self, idx):
    result = {
        'mano_rotations': rotations,  # New field
        'hand_pose': rotations,  # Deprecated, for compatibility
        ...
    }
    
@property
def hand_pose(self):
    warnings.warn(
        "hand_pose is deprecated, use mano_rotations instead",
        DeprecationWarning
    )
    return self.mano_rotations
```

#### Phase 2: Update Examples (v0.3.x)
- Update all example scripts to use `mano_rotations`
- Update tests to verify both fields work
- Update README and documentation

#### Phase 3: Remove Deprecated Field (v0.4.0)
- Remove `hand_pose` field entirely
- Clean up compatibility code
- Major version bump due to breaking change

## Success Metrics

1. **Code clarity**: New developers understand data structure without confusion
2. **Migration smoothness**: Existing users can migrate with clear deprecation path
3. **Documentation quality**: Clear explanation of MANO parameters in docs
4. **API consistency**: Naming aligns with other MANO-related fields

## Timeline

- **Week 1**: Implement compatibility layer with both field names
- **Week 2**: Update documentation and examples
- **Week 3**: Release v0.3.0 with deprecation warnings
- **Month 2**: Remove deprecated fields in v0.4.0

## Risks and Mitigations

### Risk 1: Breaking existing user code
**Mitigation**: Gradual deprecation with compatibility period

### Risk 2: Inconsistency during migration
**Mitigation**: Support both names temporarily, clear migration guide

### Risk 3: Performance impact from reshaping
**Mitigation**: Reshape only when needed, benchmark performance

## Open Questions

1. Should we also rename other MANO-related fields for consistency?
   - `hand_shape` → `mano_shape_params`?
   - `hand_trans` → `mano_translation`?
   - `hand_rot` → `mano_global_rotation`?

2. Should the reshape to `[B, T, 15, 3]` be:
   - Always applied (structural clarity)
   - Optional via dataset parameter
   - Only in documentation/examples

3. How long should the deprecation period be?
   - 1 month (aggressive)
   - 3 months (standard)
   - 6 months (conservative)

## Decision

**Status**: Proposed
**Decision maker**: Dataset team lead
**Target decision date**: End of current sprint

## References

- [MANO: Modeling and Capturing Hands and Bodies Together](https://mano.is.tue.mpg.de/)
- Issue #XX: "Confusion about hand_pose tensor contents"
- Current dataset documentation: `/README.md`