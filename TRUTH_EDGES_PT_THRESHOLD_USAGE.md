# Truth Edges PT Threshold Feature

## Overview

The point cloud builder now supports filtering truth edges based on a pt (transverse momentum) threshold. This allows you to only create truth edges for particles that meet a minimum pt requirement, which can be useful for focusing on higher-quality tracks.

## Usage

### In Point Cloud Builder Initialization

When creating a point cloud builder instance, you can specify the `pt_threshold_for_truth_edges` parameter:

```python
from gnn_tracking.preprocessing.point_cloud_builder import TrackMLPointCloudBuilder

# Create builder with pt threshold of 0.9 GeV
builder = TrackMLPointCloudBuilder(
    outdir="output/",
    indir="input/trackml_data/",
    detector_config="detectors.csv.gz",
    n_sectors=1,
    pixel_only=True,
    add_true_edges=True,
    pt_threshold_for_truth_edges=0.9,  # Only include truth edges for particles with pt >= 0.9 GeV
    data_type="TrackML",
)

builder.process()
```

### Direct Function Usage

You can also use the `get_truth_edge_index` function directly with pt filtering:

```python
import numpy as np
from gnn_tracking.preprocessing.point_cloud_builder import BasePointCloudBuilder

# Example hit data
particle_ids = np.array([1, 1, 2, 2, 3, 3])  # Particle assignments for each hit
pt_values = np.array([0.5, 0.5, 1.5, 1.5, 0.3, 0.3])  # pt value for each hit

# Get all truth edges (no filtering)
edges_all = BasePointCloudBuilder.get_truth_edge_index(particle_ids)
# Result: edges connecting all hits from the same particle

# Get truth edges only for particles with pt >= 1.0 GeV
edges_filtered = BasePointCloudBuilder.get_truth_edge_index(
    particle_ids,
    pt=pt_values,
    pt_threshold=1.0
)
# Result: edges only for particle 2 (which has pt=1.5 >= 1.0)
```

## Parameters

- **`pt_threshold_for_truth_edges`** (float, default: 0.0)
  - Minimum pt value (in GeV) for particles to be included in truth edge generation
  - A value of 0.0 means no filtering (all particles included)
  - Only hits from particles with `pt >= pt_threshold_for_truth_edges` will have truth edges created
  
## Behavior

- Hits with `particle_id == -1` are always skipped (regardless of pt threshold)
- The pt threshold is applied per-hit based on the pt value of that hit
- If a particle has some hits above the threshold and some below, only the hits above the threshold are included
- Particles with only one hit above the threshold will have no edges (need at least 2 hits to form an edge)

## Use Cases

1. **Training on high-quality tracks**: Set a pt threshold (e.g., 0.9 GeV) to focus training on particles that are more likely to be reconstructed successfully

2. **Reducing computational cost**: Higher pt thresholds result in fewer truth edges, which can speed up training and inference

3. **Physics analysis**: Filter to specific pt ranges relevant to your physics study

## Example with Real Data

```python
# Recommended configuration for TrackML with focus on high-pt tracks
builder = TrackMLPointCloudBuilder(
    outdir="output/high_pt/",
    indir="input/trackml/",
    detector_config="detectors.csv.gz",
    n_sectors=1,
    pixel_only=True,
    add_true_edges=True,
    pt_threshold_for_truth_edges=0.9,  # Focus on pt >= 0.9 GeV
    remove_noise=True,  # Remove noise hits
    data_type="TrackML",
)

builder.process(start=0, stop=10)  # Process first 10 events
```

## Notes

- This feature only affects truth edge generation; all hits are still included in the output point clouds
- The pt values must be available in the hits dataframe when `to_pyg_data` is called
- Backward compatible: default value of 0.0 maintains original behavior of including all particles








