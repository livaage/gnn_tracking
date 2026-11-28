# MuP Transfer GNN MLP

This directory contains files for implementing MuP (Maximal Update Parametrization) transfer learning with Graph Neural Networks and Multi-Layer Perceptrons for particle tracking.

## Prerequisites

Before using these files, you need to set up the main GNN Tracking environment. Please follow the installation instructions from the main repository:

**📋 Installation Instructions**: [GNN Tracking Installation Guide](https://github.com/gnn-tracking/gnn_tracking/tree/main)

### Quick Setup Summary:
1. Install micromamba (or conda)
2. Set up environment with `environment/*.yml` files
3. Run `pip3 install -e '.[testing,dev]'` from the main repo directory
4. Run `pytest` to verify installation

## Files in This Directory

- `src/gnn_tracking/models/mlp.py` - MLP model implementation with MuP support
- `src/gnn_tracking/models/graph_construction.py` - Graph construction utilities
- `src/gnn_tracking/preprocessing/point_cloud_builder.py` - Point cloud preprocessing (with memory leak fixes)

## Usage

### 1. Set Up Environment
```bash
# Navigate to the main GNN tracking repository
cd /path/to/gnn_tracking

# Activate the environment (follow main repo instructions)
# Then copy these files to your working directory or add to Python path
```

### 2. Import and Use
```python
# Import the models
from gnn_tracking.models.mlp import MLP
from gnn_tracking.models.graph_construction import GraphBuilder
from gnn_tracking.preprocessing.point_cloud_builder import CMSPointCloudBuilder

# Use the models as needed
# (See main repository documentation for detailed usage examples)
```

### 3. Memory Management
The point cloud builder includes memory leak fixes for processing large datasets. The fixes include:
- Automatic garbage collection
- Memory cache clearing
- Proper resource cleanup

## Notes

- These files are designed to work with the main GNN Tracking framework
- Make sure to follow the main repository's data preparation steps
- The memory leak fixes in `point_cloud_builder.py` help with processing large datasets efficiently

## Troubleshooting

If you encounter issues:
1. Ensure the main GNN Tracking environment is properly installed
2. Check that all dependencies are available
3. Verify file paths and imports
4. Refer to the main repository's documentation and issues

## Contributing

This is a specialized implementation for MuP transfer learning. For general GNN Tracking contributions, please refer to the main repository: [gnn-tracking/gnn_tracking](https://github.com/gnn-tracking/gnn_tracking)
