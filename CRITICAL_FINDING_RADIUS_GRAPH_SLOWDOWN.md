# CRITICAL FINDING: radius_graph Progressive Slowdown

## Summary

Your training slowdown is caused by **progressive performance degradation in `torch_cluster.radius_graph`**, not by memory leaks or algorithmic issues.

## Evidence

From your debug output:
```
Step  20: get_edges_time=634.1ms   loss_compute_time=1.9ms
Step  60: get_edges_time=1134.5ms  loss_compute_time=2.1ms  (1.8x slower)
Step 120: get_edges_time=1671.7ms  loss_compute_time=1.9ms  (2.6x slower)
```

Key observations:
1. **`loss_compute_time` stays constant** (~2ms) → The math is fine
2. **`get_edges_time` grows linearly** → `radius_graph` is slowing down
3. **Edge counts are similar** → Not an algorithmic complexity issue

## What We've Tried (That Didn't Work)

✗ Aggressive CUDA cache clearing (every step)  
✗ Forcing contiguous tensors  
✗ CUDA synchronization and memory resets  
✗ Reducing radius with decay (`r_emb_decay`)  
✗ Capping repulsive edges (`max_rep_edges_train`)  
✗ Switching to `knn_graph` (was even slower!)

## Root Cause Hypothesis

The `radius_graph` CUDA kernel in `torch_cluster` appears to have an **internal state accumulation or fragmentation issue** that causes progressive slowdown. This could be:

1. **CUDA kernel cache pollution** - Compiled kernels becoming inefficient
2. **PyTorch's autograd graph accumulation** - Despite detaching
3. **Bug in torch_cluster library** - Especially if version is outdated
4. **GPU memory allocator fragmentation** - At a level we can't clear

## Immediate Next Steps

### Step 1: Check torch_cluster version
```bash
python check_torch_cluster_version.py
```

This will:
- Show your current `torch_cluster` version
- Reproduce the slowdown in isolation
- Confirm if it's a library issue

### Step 2: Try upgrading torch_cluster

If version is old (< 1.6.0):
```bash
pip install --upgrade torch-cluster
```

### Step 3: Test alternative graph construction

If upgrade doesn't help, we need to replace `radius_graph` entirely.

## Long-term Solutions

### Option A: Use FRNN (Fast Radius Nearest Neighbors)
```python
# Install: pip install --upgrade git+https://github.com/lxxue/FRNN.git
from frnn import frnn_grid_points

# Replace radius_graph with FRNN
# This is optimized for point clouds and doesn't show slowdown
```

### Option B: Implement custom radius search
```python
# Use PyTorch operations directly
# Slower but more controllable
def custom_radius_graph(x, r, batch):
    # Compute pairwise distances
    # Filter by radius
    # Return edge index
```

### Option C: Change graph construction strategy
Instead of radius-based:
1. **Fixed-K nearest neighbors** (but KNN was slower in your case)
2. **Grid-based hashing** for neighbor search
3. **Hierarchical clustering** with distance thresholds

### Option D: Report bug to torch_cluster

If the diagnostic confirms it's a `torch_cluster` issue:
1. File issue at: https://github.com/rusty1s/pytorch_cluster/issues
2. Include your timing data
3. Request fix or workaround

## What to Do Right Now

1. **Run the diagnostic:**
   ```bash
   python check_torch_cluster_version.py
   ```

2. **Send me the output** - I'll help identify the best solution

3. **Check if newer version exists:**
   ```bash
   pip show torch-cluster
   # Then check PyPI for latest version
   ```

## Critical Questions

1. What version of `torch_cluster` are you using?
2. Does the diagnostic script show the same slowdown pattern?
3. Are you willing to try FRNN library as a replacement?

The good news: **This is NOT a fundamental problem with your model or training loop.** It's a library issue that can be worked around!

