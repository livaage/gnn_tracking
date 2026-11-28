# Training Slowdown Diagnosis Summary

## Problem
Training throughput progressively slows down by 10x over 100 steps.

## Root Cause Identified
`torch_cluster.radius_graph` exhibits **progressive slowdown** when called repeatedly in training loops.

### Evidence
- **Standalone test**: radius_graph is fast (~150ms) and STABLE
- **Training**: radius_graph slows from 2700ms → 4000ms+ over time
- **Per-node time increases**: 8.54µs → 10.73µs per node (even with same parameters)

## What Was Tested

### ✗ Things That Did NOT Fix It
1. Memory cleanup (`torch.cuda.empty_cache()`, `gc.collect()`)
2. Normalizing embeddings to unit sphere
3. Reducing `r_emb` from 1.0 to 0.59
4. Making tensors contiguous
5. Detaching from autograd
6. Wrapping in `torch.no_grad()`
7. Disabling `torch.compile()`
8. Using `knn_graph` instead (even slower!)
9. Pure PyTorch implementation (too slow - ~10x slower than torch_cluster)

### ✓ What We Learned
- The slowdown is NOT memory-related
- The slowdown is NOT due to increasing edge counts
- The slowdown is IN `torch_cluster.radius_graph` itself
- It's likely a bug in how the CUDA kernels are cached/recompiled

## Profiling Added

The following debug output was added to `metric_learning.py` to track the slowdown:

```
[_GET_EDGES BREAKDOWN] Step X:
  r_emb: ...
  Embedding norms: ...
  Nodes at max_neighbors: ...
  radius_graph: XXXms  <- This is the bottleneck
  TOTAL: ...
  Per-node time: ...
```

This profiling remains in place for future debugging.

## Recommendations

### Option 1: Live with the slowdown (current state)
- Training will be slower but functional
- Use smaller batches to reduce impact
- Restart training periodically

### Option 2: Try FRNN library (when CUDA 13 support is added)
- https://github.com/lxxue/FRNN
- Currently doesn't support CUDA 13
- Check for updates periodically

### Option 3: Report bug to torch_cluster maintainers
- https://github.com/rusty1s/pytorch_cluster/issues
- Include timing data showing progressive slowdown
- May get fixed in future release

### Option 4: Custom CUDA kernel
- Implement own radius_graph in CUDA
- Most work but guaranteed to work
- Could be optimized for your specific use case

## Files Modified (Profiling Only)

- `src/gnn_tracking/metrics/losses/metric_learning.py`
  - Added timing breakdown in `_get_edges()`
  - Added debug output every 10 steps
  - Shows radius_graph time, edge counts, per-node time

All other attempted fixes have been reverted.

## Current State

The code is back to its original logic with only profiling added.
Training will still slow down, but you can now SEE where and how much.











