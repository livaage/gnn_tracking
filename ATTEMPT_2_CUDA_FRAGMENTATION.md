# Attempt #2: Aggressive CUDA Defragmentation

## Problem
`knn_graph` was too slow (worse than `radius_graph`), even though it has O(n log n) complexity.
The issue is that `radius_graph` itself is **slowing down over time** even with the same parameters:
- Step 20: 634ms
- Step 120: 1672ms (2.6x slower!)

## Hypothesis
The slowdown is NOT algorithmic - it's caused by:
1. **CUDA memory fragmentation** - as training progresses, GPU memory becomes fragmented
2. **Non-contiguous tensor layout** - tensors may become non-contiguous through operations, slowing CUDA kernels
3. **CUDA operation queuing/caching** - some internal state accumulating in PyTorch/CUDA

## Changes Made

### 1. Aggressive CUDA Cleanup (ml.py)
```python
# EVERY step:
torch.cuda.synchronize()  # Force all CUDA ops to complete
torch.cuda.empty_cache()  # Clear unused memory

# Every 5 steps:
gc.collect()  # Python garbage collection
torch.cuda.reset_peak_memory_stats()
torch.cuda.reset_accumulated_memory_stats()
```

### 2. Force Contiguous Tensors (metric_learning.py)
```python
# Before calling radius_graph, ensure contiguous memory layout
x_cont = x.contiguous()
batch_cont = batch.contiguous()
near_edges = radius_graph(x_cont, ...)
```

## Expected Results

If this works, you should see:
- `get_edges_time` stays constant instead of growing
- Possible slight overhead from synchronization (~5-10ms per step)
- But NO progressive slowdown

## What to Test

Run your training and watch for:
```
[LOSS DEBUG] Step 20: get_edges_time=XXXms
[LOSS DEBUG] Step 60: get_edges_time=XXXms  <- should be similar
[LOSS DEBUG] Step 120: get_edges_time=XXXms  <- should be similar
```

## If This Doesn't Work

The problem might be in the `torch_cluster` library's `radius_graph` implementation itself.
We may need to:
1. Check for updates to `torch_cluster`
2. Implement our own radius graph using PyTorch ops
3. Use a different graph construction strategy entirely

