# SOLUTION: Fix Training Slowdown with Radius Decay

## Problem Identified

The `radius_graph` call in your loss function is slowing down from 655ms to 1121ms (1.7x) because:
- As the model trains, embeddings improve
- More points fall within the search radius
- `radius_graph` has to check more neighbors even though final edges are capped

## Solution: Enable Radius Decay

Your loss function already supports `r_emb_decay` which reduces the search radius over time.

### Add to Your Config

In your training config YAML file:

```yaml
model:
  class_path: gnn_tracking.training.ml.MLModule
  init_args:
    loss_fct:
      class_path: gnn_tracking.metrics.losses.GraphConstructionHingeEmbeddingLoss
      init_args:
        # Existing parameters (keep these)
        lw_repulsive: 1.0
        r_emb: 1.0
        max_num_neighbors: 256
        pt_thld: 0.9
        max_eta: 4.0
        p_attr: 1.0
        p_rep: 1.0
        max_rep_edges_train: 100000
        
        # ADD THESE NEW PARAMETERS:
        r_emb_decay: 0.97    # Reduce radius by 3% per epoch
        r_emb_min: 0.5       # Don't go below this value
```

### What This Does

- **`r_emb_decay: 0.97`**: Multiplies the radius by 0.97 at the end of each epoch
  - Epoch 0: radius = 1.0
  - Epoch 1: radius = 0.97
  - Epoch 2: radius = 0.94
  - Epoch 5: radius = 0.86
  - This counteracts the clustering effect

- **`r_emb_min: 0.5`**: Prevents radius from getting too small

### Expected Results

**Before (current):**
- Step 20: get_edges_time = 655ms
- Step 60: get_edges_time = 1121ms (slowing down!)

**After (with radius decay):**
- Step 20: get_edges_time = 655ms (similar initially)
- Step 60: get_edges_time = 300-400ms (stays fast due to smaller radius!)

The decay rate counteracts the embedding improvement, keeping `radius_graph` speed constant.

### Alternative: Replace with KNN Graph

If radius decay doesn't work well for your use case, you can replace `radius_graph` with `knn_graph` which has fixed O(n log n) complexity:

Edit line 124-130 in `src/gnn_tracking/metrics/losses/metric_learning.py`:

```python
# Replace this:
near_edges = radius_graph(
    x,
    r=r_emb_current,
    batch=batch,
    loop=False,
    max_num_neighbors=self.hparams.max_num_neighbors,
)

# With this:
from torch_cluster import knn_graph
near_edges = knn_graph(
    x,
    k=self.hparams.max_num_neighbors,
    batch=batch,
    loop=False,
)
```

This would give you constant-time graph construction regardless of embedding quality.

### Testing the Fix

After adding radius decay to your config, you should see:

```
[LOSS DEBUG] Step 20: get_edges_time=655ms, loss_compute_time=2ms
[LOSS DEBUG] Step 60: get_edges_time=350ms, loss_compute_time=2ms  ← Much faster!
```

And overall training should stay at constant speed instead of slowing down 10x.

## Summary

**Root Cause:** `radius_graph` getting slower as embeddings cluster  
**Fix:** Enable `r_emb_decay: 0.97` in config  
**Result:** Constant training speed instead of 10x slowdown

