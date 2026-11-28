# Alternative Fix: Cap Repulsive Edges

## The Real Problem

Even with `r_emb: 0.4`, you might still have issues because:

1. **torch_cluster bug is real**: Per-node time increases (2.42µs → 3.50µs) even with stable parameters
2. **Your embeddings are very clustered**: Finding 128+ neighbors within r=0.6
3. **Batch size varies**: 289k → 394k → 304k nodes creates unpredictable load

## Additional Fix: Limit Repulsive Edges

The loss function already supports `max_rep_edges_train` parameter (I can see it in the code). This caps the number of repulsive edges used for training, which can:
- Limit memory usage
- Speed up loss computation
- Make training more predictable

### Add to your config:

```yaml
loss_fct:
  class_path: gnn_tracking.metrics.losses.metric_learning.GraphConstructionHingeEmbeddingLoss
  init_args:
    normalize_embeddings: true
    rep_normalization: "n_hits_oi"
    r_emb: 0.4
    debug_timing: true
    max_num_neighbors: 128
    
    # NEW: Cap repulsive edges to make training stable
    max_rep_edges_train: 10000000  # 10M edges max
    
    pt_thld: 0.9
    p_attr: 2.0
    p_rep: 2.0
    lw_repulsive: 0.06
```

This will randomly sample 10M repulsive edges if more are found, keeping training fast and stable.

## Even More Aggressive Fix: Lower max_num_neighbors

Currently you have `max_num_neighbors: 128`, which means each node can have up to 128 neighbors.

Try reducing this:

```yaml
max_num_neighbors: 64  # Half of current
```

This will:
- Force radius_graph to stop at 64 neighbors per node
- Reduce edge count by up to 50%
- Make training faster
- Still provide enough context for learning

### Expected Results with max_num_neighbors: 64

Instead of:
```
Step 90: 50.8M edges, 1378ms
```

You'd get:
```
Step 90: ~25M edges, ~600-700ms
```

## Recommended Configuration (Aggressive)

```yaml
loss_fct:
  class_path: gnn_tracking.metrics.losses.metric_learning.GraphConstructionHingeEmbeddingLoss
  init_args:
    normalize_embeddings: true
    rep_normalization: "n_hits_oi"
    r_emb: 0.35                    # Lower radius
    max_num_neighbors: 64          # Half the neighbors
    max_rep_edges_train: 8000000   # Cap at 8M
    debug_timing: true
    pt_thld: 0.9
    p_attr: 2.0
    p_rep: 2.0
    lw_repulsive: 0.06
```

This should give you:
- ~10-15M edges per batch
- ~300-500ms per batch
- More stable training

## The Nuclear Option: Periodic Restarts

If the torch_cluster slowdown persists NO MATTER WHAT, you can:

### Option 1: Checkpoint and Restart
Train for 50 epochs, save checkpoint, restart from checkpoint for next 50 epochs.

### Option 2: Clear CUDA State Periodically
Add aggressive cache clearing in your training loop (every N steps).

But let's try the r_emb and max_num_neighbors fixes first!





