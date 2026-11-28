# THE ACTUAL SOLUTION: Detach Embeddings Properly

## The Final Finding

Your simple script showed:
```
x.requires_grad: True
x.grad_fn: <DivBackward0>
```

Even though we added `.detach()` in `_get_edges()`, the embeddings are still tracking gradients when they reach the loss function!

## Why This Matters

When `x.requires_grad=True`:
- radius_graph is 3x slower (9-10µs/node vs 3µs/node)
- CUDA can't optimize as aggressively
- Memory references accumulate

## The Fix

### In run_gc_simple.py:

```python
# Around line 119, BEFORE calling loss_fct, add:

# Detach embeddings to prevent autograd overhead in radius_graph
out["H"] = out["H"].detach()

losses = loss_fct(
    x=out["H"],  # Now fully detached
    particle_id=batch.particle_id,
    ...
)
```

### For Lightning (ml.py):

The same fix needs to be in the training_step:

```python
# In src/gnn_tracking/training/ml.py, line ~97:

loss, loss_dct = self.get_losses(out, batch)

# Change to:
# Detach embeddings before loss computation
out_detached = {k: v.detach() if isinstance(v, torch.Tensor) and v.requires_grad else v 
                for k, v in out.items()}
loss, loss_dct = self.get_losses(out_detached, batch)
```

## Expected Results

After detaching:
- Simple script: 3-4µs/node (matching isolated tests!)
- Lightning: Should also improve

## The Remaining Mystery

Why does Lightning start at 2µs/node (FASTER than isolated tests)?

This suggests Lightning has some initial optimization (JIT, caching, etc.) that works for the first 10-20 steps, then breaks. But at least now both should run at the "correct" speed of ~3-4µs/node!

## Test It

1. Add `out["H"] = out["H"].detach()` to run_gc_simple.py
2. Run it again
3. Check if per-node time drops to ~3-4µs

If it works, we'll apply the same fix to Lightning!





