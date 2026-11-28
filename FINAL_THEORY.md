# Final Theory: CUDA Context Pollution in Training

## What We've Proven

1. ✅ **radius_graph IS stable in isolation** (0.88x over 150 different batches)
2. ✅ **Nothing accumulates** (memory, objects, tensors all stable)
3. ❌ **radius_graph STILL slows in training** (8.11µs → 15.56µs per node)

## The Mystery

```
Isolated (no training):     3.2-3.8µs per node (stable, scales linearly)
Training Step 30:           8.11µs per node
Training Step 40:           15.56µs per node (92% slower for 33% more nodes!)
```

**Question**: Why is radius_graph 2-4x slower in training AND scales non-linearly?

## Hypothesis: CUDA Stream/Context Pollution

In training, radius_graph is called within:
1. **Active autograd context** (even after detach, the context exists)
2. **Active CUDA streams** from model forward/backward
3. **Mixed precision context** (if enabled)
4. **PyTorch Lightning's execution context**

Any of these could:
- Force radius_graph to use a different CUDA stream
- Prevent kernel fusion optimizations
- Cause kernel recompilation
- Interfere with CUDA's asynchronous execution

## The Test We Need

Call radius_graph in the EXACT SAME CONTEXT as training:
- Inside a model forward pass
- With autograd enabled
- With optimizer.step() calls
- Within PyTorch Lightning's training loop

But do it in a minimal way to isolate the cause.

## Possible Fixes (If Context Pollution is Confirmed)

### Option 1: Force CUDA Stream Isolation
```python
# Before radius_graph
with torch.cuda.stream(torch.cuda.Stream()):
    near_edges = radius_graph(x, r, batch, ...)
```

### Option 2: Disable Autograd for Graph Construction
```python
# Already tried with .detach(), but maybe need stronger isolation
with torch.no_grad():
    with torch.cuda.amp.autocast(enabled=False):
        near_edges = radius_graph(x.detach(), r, batch, ...)
```

### Option 3: Move Graph Construction Outside Training Context
Pre-build graphs offline (but you're doing metric learning, so this won't work)

### Option 4: Accept and Mitigate
- Reduce max_num_neighbors further
- Use smaller r_emb
- Live with the slowdown

## Next Step

Since radius_graph is proven stable in isolation but slow in training, and nothing is accumulating, the issue must be **CUDA context interference**.

We need to either:
1. Figure out what context is interfering
2. Or work around it by reducing the workload (smaller r_emb, fewer neighbors)

Given that isolated tests work fine, this is a very unusual interaction between torch_cluster and PyTorch's training infrastructure.





