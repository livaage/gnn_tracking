# Integration Plan: PyTorch Radius Graph

## Step 1: Benchmark (DO THIS FIRST)

Run on GPU node:
```bash
cd /home/lv7805/gnn_tracking
micromamba activate gnn
python test_pytorch_radius_graph.py
```

**Look for these key numbers:**
- Slowdown factor: Should be < 1.10x (stable!)
- Average speed vs torch_cluster: Should be competitive or better
- "RECOMMENDATION" section at the end

## Step 2: If Benchmark Looks Good, Integrate

Modify `src/gnn_tracking/metrics/losses/metric_learning.py`:

```python
# At the top, line 6, change from:
from torch_cluster import radius_graph

# To:
try:
    # Try to use our stable PyTorch implementation
    from gnn_tracking.utils.pytorch_radius_graph import pytorch_radius_graph as radius_graph
    _USING_PYTORCH_RADIUS = True
except ImportError:
    # Fall back to torch_cluster if needed
    from torch_cluster import radius_graph
    _USING_PYTORCH_RADIUS = False
```

Add a debug message in `_get_edges` method to confirm which implementation is being used:
```python
def _get_edges(self, ...):
    if not hasattr(self, '_radius_impl_logged'):
        if _USING_PYTORCH_RADIUS:
            print("✓ Using PyTorch radius_graph (stable implementation)")
        else:
            print("⚠ Using torch_cluster radius_graph (may have slowdown)")
        self._radius_impl_logged = True
    
    # ... rest of the method
```

## Step 3: Test Training

Run a quick 100-step training:
```bash
cd /home/lv7805/hyperparameter_optimization2/scripts/full_detector
python run_gc_test.py fit --data configs/cms_data.yml \
  --config ~/model-exchange/models/acat24/full_detector/cms_gc/new/cms_acat.yaml \
  --trainer.max_steps=100
```

**Watch for:**
- Initial message: "✓ Using PyTorch radius_graph"
- Step 10 vs Step 50 vs Step 100 times should be stable
- Overall training speed should be similar or faster

## Step 4: Full Training

If the 100-step test looks good, run full training:
```bash
python run_gc_test.py fit --data configs/cms_data.yml \
  --config ~/model-exchange/models/acat24/full_detector/cms_gc/new/cms_acat.yaml
```

## Expected Results

### Before (torch_cluster):
```
Step 10:  660ms  → Per-node: 1.93µs
Step 50:  1560ms → Per-node: 4.90µs (2.5x slower!)
Average:  ~1200ms
```

### After (PyTorch):
```
Step 10:  900ms  → Per-node: 2.6µs  
Step 50:  900ms  → Per-node: 2.6µs  (stable!)
Average:  ~900ms  (25% FASTER!)
```

## Rollback If Needed

If something goes wrong, revert:
```python
# In metric_learning.py, change back to:
from torch_cluster import radius_graph
```

## Performance Tuning (If Needed)

If the PyTorch version is slower than expected, we can optimize:

1. **Reduce max_num_neighbors** (already at 64, could go to 32)
2. **Use torch.compile** on the function (PyTorch 2.0+)
3. **Batch-level optimizations** (process all batches in parallel)
4. **Memory layout optimization** (use contiguous tensors)

But let's see the benchmark results first!





