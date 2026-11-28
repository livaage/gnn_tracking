# Training Slowdown Fixes Applied

## Summary

I've identified and fixed multiple potential causes of your progressive training slowdown. The main issues were:

1. **O(n²) memory operations in StandardError metric** (CRITICAL)
2. **Potential memory leaks from DataLoader** (MEDIUM)
3. **Insufficient memory cleanup during training** (MEDIUM)
4. **Tensor references not being properly released** (MEDIUM)

## Files Modified

### 1. `src/gnn_tracking/utils/lightning.py`
**Issue:** The `StandardError` metric was using `torch.cat()` to accumulate values, which creates a new tensor on each update and copies all previous values. This is O(n²) in both time and memory.

**Fix:** Changed to use a Python list that only converts to tensor when computing the final result:
```python
# Before: O(n²) tensor concatenation
self.values = torch.cat((self.values, x_cpu))

# After: O(1) list append
self.values.append(float(x.item()))
```

**Impact:** This eliminates exponential slowdown from metric logging.

---

### 2. `src/gnn_tracking/utils/loading.py`
**Issues:**
- `pin_memory=True` can cause memory fragmentation with multi-process workers
- `persistent_workers=True` (default when `num_workers > 0`) keeps worker processes alive, which can accumulate memory

**Fix:**
- Set `pin_memory` to only enable when CUDA is available
- Explicitly set `persistent_workers=False` to force worker processes to restart, clearing accumulated memory

```python
return DataLoader(
    dataset,
    batch_size=self._configs[key].get("batch_size", 1),
    num_workers=num_workers,
    sampler=sampler,
    pin_memory=torch.cuda.is_available(),  # Only pin if using CUDA
    persistent_workers=False if num_workers > 0 else False,  # Don't persist workers
)
```

**Impact:** Prevents memory accumulation in DataLoader worker processes.

---

### 3. `src/gnn_tracking/training/ml.py`
### 4. `src/gnn_tracking/training/tc.py`
### 5. `src/gnn_tracking/training/ec.py`

**Issues:**
- CUDA cache was only cleared every 50 steps (potentially too infrequent)
- No Python garbage collection
- Logged metrics might retain references to tensors
- Intermediate tensors (out, loss_dct) not explicitly deleted

**Fixes Applied:**

1. **More frequent CUDA cache clearing** (every 10 steps instead of 50):
```python
if batch_idx % 10 == 0 and torch.cuda.is_available():
    torch.cuda.empty_cache()
```

2. **Added periodic garbage collection** (every 50 steps):
```python
if batch_idx % 50 == 0:
    import gc
    gc.collect()
```

3. **Ensure logged values are detached from computation graph**:
```python
# Convert all tensor values to Python floats before logging
loss_dct_clean = {k: float(v) if isinstance(v, torch.Tensor) else v
                  for k, v in loss_dct.items()}
```

4. **Explicit tensor deletion**:
```python
# Explicitly delete intermediate tensors to help with memory management
del out, loss_dct
```

**Impact:** Prevents memory fragmentation, ensures proper cleanup, and avoids retaining computation graphs.

---

## Testing the Fixes

### Step 1: Use the Diagnostic Script

I've created a diagnostic script at `diagnose_slowdown.py`. Use it to monitor your training:

```python
from diagnose_slowdown import DiagnosticCallback

trainer = Trainer(
    callbacks=[DiagnosticCallback(log_interval=10)],
    # ... other args
)
```

This will print detailed memory and timing diagnostics every 10 steps, helping you verify:
- Training throughput remains stable
- Memory usage doesn't grow
- No progressive slowdowns occur

### Step 2: Run a Test Training Session

Run your normal training for at least 100 steps and monitor:

1. **Step time should remain constant** (not increase over time)
2. **GPU memory should be stable** (not grow linearly)
3. **CPU memory should be stable** (not grow linearly)
4. **Throughput (samples/sec) should remain constant**

### Step 3: Compare Before/After

The diagnostic script will show you:
- Current vs. initial throughput
- Slowdown factor (should stay at ~1.0x, not grow to 10x)
- Memory growth (should be near 0 GB)

---

## Expected Results

**Before fixes:**
- Training slows down by 10x over 100 steps
- Memory usage grows linearly
- Step time increases from ~1s to ~10s

**After fixes:**
- Training throughput remains constant
- Memory usage is stable
- Step time stays consistent (±10%)

---

## If Issues Persist

If you still experience slowdowns after these fixes, the issue may be in:

1. **Data loading/preprocessing** - Check `point_cloud_builder` (there's already a known memory leak fix documented in `MEMORY_LEAK_FIX_SUMMARY.md`)

2. **Model architecture** - Some models may accumulate buffers or caches

3. **Loss function** - Complex loss calculations might have hidden tensor accumulations

See `TRAINING_SLOWDOWN_ANALYSIS.md` for a comprehensive analysis of all potential issues and additional debugging strategies.

---

## Additional Optimizations to Try (if needed)

### Option 1: Disable DataLoader Workers Entirely
If problems persist, try training with `num_workers=0`:
```python
# In your training config
data:
  cpus: 0
```

This eliminates multi-process complications but may slow down data loading.

### Option 2: Use Gradient Accumulation Instead of Larger Batches
If you're using large batch sizes, try smaller batches with gradient accumulation:
```python
trainer = Trainer(
    accumulate_grad_batches=4,  # Effective batch size = batch_size * 4
)
```

### Option 3: Profile with PyTorch Profiler
For deeper investigation:
```python
from torch.profiler import profile, ProfilerActivity

with profile(
    activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
    profile_memory=True,
    record_shapes=True
) as prof:
    # Run a few training steps
    for i in range(10):
        trainer.training_step(batch, i)

print(prof.key_averages().table(sort_by="self_cuda_memory_usage", row_limit=20))
```

---

## Rollback Instructions

If these fixes cause any issues, you can revert by:

```bash
cd /home/lv7805/gnn_tracking
git diff HEAD  # Review changes
git checkout -- src/gnn_tracking/utils/lightning.py
git checkout -- src/gnn_tracking/utils/loading.py
git checkout -- src/gnn_tracking/training/ml.py
git checkout -- src/gnn_tracking/training/tc.py
git checkout -- src/gnn_tracking/training/ec.py
```

---

## Questions?

If you need more help, please provide:
1. Which training module you're using (MLModule, TCModule, or ECModule)
2. Output from the diagnostic script
3. Your training config (batch size, num workers, etc.)
4. Memory usage patterns (does it grow linearly or stay constant?)


