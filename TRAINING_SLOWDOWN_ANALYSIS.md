# Training Throughput Slowdown Analysis

## Problem
Training throughput gets progressively slower within a matter of a few steps. Over 100 steps it slows down by a factor of 10.

## Potential Root Causes Identified

### 1. **StandardError Metric Accumulation** (HIGH PRIORITY)
**Location:** `src/gnn_tracking/utils/lightning.py:156-174`

**Issue:** The `StandardError` metric accumulates values using `torch.cat()` which creates new tensors each time:

```python
def update(self, x: Tensor):
    # Ensure x is on CPU to avoid fragmentation  
    x_cpu = x.cpu() if x.is_cuda else x
    self.values = torch.cat((self.values, x_cpu))  # Creates new tensor each time!
```

**Problem:**
- Creates a new tensor for EVERY logged metric on EVERY batch
- Memory allocation grows linearly with number of steps
- Causes memory fragmentation and reallocation overhead
- Gets worse as the tensor gets larger (O(n) copy each time)

**Impact:** This is used in `log_dict_with_errors()` which is called during **validation** steps, not training. But if you're running validation frequently or have validation during training, this could be the culprit.

**Solution:** Replace `torch.cat` with a list append or use a pre-allocated tensor.

---

### 2. **Data Loader Memory Leak** (MEDIUM PRIORITY)
**Location:** `src/gnn_tracking/utils/loading.py:151-175`

**Issue:** The `TrackingDataset.get()` method loads data but may not properly release memory, especially with the `point_cloud_builder`:

```python
def get(self, idx: int) -> Data:
    if self.point_cloud_builder is None:
        data = torch.load(self._processed_paths[idx])
        # ... processing ...
        return data
    
    # Complex logic with file_number tracking
    if self.file_number != self.prev_file_number:
        self.sector_results = self.point_cloud_builder.process(...)  # May accumulate
```

**Problem:**
- `sector_results` may hold references to old data
- `point_cloud_builder` already has known memory leak issues (see MEMORY_LEAK_FIX_SUMMARY.md)

---

### 3. **PyTorch DataLoader Workers Not Releasing Memory** (HIGH PRIORITY)
**Location:** `src/gnn_tracking/utils/loading.py:355-361`

**Issue:**
```python
return DataLoader(
    dataset,
    batch_size=self._configs[key].get("batch_size", 1),
    num_workers=max(1, min(n_samples, self._cpus)),  # Multiple workers
    sampler=sampler,
    pin_memory=True,  # Pins memory - can cause fragmentation
)
```

**Problem:**
- `pin_memory=True` can cause memory fragmentation over time
- Multi-process workers may not release GPU memory properly
- Worker processes may accumulate cached data

**Known PyTorch Issue:** When using `num_workers > 0`, worker processes can accumulate memory that's not released until they're terminated.

---

### 4. **Computation Graph Not Being Released** (LOW-MEDIUM PRIORITY)
**Location:** `src/gnn_tracking/training/base.py:53`

**Observation:** The `log_dict_with_errors` creates CPU tensors:
```python
self._uncertainties[k](torch.tensor([float(v)], device='cpu'))
```

This should be fine since it's converting to float first, but worth double-checking that `v` is properly detached.

---

### 5. **GPU Memory Fragmentation** (MEDIUM PRIORITY)
**Location:** `src/gnn_tracking/training/ml.py:69-71`

**Current Mitigation:**
```python
if batch_idx % 50 == 0 and torch.cuda.is_available():
    torch.cuda.empty_cache()
```

**Problem:** This only clears the cache every 50 steps, and `empty_cache()` doesn't actually free memory - it just releases cached memory back to the OS. If fragmentation is severe, this won't help.

---

### 6. **Logging History Accumulation** (LOW PRIORITY)
PyTorch Lightning accumulates logged metrics in memory. With `on_step=True` logging in the training step, this could grow large.

---

## Recommended Fixes (Priority Order)

### Fix 1: Optimize StandardError Metric (CRITICAL)

Replace the `StandardError.update()` method to use a list instead of tensor concatenation:

```python
class StandardError(Metric):
    def __init__(self):
        super().__init__()
        self.add_state("values", default=[], dist_reduce_fx="cat")
    
    def update(self, x: Tensor):
        # Store as Python float to avoid any tensor references
        self.values.append(float(x))
    
    def compute(self):
        if not self.values:
            return torch.tensor(0.0)
        values_tensor = torch.tensor(self.values, device='cpu')
        return torch.std(values_tensor) / math.sqrt(len(values_tensor))
```

### Fix 2: Add Explicit Memory Cleanup in Training Step

```python
@tolerate_some_oom_errors
def training_step(self, batch: Data, batch_idx: int) -> Tensor | None:
    # Clear CUDA cache more frequently
    if batch_idx % 10 == 0 and torch.cuda.is_available():
        torch.cuda.empty_cache()
        # Force garbage collection
        import gc
        gc.collect()
    
    batch = self.data_preproc(batch)
    out = self(batch, _preprocessed=True)
    loss, loss_dct = self.get_losses(out, batch)
    
    # Ensure metrics are fully detached
    loss_dct_clean = {k: float(v) if isinstance(v, torch.Tensor) else v 
                      for k, v in loss_dct.items()}
    
    self.log_dict(
        add_key_suffix(loss_dct_clean, "_train"),
        prog_bar=True,
        on_step=True,
        batch_size=self.trainer.train_dataloader.batch_size,
    )
    
    # Explicitly delete intermediate tensors
    del batch, out, loss_dct
    
    return loss
```

### Fix 3: Disable Pin Memory or Reduce Workers

Try disabling `pin_memory` and reducing workers to see if it helps:

```python
return DataLoader(
    dataset,
    batch_size=self._configs[key].get("batch_size", 1),
    num_workers=0,  # Try with 0 first to test
    sampler=sampler,
    pin_memory=False,  # Try disabling this
    persistent_workers=False,  # Don't persist workers
)
```

### Fix 4: Add Training Epoch End Cleanup

```python
def on_train_epoch_end(self, *args) -> None:
    super().on_train_epoch_end(*args)
    # Force aggressive cleanup
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.synchronize()
    import gc
    gc.collect()
```

### Fix 5: Monitor Memory Usage

Add this to your training script to monitor memory:

```python
import torch
import psutil
import os

def log_memory_usage(batch_idx):
    if batch_idx % 10 == 0:
        # GPU memory
        if torch.cuda.is_available():
            allocated = torch.cuda.memory_allocated() / 1024**3
            reserved = torch.cuda.memory_reserved() / 1024**3
            print(f"Step {batch_idx} - GPU: {allocated:.2f}GB allocated, {reserved:.2f}GB reserved")
        
        # CPU memory
        process = psutil.Process(os.getpid())
        cpu_mem = process.memory_info().rss / 1024**3
        print(f"Step {batch_idx} - CPU: {cpu_mem:.2f}GB")
```

## Testing Strategy

1. **Isolate the issue:**
   - Test with `num_workers=0` to rule out worker-related issues
   - Test with `pin_memory=False` to rule out pinned memory issues
   - Disable validation during training to rule out StandardError accumulation

2. **Monitor memory:**
   - Add memory logging every 10 steps
   - Watch for linear growth in GPU/CPU memory
   - Check if memory growth continues or plateaus

3. **Profile with PyTorch Profiler:**
   ```python
   from torch.profiler import profile, ProfilerActivity
   
   with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
                profile_memory=True) as prof:
       # Run a few training steps
       pass
   
   print(prof.key_averages().table(sort_by="self_cuda_memory_usage"))
   ```

## Files to Modify

1. `src/gnn_tracking/utils/lightning.py` - Fix StandardError
2. `src/gnn_tracking/training/ml.py` - Add memory cleanup
3. `src/gnn_tracking/training/tc.py` - Add memory cleanup  
4. `src/gnn_tracking/training/ec.py` - Add memory cleanup
5. `src/gnn_tracking/utils/loading.py` - Adjust DataLoader settings

## Questions to Ask

1. **Which training module are you using?** (MLModule, TCModule, or ECModule?)
2. **Are you running validation during training?**
3. **How many DataLoader workers are you using?**
4. **Do you have `pin_memory=True`?**
5. **What's your batch size?**
6. **Are you using a point_cloud_builder?**


