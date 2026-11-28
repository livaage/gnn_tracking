# ACTION PLAN: Fix Training Slowdown

## What We Know

1. ✅ **NOT PyTorch Lightning logging** - Test showed no slowdown
2. ✅ **NOT CUDA fragmentation** - Test showed no slowdown  
3. ⚠️ **LIKELY: Data loading (point_cloud_builder)** - Fix documented but NOT implemented

## The Smoking Gun

Your `MEMORY_LEAK_FIX_SUMMARY.md` documents a known memory leak in `CMSPointCloudBuilder` that causes **exactly your symptoms**:
- Progressive slowdown over many steps
- Memory accumulation during processing
- Slowdown by factor of 10x

**BUT**: I checked your code and **the fix was never actually implemented!**

```bash
$ grep "def clear_memory_caches" src/gnn_tracking/preprocessing/point_cloud_builder.py
# NO MATCHES - Fix is NOT in the code!
```

## Step 1: Confirm the Problem (5 minutes)

### Test if you're using point_cloud_builder:

Run this to check your training setup:

```python
# In your training script or config
# Look for 'builder_params' in your data configuration

# Example check:
import yaml
config = yaml.safe_load(open('your_config.yml'))
if 'builder_params' in config.get('data', {}):
    print("YES - You're using point_cloud_builder")
else:
    print("NO - You're using pre-processed .pt files")
```

### Or test data loading speed directly:

```python
from test_data_loading_only import test_data_loading_speed

# Get your training dataloader
dataloader = ... # your train_dataloader

# Test it
is_data_loading_slow = test_data_loading_speed(dataloader, num_batches=100)

if is_data_loading_slow:
    print("CONFIRMED: Data loading is the problem!")
```

## Step 2: Apply the Fix (10 minutes)

If you're using `point_cloud_builder`, apply the fix from `MEMORY_LEAK_FIX_SUMMARY.md`:

### Option A: Use Pre-processed Data Instead

**Easiest solution**: Process your data once, save as `.pt` files, then load those:

```bash
# Pre-process all your data
python -m gnn_tracking.preprocessing.build_point_clouds --config your_config.yml

# Then in your training config, point to the .pt files instead of using builder_params
```

This avoids the memory leak entirely!

### Option B: Implement the Memory Leak Fix

Add these methods to `CMSPointCloudBuilder` in `src/gnn_tracking/preprocessing/point_cloud_builder.py`:

1. Find the `CMSPointCloudBuilder` class
2. Add the `clear_memory_caches()` method (from MEMORY_LEAK_FIX_SUMMARY.md lines 39-61)
3. Add the `aggressive_memory_cleanup()` method (lines 66-90)
4. Add cleanup calls in `read_event()` or `process()` method (lines 95-101)
5. Add `__del__()` destructor (lines 106-113)

### Option C: Quick Workaround

Add aggressive cleanup in your DataLoader:

```python
# In src/gnn_tracking/utils/loading.py, in TrackingDataset.get():

def get(self, idx: int) -> Data:
    # ... existing code ...
    
    # Add cleanup every N samples
    if idx % 50 == 0:
        import gc
        gc.collect()
        if hasattr(self, 'point_cloud_builder') and self.point_cloud_builder:
            # Force cleanup
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
    
    # ... rest of existing code ...
```

## Step 3: Verify the Fix (5 minutes)

After applying the fix, test again:

```python
from test_data_loading_only import test_data_loading_speed

dataloader = ...  # your dataloader with fix applied
test_data_loading_speed(dataloader, num_batches=100)

# Should now show:
# ✓ Data loading speed is stable
# Slowdown factor: ~1.0x
```

## Step 4: Full Training Test

Run your full training with the diagnostic:

```python
from diagnose_slowdown import DiagnosticCallback

trainer = Trainer(
    callbacks=[DiagnosticCallback(log_interval=10)]
)
trainer.fit(model, datamodule)
```

You should see:
- ✅ Step times remain constant
- ✅ Memory usage stays stable
- ✅ Slowdown factor ~1.0x

## If It's STILL Slow

If data loading is NOT the issue, profile the actual training components:

```python
from profile_real_training import profile_training_loop

profile_training_loop(trainer, train_dataloader, num_steps=50)
```

This will show you exactly which component is slowing down:
- Preprocessing
- Forward pass
- Loss calculation
- Backward pass
- Optimizer step

## Summary

Most Likely Issue: **`point_cloud_builder` memory leak**

Quick Fix: **Use pre-processed .pt files instead**

Proper Fix: **Implement the methods from MEMORY_LEAK_FIX_SUMMARY.md**

Test: **Run `test_data_loading_only.py` before and after**

---

## Files to Check

1. Your training config - Look for `builder_params`
2. `src/gnn_tracking/preprocessing/point_cloud_builder.py` - Apply memory leak fix
3. `src/gnn_tracking/utils/loading.py` - How data is loaded

## Need Help?

If you're stuck, share:
1. Do you use `point_cloud_builder`? (Check your config)
2. Output of `test_data_loading_only.py`
3. Output of `profile_real_training.py`


