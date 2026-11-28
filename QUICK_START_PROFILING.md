# Quick Start: Profile Your Training

## Your Setup

You run training with:
```bash
python run_gc.py --config your_config.yaml
```

## Step 1: Test Data Loading FIRST (5 minutes)

This will tell you if the problem is in data loading or model training.

```bash
cd ~/gnn_tracking

# Test with your actual config
python test_my_data_loading.py --config ~/hyperparameter_optimization2/scripts/full_detector/configs/your_config.yaml --num-batches 100
```

### What to look for:

**If you see slowdown:**
```
🔴 DATA LOADING IS SLOWING DOWN SIGNIFICANTLY!
   Slowdown: 8.5x over 100 batches
```
→ **This is your problem!** See "Fix Data Loading" below

**If you see stable:**
```
✅ DATA LOADING IS STABLE!
   Slowdown factor: 1.02x
```
→ Problem is in model/training. See "Step 2" below

---

## Fix Data Loading (if Step 1 showed slowdown)

### Check what you're using:

The test script will show you:
```
⚠️  WARNING: You're using point_cloud_builder!
   This is known to have memory leaks
```

### Option A: Use Pre-processed Data (EASIEST)

Instead of loading data on-the-fly with `point_cloud_builder`, pre-process once:

1. **Process all your data once:**
   ```bash
   # In your gnn_tracking directory
   cd src/gnn_tracking/preprocessing
   python build_point_clouds.py --config <your_config>
   ```

2. **Modify your config** to use the `.pt` files:
   ```yaml
   data:
     train:
       dirs: ["/path/to/processed/train/"]  # Point to .pt files
       # Remove builder_params section entirely
     # ... rest of config
   ```

3. **Re-run the test:**
   ```bash
   python test_my_data_loading.py --config your_config.yaml
   # Should now show: ✅ DATA LOADING IS STABLE!
   ```

### Option B: Fix point_cloud_builder

If you must use on-the-fly processing, you need to apply the memory leak fix from `MEMORY_LEAK_FIX_SUMMARY.md` to your `src/gnn_tracking/preprocessing/point_cloud_builder.py`.

---

## Step 2: Profile Full Training (if data loading is OK)

If Step 1 showed data loading is stable, profile your actual training:

### Method 1: Use the profiling script

```bash
cd ~/hyperparameter_optimization2/scripts/full_detector

# Copy the profiling version
cp ~/gnn_tracking/run_gc_with_profiling.py ./

# Run with your config (will show diagnostics every 10 steps)
python run_gc_with_profiling.py --config configs/your_config.yaml
```

### Method 2: Just add one line to your existing run_gc.py

In your `run_gc.py`, add this import at the top:
```python
from diagnose_slowdown import DiagnosticCallback
```

Then add to your callbacks list:
```python
"callbacks": [
    RichProgressBar(leave=True),
    TriggerWandbSyncLightningCallback(),
    PrintValidationMetrics(),
    ExpandWandbConfig(),
    ModelCheckpoint(save_top_k=2, monitor="total", mode="min"),
    LearningRateMonitor(logging_interval="step", log_momentum=True),
    DiagnosticCallback(log_interval=10),  # <-- ADD THIS LINE
],
```

### What you'll see:

Every 10 steps, you'll get diagnostics like:
```
================================================================================
STEP 50 DIAGNOSTICS
================================================================================
  Current step time:    1.234s
  Average step time:    1.245s (last 10 steps)
  Current throughput:   0.80 samples/sec
  Slowdown factor:      1.02x
  GPU memory allocated: 4.23 GB
  CPU memory:           8.45 GB
================================================================================
```

If you see slowdown factor growing > 2.0x, it will alert you and suggest what to check.

---

## Common Results

### Result 1: Data loading slowdown (most likely for you)
```
🔴 DATA LOADING IS SLOWING DOWN SIGNIFICANTLY!
   Slowdown: 10.0x over 100 batches
   CAUSE: point_cloud_builder memory leak
```
**Fix:** Use pre-processed .pt files (Option A above)

### Result 2: Model forward/backward slowdown
```
✅ DATA LOADING IS STABLE!
(but training still slows down)

STEP 100 DIAGNOSTICS:
  Slowdown factor: 8.5x
  ⚠️  WARNING: Training has slowed down by 8.5x!
```
**Next:** Check model state/buffers accumulation

### Result 3: Everything is stable (not your case)
```
✅ DATA LOADING IS STABLE!

STEP 100 DIAGNOSTICS:
  Slowdown factor: 1.01x
```
**Result:** No slowdown issue (your issue is elsewhere)

---

## Emergency Commands

If your session died, here's a quick test from scratch:

```bash
# SSH to della
ssh lv7805@della.princeton.edu

# Source your environment
source .bashrc
micromamba activate gnn  # or conda activate gnn

# Go to gnn_tracking
cd ~/gnn_tracking

# Quick data loading test (replace with your actual config path)
python test_my_data_loading.py --config ~/hyperparameter_optimization2/scripts/full_detector/configs/YOUR_CONFIG.yaml
```

---

## Questions?

1. **Which config file should I use?**
   - Use the same config you pass to `run_gc.py`
   - Usually in `~/hyperparameter_optimization2/scripts/full_detector/configs/`

2. **Where is diagnose_slowdown.py?**
   - It's in `~/gnn_tracking/diagnose_slowdown.py`
   - Make sure `~/gnn_tracking` is in your PYTHONPATH or `sys.path`

3. **Test says I'm using point_cloud_builder - what do I do?**
   - Best: Pre-process your data once, use .pt files
   - Alternative: Apply the fix from MEMORY_LEAK_FIX_SUMMARY.md

4. **My job keeps getting killed - what now?**
   - Request an interactive session: `salloc -N 1 -n 4 -t 01:00:00 --gres=gpu:1`
   - Or submit as batch job with longer time limit

