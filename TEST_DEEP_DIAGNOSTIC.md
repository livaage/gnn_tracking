# Deep Diagnostic Test Plan

## Goal
Find EXACTLY what's accumulating between steps 10-50 causing the slowdown.

## The Mystery

**Same inputs, different speeds:**
- Step 30: 318k nodes → 926ms (2.91µs/node)  
- Step 50: 318k nodes → 1561ms (4.90µs/node) - **68% SLOWER!**

Something is accumulating that's NOT:
- ❌ Node count (it's the same)
- ❌ Edge count (varies but not correlated with slowdown)
- ❌ Embedding growth (normalized to 1.0)

So what IS it? Let's find out.

## How to Run

### 1. Add the diagnostic callback

Edit your `run_gc_test.py`:

```python
from gnn_tracking.training.callbacks import PrintValidationMetrics
from pytorch_lightning.callbacks import RichProgressBar
import sys
sys.path.append('/home/lv7805/gnn_tracking')
from deep_diagnostic_profiler import DeepDiagnosticCallback

# In your trainer setup:
trainer = Trainer(
    callbacks=[
        RichProgressBar(leave=True),
        PrintValidationMetrics(),
        DeepDiagnosticCallback(log_every_n_steps=10),  # ← ADD THIS
    ],
    # ... rest of config
)
```

### 2. Run training for just 100 steps

```bash
cd /home/lv7805/hyperparameter_optimization2/scripts/full_detector
python run_gc_test.py fit --data configs/cms_data.yml --config ~/model-exchange/models/acat24/full_detector/cms_gc/new/cms_acat.yaml --trainer.max_steps=100
```

### 3. Watch the output

Every 10 steps you'll see comprehensive diagnostics showing:

#### CUDA Memory
```
💾 CUDA MEMORY:
  Allocated: 5.23 GB
  Reserved:  8.45 GB
  Growth since start:
    Allocated: +0.15 GB  ← Is this growing?
    Reserved:  +1.23 GB  ← Is THIS growing?
  Fragmentation: 38.1%   ← Is this increasing?
```

#### Python Objects
```
🐍 PYTHON OBJECTS:
  Total objects: 1,234,567
  Growth since start: +45,234 objects  ← Is this growing linearly?
  
  Top 10 object types:
    1. dict: 234,567
    2. list: 123,456
    3. tuple: 98,765
    ...
```

#### PyTorch State
```
⚡ PYTORCH STATE:
  Live tensors: 12,345  ← Is this growing?
  Tensors tracking gradients: 234  ← Is this growing?
  AccumulateGrad nodes: 156  ← Is this growing?
```

#### Autograd State
```
🔄 AUTOGRAD STATE:
  Parameters with gradients: 45  ← Should be 0 after optimizer.step()!
  ⚠️  WARNING: Gradients not cleared!  ← THIS WOULD BE A SMOKING GUN!
```

## What We're Looking For

The diagnostic will show which of these is growing:

### Hypothesis 1: CUDA Memory Fragmentation
If `Fragmentation %` increases → GPU allocator is fragmenting
**Fix**: Restart Python periodically or use memory pool

### Hypothesis 2: Python Object Accumulation  
If `Total objects` grows linearly → Memory leak in Python
**Fix**: Find and fix the leak

### Hypothesis 3: PyTorch Tensor Accumulation
If `Live tensors` grows → Tensors not being freed
**Fix**: Find what's holding references

### Hypothesis 4: Gradient Accumulation
If `Parameters with gradients` > 0 → Gradients not cleared properly
**Fix**: Ensure `optimizer.zero_grad()` is called

### Hypothesis 5: Autograd Graph Accumulation
If `AccumulateGrad nodes` grows → Computation graph not released
**Fix**: Add `.detach()` or `with torch.no_grad()`

### Hypothesis 6: CUDA Kernel Cache
If none of the above grow → It's internal to CUDA/torch_cluster
**Fix**: Report bug or switch libraries

## Expected Output Pattern

For each hypothesis, you'll see:

**If it's the culprit:**
```
Step 10: Metric = 100
Step 20: Metric = 200  (growing!)
Step 30: Metric = 300  (growing!)
Step 40: Metric = 400  (growing!)
```

**If it's innocent:**
```
Step 10: Metric = 100
Step 20: Metric = 102  (stable)
Step 30: Metric = 98   (stable)
Step 40: Metric = 101  (stable)
```

## After the Test

Send me:
1. Which metric(s) grew linearly with the slowdown
2. The full output from steps 10, 30, and 50

Then we'll know EXACTLY what's accumulating and can fix it properly!

## Quick Test (30 seconds)

If you want to test even faster:

```bash
# Just run for 50 steps
python run_gc_test.py fit --data configs/cms_data.yml --config ~/model-exchange/models/acat24/full_detector/cms_gc/new/cms_acat.yaml --trainer.max_steps=50

# Look for the growth pattern in the output
# Whatever metric correlates with slowdown is the culprit!
```

This will definitively tell us what's causing the issue.





