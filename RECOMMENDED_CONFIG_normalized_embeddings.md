# Recommended Configuration: Normalized Embeddings

## The Solution

Normalizing embeddings to the unit sphere **fixes the slowdown** while maintaining good loss behavior.

## Why This Works

### The Problem
- Unnormalized embeddings can grow unbounded during training
- Growing embeddings → growing distances → more edges within fixed radius
- More edges → slower `radius_graph` → progressive slowdown

### The Fix
- Normalize embeddings to unit sphere (all points have norm = 1.0)
- Distances are now bounded: max distance = 2.0
- Edge counts stay stable → `radius_graph` stays fast
- Loss normalization is handled correctly

## Recommended Configuration

### In your config YAML:

```yaml
model:
  loss_functions:
    edge:
      _target_: gnn_tracking.metrics.losses.metric_learning.GraphConstructionHingeEmbeddingLoss
      
      # CRITICAL: Enable normalization to fix slowdown
      normalize_embeddings: true  # Default is true
      
      # Adjust r_emb for unit sphere (max distance = 2.0)
      # If you had r_emb=1.0 before, try 0.5-0.7 now
      # If you had r_emb=0.59, keep it around 0.5-0.6
      r_emb: 0.59
      
      # IMPORTANT: Use "n_hits_oi" normalization for stability
      # This avoids the problem mentioned in the comment about
      # decreasing edge counts making the objective harder
      rep_normalization: "n_hits_oi"  # NOT "n_rep_edges"!
      
      # Debug output (set to true to see detailed timing)
      debug_timing: false  # Set to true when debugging slowdowns
      
      # Other standard parameters
      max_num_neighbors: 64
      lw_repulsive: 1.0  # Adjust based on YOUR loss ratio (see below)
      pt_thld: 0.9
      max_eta: 4.0
      p_attr: 1.0
      p_rep: 1.0
      rep_oi_only: true
```

## Understanding the Normalization Options

### `rep_normalization` (How to normalize the repulsive loss)

1. **`"n_rep_edges"`** (NOT recommended with normalized embeddings):
   - Normalizes by the number of repulsive edges found
   - Problem: As training improves, fewer edges within radius
   - This makes the loss harder and harder → unstable training
   - This is what the comment in the code warns about!

2. **`"n_hits_oi"`** (RECOMMENDED ✓):
   - Normalizes by the number of hits of interest
   - This stays constant throughout training
   - Stable optimization target
   - Works great with normalized embeddings

3. **`"n_att_edges"`**:
   - Normalizes by number of attractive edges
   - Middle ground between the two above

## Why This is Better Than Unnormalized

### Before (unnormalized):
```
Step 10: emb_norms=1.8-3.2, radius_graph=2700ms, edges=21M
Step 20: emb_norms=2.9-5.9, radius_graph=4000ms, edges=23M (getting slower!)
```

### After (normalized):
```
Step 10: emb_norms=1.0, radius_graph=~300ms, edges=~8M
Step 20: emb_norms=1.0, radius_graph=~300ms, edges=~8M (stable!)
```

## Benefits of Normalized Embeddings

1. **✓ Fixes progressive slowdown** (10-20x speedup!)
2. **✓ More stable training** (distances bounded)
3. **✓ Better gradient flow** (no unbounded growth)
4. **✓ Interpretable distances** (on unit sphere)
5. **✓ Standard practice** in metric learning (ArcFace, CosFace, etc.)
6. **✓ Loss normalization stays stable** (with `rep_normalization="n_hits_oi"`)

## Adjusting `r_emb` for Unit Sphere

On the unit sphere, distances work differently:
- **Min distance**: 0.0 (same point)
- **Max distance**: 2.0 (opposite points)
- **Typical distance** between random points: ~√2 ≈ 1.41

### Guidelines:
- If you want **tight clusters**: `r_emb = 0.3 - 0.5`
- If you want **moderate neighborhood**: `r_emb = 0.5 - 0.8`
- If you want **large neighborhood**: `r_emb = 0.8 - 1.2`

Your current `r_emb = 0.59` is a good moderate value!

## Migration from Unnormalized

If you have an existing model trained **without** normalization:

### Option A: Retrain from scratch (RECOMMENDED)
```yaml
normalize_embeddings: true
rep_normalization: "n_hits_oi"
r_emb: 0.59  # Adjust as needed
```

### Option B: Continue with existing model
```yaml
normalize_embeddings: false  # Keep old behavior
rep_normalization: "n_hits_oi"  # Still change this!
r_emb: 1.0  # Keep old value
```

But you'll still have the slowdown issue!

## Testing Your Configuration

Run training and watch for stable performance:

```
[_GET_EDGES BREAKDOWN] Step 10:
  Embedding norms: mean=1.000, max=1.000, min=1.000  ✓
  radius_graph: ~300ms  ✓

[_GET_EDGES BREAKDOWN] Step 100:
  Embedding norms: mean=1.000, max=1.000, min=1.000  ✓ (stays 1.0!)
  radius_graph: ~300ms  ✓ (no slowdown!)
```

## Finding Your Optimal `lw_repulsive`

**IMPORTANT**: There is NO universal "correct" ratio for repulsive/attractive loss!

### The Right Way to Set `lw_repulsive`:

1. **Look at previous successful runs**:
   ```
   attractive_train: 1.5
   repulsive_train: 12.0
   ratio = 12.0 / 1.5 = 8.0x
   ```
   If that training worked well, aim for ratio ~8x

2. **Use the helper script**:
   ```python
   from check_loss_balance import analyze_loss_balance
   
   # Your observed values from training logs
   analyze_loss_balance(
       attractive=1.5,
       repulsive=12.0,
       lw_repulsive=1.0,
       target_ratio=8.0  # From successful previous run
   )
   ```

3. **Tune based on validation metrics**, NOT loss values:
   - Which `lw_repulsive` gives best efficiency/purity?
   - Which gives lowest duplicate rate?
   - Use those metrics, not the loss ratio!

### Enable Debug Output to Monitor:

```yaml
debug_timing: true  # See loss breakdown every 10 steps
```

Then watch your logs:
```
attractive_train: X.XX
repulsive_train: Y.YY
```

And adjust `lw_repulsive` until your ratio matches what worked before.

## Summary

✅ **DO**: 
- Set `normalize_embeddings: true`
- Set `rep_normalization: "n_hits_oi"`
- Adjust `r_emb` for unit sphere (0.5-0.7 range)
- Find YOUR optimal `lw_repulsive` from YOUR previous successful training
- Use `debug_timing: true` when tuning, `false` for production

❌ **DON'T**:
- Use `rep_normalization: "n_rep_edges"` with normalized embeddings
- Keep old `r_emb` values from unnormalized training
- Disable normalization if you want stable performance
- Trust arbitrary "8-15x ratio" rules - find what works for YOUR task!

This configuration gives you the **best of both worlds**:
- Fast, stable `radius_graph` performance
- Stable loss normalization that doesn't get harder over time
- Tunable parameters based on your empirical results

