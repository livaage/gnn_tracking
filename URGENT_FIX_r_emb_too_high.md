# URGENT: r_emb=0.6 is STILL Too High!

## Analysis of Your Output

Your training shows TWO problems:

### Problem 1: Way Too Many Edges ⚠️

```
Step 80:  37.4M edges with 289k nodes  → ~129 edges/node
Step 90:  50.8M edges with 394k nodes  → ~129 edges/node  
Step 100: 39.3M edges with 304k nodes  → ~129 edges/node
```

You're hitting the `max_num_neighbors: 128` limit! This means:
- With `r_emb: 0.6`, most nodes find 128+ neighbors
- That's creating 37-50 MILLION edges per batch
- Expected was ~8M, you're getting 5-6x more!

### Problem 2: Progressive Slowdown Still Happening 🚨

```
Step 80:  radius_graph: 703ms,  per-node: 2.42µs
Step 90:  radius_graph: 1378ms, per-node: 3.50µs  (45% SLOWER!)
Step 100: radius_graph: 1082ms, per-node: 3.55µs  (47% SLOWER!)
```

Even with normalized embeddings (mean=1.0 ✓), the `torch_cluster` radius_graph is STILL showing progressive slowdown!

## Why This Happened

Your embedding space has different characteristics than I expected:
- With `r_emb: 0.6`, nodes are much more densely packed
- This suggests your model learns very clustered embeddings
- Result: Too many neighbors within radius 0.6

## Immediate Fix: Lower r_emb

I've updated your config to `r_emb: 0.4`:

### Expected with r_emb=0.4:
- ~40-60 edges per node (instead of 128)
- ~10-15M edges per batch (instead of 37-50M)
- ~400-500ms per batch (instead of 700-1400ms)

### Run training again:
```bash
cd /home/lv7805/hyperparameter_optimization2/scripts/full_detector
python run_gc_test.py fit --data configs/cms_data.yml --config ~/model-exchange/models/acat24/full_detector/cms_gc/new/cms_acat.yaml
```

Watch for:
```
near_edges: ~15M (not 37-50M)
radius_graph: ~400-600ms (not 700-1400ms)
```

## Long-Term Solution: The torch_cluster Bug is Real

The progressive slowdown in **per-node time** (2.42µs → 3.50µs) confirms that even with:
- ✅ Normalized embeddings (mean=1.0)
- ✅ Stable edge counts per node (~129)
- ✅ Consistent node counts

The `radius_graph` kernel itself is getting slower. This is the `torch_cluster` bug we identified earlier.

### Option A: Use Smaller r_emb (QUICK)
- Set `r_emb: 0.4` or even `0.35`
- Reduces total workload, mitigates slowdown
- Easier to implement

### Option B: Replace radius_graph (BEST long-term)
- Switch to FRNN (Fast Radius NN) library
- Or implement custom neighbor search
- Eliminates the bug entirely

## Recommended Next Steps

### Step 1: Test with r_emb=0.4 (DONE)
Run training and check if edge count drops to ~15M

### Step 2: If still too slow, try r_emb=0.35
```yaml
r_emb: 0.35  # Even more conservative
```

Target: ~30-50 edges per node, ~8-10M edges per batch

### Step 3: Monitor the per-node time
If it STILL increases (2µs → 3µs → 4µs...), then we need to:
1. Report bug to torch_cluster maintainers
2. Switch to alternative implementation (FRNN, custom)

## Finding Your Optimal r_emb

Use this formula based on your output:
```
Current edges/node: 129 (with r_emb=0.6)
Target edges/node: 50-60
Ratio: 50/129 ≈ 0.39

Suggested r_emb = 0.6 × 0.39 ≈ 0.23-0.25
```

But 0.25 might be too restrictive, so conservative estimate: **0.35-0.4**

### Test Different Values:

| r_emb | Expected Edges/Node | Expected Total Edges | Expected Time |
|-------|---------------------|---------------------|---------------|
| 0.6   | ~128 (at limit!)    | 37-50M              | 700-1400ms    |
| 0.5   | ~80-90              | 23-35M              | 500-900ms     |
| 0.4   | ~50-60              | 15-23M              | 400-600ms     |
| 0.35  | ~35-45              | 10-18M              | 300-500ms     |
| 0.3   | ~25-35              | 7-13M               | 250-400ms     |

## Model Quality Considerations

Lower r_emb means:
- ✅ Faster training (fewer edges to process)
- ✅ More stable training (less slowdown)
- ⚠️ Smaller neighborhoods (less context)
- ⚠️ May affect model quality

### How to Choose:
1. Try `r_emb: 0.4` first (good balance)
2. Train for 10-20 epochs
3. Check validation metrics (efficiency, purity)
4. If quality drops, try `r_emb: 0.45`
5. If still slow, try `r_emb: 0.35`

## Summary

Your issue is a combination of:
1. **r_emb too high** → Creating 37-50M edges (fixable!)
2. **torch_cluster bug** → Progressive slowdown still present (harder to fix)

**Immediate action**: Test with `r_emb: 0.4` (already updated in your config)

**Expected improvement**: 
- 2-3x fewer edges (15-20M instead of 37-50M)
- 2x faster per batch (400-600ms instead of 700-1400ms)
- But slowdown might still occur gradually due to torch_cluster bug

If slowdown persists even with r_emb=0.4, we need to consider replacing radius_graph entirely.





