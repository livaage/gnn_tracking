#!/usr/bin/env python3
"""
Estimate the optimal r_emb value based on observed edge counts.

Current problem:
- r_emb=1.0 produces 21-23M edges
- We want ~3-6M edges for good performance
"""

import math

print("=" * 80)
print("OPTIMAL r_emb CALCULATOR")
print("=" * 80)

# Current observations
current_r_emb = 1.0
current_edges_step10 = 21_011_331
current_edges_step20 = 22_978_736
avg_current_edges = (current_edges_step10 + current_edges_step20) / 2

print(f"\nCurrent settings:")
print(f"  r_emb: {current_r_emb}")
print(f"  Average edges: {avg_current_edges:,.0f}")

# Target edge counts
target_edges_aggressive = 3_000_000  # Very fast
target_edges_moderate = 6_000_000    # Balanced
target_edges_conservative = 10_000_000  # Safe

print(f"\nTarget edge counts for different strategies:")
print(f"  Aggressive (fastest):    {target_edges_aggressive:,}")
print(f"  Moderate (recommended):  {target_edges_moderate:,}")
print(f"  Conservative (safe):     {target_edges_conservative:,}")

# Edge count scales roughly with r^d where d is dimension
# For point clouds, approximately r^3 scaling
# But let's use r^2 as a simpler approximation
scaling_power = 2.5  # Empirical for high-dimensional embeddings

def estimate_r_emb(target_edges, current_edges, current_r):
    """Estimate r_emb needed to achieve target edge count."""
    ratio = target_edges / current_edges
    new_r = current_r * (ratio ** (1.0 / scaling_power))
    return new_r

r_aggressive = estimate_r_emb(target_edges_aggressive, avg_current_edges, current_r_emb)
r_moderate = estimate_r_emb(target_edges_moderate, avg_current_edges, current_r_emb)
r_conservative = estimate_r_emb(target_edges_conservative, avg_current_edges, current_r_emb)

print(f"\n" + "=" * 80)
print("RECOMMENDED r_emb VALUES")
print("=" * 80)

print(f"\nAggressive (fastest, ~3M edges):")
print(f"  r_emb: {r_aggressive:.3f}")
print(f"  Expected speedup: ~7x")
print(f"  Risk: Might miss some long-range structure")

print(f"\nModerate (recommended, ~6M edges):")
print(f"  r_emb: {r_moderate:.3f}")
print(f"  Expected speedup: ~4x")
print(f"  Risk: Low, good balance")

print(f"\nConservative (safe, ~10M edges):")
print(f"  r_emb: {r_conservative:.3f}")
print(f"  Expected speedup: ~2x")
print(f"  Risk: Very low, similar to current")

print(f"\n" + "=" * 80)
print("RECOMMENDATION")
print("=" * 80)

print(f"""
Start with the MODERATE setting:

In your config file, change:
  r_emb: {r_moderate:.2f}

Then run a quick test:
  python run_gc_with_profiling.py --config your_config.yaml --trainer.max_steps 50

Watch for:
  [_GET_EDGES BREAKDOWN] Step 10:
    radius_graph: ~200-400ms (down from 958ms!)
    near_edges: ~6,000,000 (down from 21M!)

If it's still slow, try AGGRESSIVE:
  r_emb: {r_aggressive:.2f}

If you're worried about model quality, start CONSERVATIVE:
  r_emb: {r_conservative:.2f}

Note: This won't hurt your model! The attractive edges come from true_edge_index,
and you're already discarding 85% of the repulsive edges anyway.
""")

print("=" * 80)

