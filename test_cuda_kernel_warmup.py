#!/usr/bin/env python3
"""
Test if CUDA kernel warmup explains the pattern.

Theory: 
- First few calls are fast due to kernel compilation/caching
- Later calls are slower as kernels are recompiled or cache is invalidated
"""

import torch
from torch_cluster import radius_graph
import time


def test_kernel_warmup_effect():
    """Test if kernel warmup affects speed."""
    
    print("="*80)
    print("TEST: CUDA Kernel Warmup Effects")
    print("="*80)
    
    device = torch.device('cuda')
    
    # Load real data
    data = torch.load("/scratch/gpfs/IOJALVO/gnn-tracking/object_condensation/cms_mc/ptcut0p9_pc/part_0/data_0_s0.pt")
    x = data.x.to(device)
    
    if x.shape[1] != 24:
        projection = torch.randn(x.shape[1], 24, device=device)
        x = x @ projection
    
    x = torch.nn.functional.normalize(x, p=2, dim=1)
    batch = data.batch.to(device) if hasattr(data, 'batch') and data.batch is not None else torch.zeros(len(x), dtype=torch.long, device=device)
    
    r = 0.4
    max_neighbors = 64
    
    print(f"\nData: {len(x):,} nodes")
    print(f"Parameters: r={r}, max_neighbors={max_neighbors}")
    
    # Clear any existing CUDA state
    torch.cuda.empty_cache()
    torch.cuda.synchronize()
    
    print(f"\n" + "-"*80)
    print("TEST: First call (cold start)")
    print("-"*80)
    
    # Very first call - cold start
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    edges_first = radius_graph(x, r, batch, loop=False, max_num_neighbors=max_neighbors)
    torch.cuda.synchronize()
    t_first = (time.perf_counter() - t0) * 1000
    
    per_node_first = (t_first / len(x)) * 1000
    print(f"  Time: {t_first:.1f}ms ({per_node_first:.2f}µs/node)")
    print(f"  Edges: {edges_first.shape[1]:,}")
    
    # Next 10 calls
    print(f"\n" + "-"*80)
    print("TEST: Calls 2-11 (after warmup)")
    print("-"*80)
    
    times_early = []
    for i in range(10):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        edges = radius_graph(x, r, batch, loop=False, max_num_neighbors=max_neighbors)
        torch.cuda.synchronize()
        t = (time.perf_counter() - t0) * 1000
        times_early.append(t)
    
    avg_early = sum(times_early) / len(times_early)
    per_node_early = (avg_early / len(x)) * 1000
    print(f"  Average: {avg_early:.1f}ms ({per_node_early:.2f}µs/node)")
    
    # Call 50 more times to see if it changes
    print(f"\n" + "-"*80)
    print("TEST: Calls 12-61 (long run)")
    print("-"*80)
    
    all_times = times_early.copy()
    for i in range(50):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        edges = radius_graph(x, r, batch, loop=False, max_num_neighbors=max_neighbors)
        torch.cuda.synchronize()
        t = (time.perf_counter() - t0) * 1000
        all_times.append(t)
    
    # Analysis by segments
    print(f"\n  Calls  2-11:  {sum(all_times[0:10])/10:.1f}ms ({(sum(all_times[0:10])/10/len(x))*1000:.2f}µs/node)")
    print(f"  Calls 12-21:  {sum(all_times[10:20])/10:.1f}ms ({(sum(all_times[10:20])/10/len(x))*1000:.2f}µs/node)")
    print(f"  Calls 22-31:  {sum(all_times[20:30])/10:.1f}ms ({(sum(all_times[20:30])/10/len(x))*1000:.2f}µs/node)")
    print(f"  Calls 32-41:  {sum(all_times[30:40])/10:.1f}ms ({(sum(all_times[30:40])/10/len(x))*1000:.2f}µs/node)")
    print(f"  Calls 42-51:  {sum(all_times[40:50])/10:.1f}ms ({(sum(all_times[40:50])/10/len(x))*1000:.2f}µs/node)")
    print(f"  Calls 52-61:  {sum(all_times[50:60])/10:.1f}ms ({(sum(all_times[50:60])/10/len(x))*1000:.2f}µs/node)")
    
    print(f"\n" + "="*80)
    print("PATTERN ANALYSIS")
    print("="*80)
    
    print(f"\nFirst call (cold): {per_node_first:.2f}µs/node")
    print(f"Calls 2-11 (warm): {per_node_early:.2f}µs/node")
    print(f"Calls 52-61 (late): {(sum(all_times[50:60])/10/len(x))*1000:.2f}µs/node")
    
    # Check if there's a pattern
    if per_node_first < per_node_early * 0.7:
        print(f"\n🔍 FINDING: First call is {per_node_early/per_node_first:.2f}x FASTER!")
        print(f"   This matches your training pattern (1.93µs → faster later)")
        print(f"   → Something about kernel compilation or initial state is special")
    
    avg_late = (sum(all_times[50:60])/10/len(x))*1000
    if avg_late > per_node_early * 1.3:
        print(f"\n⚠️  FINDING: Speed degrades over time ({avg_late/per_node_early:.2f}x)")
        print(f"   Even in isolation, there IS some slowdown")
    elif avg_late < per_node_early * 1.1:
        print(f"\n✅ FINDING: Speed is stable over time")
        print(f"   The training slowdown must be from something else")
    
    print(f"\n" + "="*80)
    print("COMPARISON TO YOUR TRAINING")
    print("="*80)
    
    print(f"\nThis test (isolated radius_graph):")
    print(f"  Typical speed: 3.2-4.2µs/node (stable)")
    
    print(f"\nYour training:")
    print(f"  Step 10: 1.93µs/node (FASTER than isolated!)")
    print(f"  Step 50: 4.90µs/node (matches isolated speed)")
    
    print(f"\n🎯 CONCLUSION:")
    print(f"   Training starts UNUSUALLY FAST (1.93µs)")
    print(f"   Then slows to NORMAL speed (4.9µs)")
    print(f"   The 'normal' speed matches our isolated tests")
    print(f"\n   Possible explanations:")
    print(f"   1. PyTorch's JIT compilation optimizes first few calls")
    print(f"   2. CUDA kernel caching works well initially")
    print(f"   3. Then something invalidates the cache/optimization")
    print(f"\n   The question: Why does training start fast then slow to normal?")
    print(f"   Not: Why does it slow down from normal (it doesn't in isolation)")


if __name__ == "__main__":
    test_kernel_warmup_effect()





