#!/usr/bin/env python3
"""
Test if VARYING BATCH SIZES cause the slowdown.

In your training:
- Step 10: 342k nodes
- Step 20: 313k nodes  
- Step 30: 318k nodes
- Step 40: 425k nodes (much larger!)
- Step 50: 318k nodes

Maybe radius_graph slows down when batch sizes vary?
"""

import torch
from torch_cluster import radius_graph
import time


def test_varying_sizes():
    """Test if varying input sizes cause slowdown."""
    
    print("="*80)
    print("TEST: Does varying batch size cause radius_graph slowdown?")
    print("="*80)
    
    device = torch.device('cuda')
    
    # Load base data
    data = torch.load("/scratch/gpfs/IOJALVO/gnn-tracking/object_condensation/cms_mc/ptcut0p9_pc/part_0/data_0_s0.pt")
    x_base = data.x.to(device)
    
    if x_base.shape[1] != 24:
        projection = torch.randn(x_base.shape[1], 24, device=device)
        x_base = x_base @ projection
    
    x_base = torch.nn.functional.normalize(x_base, p=2, dim=1)
    
    r = 0.4
    max_neighbors = 64
    
    # Create datasets of varying sizes (like your actual training)
    sizes = [300000, 320000, 350000, 400000, 320000, 310000]  # Varying sizes
    datasets = []
    
    print(f"\nCreating datasets with varying sizes:")
    for size in sizes:
        if size <= len(x_base):
            x = x_base[:size]
        else:
            # Replicate to get larger size
            repeats = (size // len(x_base)) + 1
            x = x_base.repeat(repeats, 1)[:size]
            x = torch.nn.functional.normalize(x, p=2, dim=1)
        
        batch = torch.zeros(len(x), dtype=torch.long, device=device)
        datasets.append((x, batch))
        print(f"  Dataset {len(datasets)}: {len(x):,} nodes")
    
    # Test pattern: cycle through varying sizes
    print(f"\n" + "-"*80)
    print("TEST: Cycling through VARYING batch sizes")
    print("-"*80)
    print(f"{'Iteration':<12} {'Nodes':<12} {'Time':<12} {'Per-Node':<15}")
    print("-"*80)
    
    times_varying = []
    
    for i in range(60):
        # Cycle through different sizes
        x, batch = datasets[i % len(datasets)]
        
        with torch.no_grad():
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            
            edges = radius_graph(x, r, batch, loop=False, max_num_neighbors=max_neighbors)
            
            torch.cuda.synchronize()
            t = (time.perf_counter() - t0) * 1000
        
        per_node = (t / len(x)) * 1000
        times_varying.append((t, len(x), per_node))
        
        if (i + 1) % 10 == 0:
            # Show last 10
            recent = times_varying[-10:]
            avg_time = sum(r[0] for r in recent) / 10
            avg_nodes = sum(r[1] for r in recent) / 10
            avg_per_node = sum(r[2] for r in recent) / 10
            print(f"{i-9:2d}-{i+1:<8d} {int(avg_nodes):>9,}  {avg_time:8.1f}ms  {avg_per_node:>10.2f}µs/node")
    
    # Now test CONSTANT size
    print(f"\n" + "-"*80)
    print("TEST: CONSTANT batch size (for comparison)")
    print("-"*80)
    
    x_const, batch_const = datasets[0]  # Use first dataset
    times_constant = []
    
    for i in range(60):
        with torch.no_grad():
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            
            edges = radius_graph(x_const, r, batch_const, loop=False, max_num_neighbors=max_neighbors)
            
            torch.cuda.synchronize()
            t = (time.perf_counter() - t0) * 1000
        
        times_constant.append(t)
        
        if (i + 1) % 10 == 0:
            avg = sum(times_constant[-10:]) / 10
            per_node = (avg / len(x_const)) * 1000
            print(f"{i-9:2d}-{i+1:<8d} {len(x_const):>9,}  {avg:8.1f}ms  {per_node:>10.2f}µs/node")
    
    # Analysis
    print(f"\n" + "="*80)
    print("ANALYSIS")
    print("="*80)
    
    # For varying sizes, look at per-node times
    per_node_times = [r[2] for r in times_varying]
    first10_per_node = sum(per_node_times[:10]) / 10
    last10_per_node = sum(per_node_times[-10:]) / 10
    
    # For constant size
    const_first10 = sum(times_constant[:10]) / 10
    const_last10 = sum(times_constant[-10:]) / 10
    const_first10_per_node = (const_first10 / len(x_const)) * 1000
    const_last10_per_node = (const_last10 / len(x_const)) * 1000
    
    print(f"\nVARYING batch sizes:")
    print(f"  First 10 iterations: {first10_per_node:.2f}µs/node")
    print(f"  Last 10 iterations:  {last10_per_node:.2f}µs/node")
    print(f"  Slowdown: {last10_per_node/first10_per_node:.3f}x")
    
    print(f"\nCONSTANT batch size:")
    print(f"  First 10 iterations: {const_first10_per_node:.2f}µs/node")
    print(f"  Last 10 iterations:  {const_last10_per_node:.2f}µs/node")
    print(f"  Slowdown: {const_last10_per_node/const_first10_per_node:.3f}x")
    
    print(f"\n" + "="*80)
    print("CONCLUSION")
    print("="*80)
    
    if last10_per_node / first10_per_node > 1.3 and const_last10_per_node / const_first10_per_node < 1.1:
        print(f"\n✅ FOUND IT! Varying batch sizes cause the slowdown!")
        print(f"   Varying: {last10_per_node/first10_per_node:.2f}x slowdown")
        print(f"   Constant: {const_last10_per_node/const_first10_per_node:.2f}x slowdown")
        print(f"\n   Likely cause: CUDA kernel recompilation for different sizes")
        print(f"   Fix: Use fixed batch size OR accept the variance")
    elif last10_per_node / first10_per_node < 1.1 and const_last10_per_node / const_first10_per_node < 1.1:
        print(f"\n✅ Both are stable - varying size is NOT the issue")
        print(f"   The training slowdown must be from something else")
    else:
        print(f"\n⚠️  Both show some variation:")
        print(f"   Varying: {last10_per_node/first10_per_node:.2f}x")
        print(f"   Constant: {const_last10_per_node/const_first10_per_node:.2f}x")
        print(f"   Varying sizes might contribute but aren't the main cause")


if __name__ == "__main__":
    test_varying_sizes()





