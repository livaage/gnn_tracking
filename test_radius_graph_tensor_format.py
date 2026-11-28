#!/usr/bin/env python3
"""
Test if tensor format affects radius_graph performance.
Maybe the slowdown is due to non-contiguous tensors or autograd context.
"""

import torch
from torch_cluster import radius_graph
import time


def test_tensor_format_impact():
    """Test how tensor properties affect radius_graph speed."""
    
    print("="*80)
    print("TEST: Does tensor format/context affect radius_graph speed?")
    print("="*80)
    
    device = torch.device('cuda')
    
    # Load real data
    data = torch.load("/scratch/gpfs/IOJALVO/gnn-tracking/object_condensation/cms_mc/ptcut0p9_pc/part_0/data_0_s0.pt")
    x_orig = data.x.to(device)
    
    if x_orig.shape[1] != 24:
        projection = torch.randn(x_orig.shape[1], 24, device=device)
        x_orig = x_orig @ projection
    
    x_orig = torch.nn.functional.normalize(x_orig, p=2, dim=1)
    
    if hasattr(data, 'batch') and data.batch is not None:
        batch_orig = data.batch.to(device)
    else:
        batch_orig = torch.zeros(len(x_orig), dtype=torch.long, device=device)
    
    print(f"\nOriginal data:")
    print(f"  Nodes: {len(x_orig):,}")
    print(f"  x.is_contiguous(): {x_orig.is_contiguous()}")
    print(f"  x.requires_grad: {x_orig.requires_grad}")
    print(f"  batch.is_contiguous(): {batch_orig.is_contiguous()}")
    
    r = 0.4
    max_neighbors = 64
    
    # Test 1: Original tensors
    print(f"\n" + "-"*80)
    print("Test 1: Original tensors (as-is)")
    print("-"*80)
    times_orig = benchmark_radius_graph(x_orig, batch_orig, r, max_neighbors, n_iter=20)
    
    # Test 2: Detached tensors
    print(f"\n" + "-"*80)
    print("Test 2: Detached tensors (no autograd)")
    print("-"*80)
    x_detached = x_orig.detach()
    batch_detached = batch_orig.detach()
    times_detached = benchmark_radius_graph(x_detached, batch_detached, r, max_neighbors, n_iter=20)
    
    # Test 3: Cloned and contiguous
    print(f"\n" + "-"*80)
    print("Test 3: Cloned contiguous tensors")
    print("-"*80)
    x_cloned = x_orig.detach().clone().contiguous()
    batch_cloned = batch_orig.detach().clone().contiguous()
    print(f"  x.is_contiguous(): {x_cloned.is_contiguous()}")
    times_cloned = benchmark_radius_graph(x_cloned, batch_cloned, r, max_neighbors, n_iter=20)
    
    # Test 4: With torch.no_grad()
    print(f"\n" + "-"*80)
    print("Test 4: Inside torch.no_grad() context")
    print("-"*80)
    times_no_grad = benchmark_radius_graph_no_grad(x_orig, batch_orig, r, max_neighbors, n_iter=20)
    
    # Test 5: Requires grad (like in training)
    print(f"\n" + "-"*80)
    print("Test 5: With requires_grad=True (simulating training)")
    print("-"*80)
    x_grad = x_orig.detach().clone().requires_grad_(True)
    times_with_grad = benchmark_radius_graph(x_grad, batch_orig, r, max_neighbors, n_iter=20)
    
    # Summary
    print(f"\n" + "="*80)
    print("SUMMARY")
    print("="*80)
    
    def print_stats(name, times):
        avg = sum(times) / len(times)
        first5 = sum(times[:5]) / 5
        last5 = sum(times[-5:]) / 5
        slowdown = last5 / first5
        per_node = (avg / len(x_orig)) * 1000
        print(f"  {name:<35} {avg:6.1f}ms  ({per_node:.2f}µs/node)  slowdown: {slowdown:.3f}x")
    
    print()
    print_stats("1. Original tensors", times_orig)
    print_stats("2. Detached", times_detached)
    print_stats("3. Cloned + contiguous", times_cloned)
    print_stats("4. With torch.no_grad()", times_no_grad)
    print_stats("5. With requires_grad=True", times_with_grad)
    
    print(f"\n" + "="*80)
    print("FINDINGS")
    print("="*80)
    
    # Find the fastest and check if any show slowdown
    all_times = {
        "Original": times_orig,
        "Detached": times_detached,
        "Cloned": times_cloned,
        "No_grad": times_no_grad,
        "With_grad": times_with_grad,
    }
    
    for name, times in all_times.items():
        slowdown = (sum(times[-5:])/5) / (sum(times[:5])/5)
        if slowdown > 1.2:
            print(f"\n⚠️  {name} shows {slowdown:.2f}x slowdown - this format causes issues!")
    
    # Check if detaching/cloning helps
    avg_orig = sum(times_orig) / len(times_orig)
    avg_detached = sum(times_detached) / len(times_detached)
    avg_cloned = sum(times_cloned) / len(times_cloned)
    
    if avg_cloned < avg_orig * 0.9:
        print(f"\n✅ Cloning tensors makes radius_graph {((1-avg_cloned/avg_orig)*100):.0f}% faster!")
        print(f"   → FIX: Clone and make contiguous before calling radius_graph")
    
    if avg_detached < avg_orig * 0.9:
        print(f"\n✅ Detaching tensors makes radius_graph {((1-avg_detached/avg_orig)*100):.0f}% faster!")
        print(f"   → FIX: Detach tensors before calling radius_graph")
    
    # Check why training is so much slower
    min_avg = min(sum(t)/len(t) for t in all_times.values())
    print(f"\nBest case here: {min_avg:.1f}ms ({(min_avg/len(x_orig))*1000:.2f}µs/node)")
    print(f"Your training: ~660-2000ms (1.93-6.35µs/node)")
    print(f"\nIf training is still slower than best case here:")
    print(f"  → Problem is in model forward/backward, not radius_graph or tensor format")


def benchmark_radius_graph(x, batch, r, max_neighbors, n_iter=20):
    """Benchmark with given tensor format."""
    times = []
    
    # Warmup
    for _ in range(3):
        edges = radius_graph(x, r, batch, loop=False, max_num_neighbors=max_neighbors)
    
    for i in range(n_iter):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        
        edges = radius_graph(x, r, batch, loop=False, max_num_neighbors=max_neighbors)
        
        torch.cuda.synchronize()
        t = (time.perf_counter() - t0) * 1000
        times.append(t)
    
    avg = sum(times) / len(times)
    first5 = sum(times[:5]) / 5
    last5 = sum(times[-5:]) / 5
    print(f"  Average: {avg:.1f}ms, First 5: {first5:.1f}ms, Last 5: {last5:.1f}ms, Slowdown: {last5/first5:.3f}x")
    
    return times


def benchmark_radius_graph_no_grad(x, batch, r, max_neighbors, n_iter=20):
    """Benchmark inside torch.no_grad()."""
    times = []
    
    with torch.no_grad():
        # Warmup
        for _ in range(3):
            edges = radius_graph(x, r, batch, loop=False, max_num_neighbors=max_neighbors)
        
        for i in range(n_iter):
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            
            edges = radius_graph(x, r, batch, loop=False, max_num_neighbors=max_neighbors)
            
            torch.cuda.synchronize()
            t = (time.perf_counter() - t0) * 1000
            times.append(t)
    
    avg = sum(times) / len(times)
    first5 = sum(times[:5]) / 5
    last5 = sum(times[-5:]) / 5
    print(f"  Average: {avg:.1f}ms, First 5: {first5:.1f}ms, Last 5: {last5:.1f}ms, Slowdown: {last5/first5:.3f}x")
    
    return times


if __name__ == "__main__":
    test_tensor_format_impact()





