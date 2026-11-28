#!/usr/bin/env python3
"""
Test radius_graph with DIFFERENT batches (like real training within an epoch).

Theory: Maybe calling radius_graph on DIFFERENT data each time causes slowdown,
but calling it on SAME data (like our previous tests) doesn't show the issue.
"""

import torch
from torch_cluster import radius_graph
import time
import random


def test_with_varying_data():
    """
    Load multiple different point clouds and call radius_graph on them in sequence.
    This mimics your actual training within an epoch (450 different graphs).
    """
    
    print("="*80)
    print("TEST: radius_graph with DIFFERENT data each step")
    print("(Simulating actual training within an epoch)")
    print("="*80)
    
    device = torch.device('cuda')
    
    # Load multiple real data files
    print(f"\nLoading multiple data files...")
    data_files = []
    for i in range(50):  # Load 50 different graphs
        try:
            path = f"/scratch/gpfs/IOJALVO/gnn-tracking/object_condensation/cms_mc/ptcut0p9_pc/part_0/data_{i}_s0.pt"
            data = torch.load(path)
            
            x = data.x.to(device)
            if x.shape[1] != 24:
                projection = torch.randn(x.shape[1], 24, device=device)
                x = x @ projection
            
            x = torch.nn.functional.normalize(x, p=2, dim=1)
            batch = data.batch.to(device) if hasattr(data, 'batch') and data.batch is not None else torch.zeros(len(x), dtype=torch.long, device=device)
            
            data_files.append((x, batch))
        except Exception as e:
            break
    
    print(f"  Loaded {len(data_files)} different point clouds")
    print(f"  Node counts: {min(len(x) for x, _ in data_files):,} to {max(len(x) for x, _ in data_files):,}")
    
    if len(data_files) < 10:
        print(f"\n⚠️  Only found {len(data_files)} files, need at least 10")
        print(f"   Try loading from different parts")
        return
    
    r = 0.4
    max_neighbors = 64
    
    # Warmup with first file
    print(f"\nWarming up...")
    x, batch = data_files[0]
    for _ in range(3):
        edges = radius_graph(x, r, batch, loop=False, max_num_neighbors=max_neighbors)
    
    # Test pattern 1: Cycle through DIFFERENT data (like training)
    print(f"\n" + "-"*80)
    print("PATTERN 1: Different data each step (simulates training)")
    print("-"*80)
    print(f"{'Steps':<12} {'Avg Nodes':<15} {'Avg Time':<12} {'Avg Per-Node':<15}")
    print("-"*80)
    
    times_different = []
    node_counts = []
    
    for i in range(len(data_files) * 3):  # Go through the files 3 times
        x, batch = data_files[i % len(data_files)]
        
        with torch.no_grad():
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            
            edges = radius_graph(x, r, batch, loop=False, max_num_neighbors=max_neighbors)
            
            torch.cuda.synchronize()
            t = (time.perf_counter() - t0) * 1000
        
        times_different.append(t)
        node_counts.append(len(x))
        
        if (i + 1) % 10 == 0:
            recent_times = times_different[-10:]
            recent_nodes = node_counts[-10:]
            avg_time = sum(recent_times) / 10
            avg_nodes = sum(recent_nodes) / 10
            # Normalize by nodes for fair comparison
            avg_per_node = sum(t/n for t, n in zip(recent_times, recent_nodes)) / 10 * 1000
            print(f"{i-9:2d}-{i+1:<8d} {int(avg_nodes):>12,}  {avg_time:8.1f}ms  {avg_per_node:>10.2f}µs/node")
    
    # Test pattern 2: Same data repeated (like our previous tests)
    print(f"\n" + "-"*80)
    print("PATTERN 2: SAME data repeated (for comparison)")
    print("-"*80)
    
    x_same, batch_same = data_files[0]
    times_same = []
    
    for i in range(len(times_different)):
        with torch.no_grad():
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            
            edges = radius_graph(x_same, r, batch_same, loop=False, max_num_neighbors=max_neighbors)
            
            torch.cuda.synchronize()
            t = (time.perf_counter() - t0) * 1000
        
        times_same.append(t)
        
        if (i + 1) % 10 == 0:
            avg = sum(times_same[-10:]) / 10
            per_node = (avg / len(x_same)) * 1000
            print(f"{i-9:2d}-{i+1:<8d} {len(x_same):>12,}  {avg:8.1f}ms  {per_node:>10.2f}µs/node")
    
    # Analysis
    print(f"\n" + "="*80)
    print("ANALYSIS")
    print("="*80)
    
    # Normalize by node count for fair comparison
    per_node_different = [(t / n) * 1000 for t, n in zip(times_different, node_counts)]
    per_node_same = [(t / len(x_same)) * 1000 for t in times_same]
    
    first10_diff = sum(per_node_different[:10]) / 10
    last10_diff = sum(per_node_different[-10:]) / 10
    
    first10_same = sum(per_node_same[:10]) / 10
    last10_same = sum(per_node_same[-10:]) / 10
    
    print(f"\nDIFFERENT data each step:")
    print(f"  First 10: {first10_diff:.2f}µs/node")
    print(f"  Last 10:  {last10_diff:.2f}µs/node")
    print(f"  Slowdown: {last10_diff/first10_diff:.3f}x")
    
    print(f"\nSAME data repeated:")
    print(f"  First 10: {first10_same:.2f}µs/node")
    print(f"  Last 10:  {last10_same:.2f}µs/node")
    print(f"  Slowdown: {last10_same/first10_same:.3f}x")
    
    print(f"\n" + "="*80)
    print("CONCLUSION")
    print("="*80)
    
    if last10_diff / first10_diff > 1.3 and last10_same / first10_same < 1.1:
        print(f"\n✅ FOUND IT! Using DIFFERENT data causes slowdown!")
        print(f"   Different data: {last10_diff/first10_diff:.2f}x slowdown")
        print(f"   Same data: {last10_same/first10_same:.2f}x slowdown")
        print(f"\n   Possible cause:")
        print(f"   - CUDA kernel cache gets polluted with different batch sizes")
        print(f"   - torch_cluster doesn't reuse compiled kernels efficiently")
        print(f"\n   Potential fix:")
        print(f"   - Use fixed batch size (pad/truncate to constant size)")
        print(f"   - Clear CUDA cache more aggressively")
    elif last10_diff / first10_diff < 1.1 and last10_same / first10_same < 1.1:
        print(f"\n✅ Both patterns are STABLE")
        print(f"   The training slowdown is NOT from radius_graph itself")
        print(f"   Must be from model forward/backward or Lightning internals")
    else:
        print(f"\n⚠️  Both show some slowdown:")
        print(f"   Different: {last10_diff/first10_diff:.2f}x")
        print(f"   Same: {last10_same/first10_same:.2f}x")
    
    print(f"\nYour training pattern:")
    print(f"  Within 450 batches: Significant slowdown (1.93µs → 4.90µs)")
    print(f"\nThis test:")
    print(f"  Within {len(times_different)} batches: {last10_diff/first10_diff:.2f}x slowdown")
    
    if last10_diff / first10_diff < 1.2:
        print(f"\n🎯 KEY FINDING:")
        print(f"   radius_graph is stable even with different data!")
        print(f"   Your training slowdown is from SOMETHING ELSE")
        print(f"   Likely: Model forward/backward pass or Lightning's state")


if __name__ == "__main__":
    test_with_varying_data()





