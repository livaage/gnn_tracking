#!/usr/bin/env python3
"""
Minimal test: Call torch_cluster.radius_graph in a loop WITHOUT any training framework.
This will tell us if the slowdown is in radius_graph itself or in PyTorch Lightning.
"""

import torch
from torch_cluster import radius_graph
import time


def test_raw_radius_graph_stability():
    """
    Call radius_graph 100 times with NO training loop, NO Lightning, NO autograd.
    If THIS shows slowdown, it's radius_graph. If not, it's something else.
    """
    print("="*80)
    print("MINIMAL TEST: radius_graph in isolation (NO training framework)")
    print("="*80)
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    if device.type != 'cuda':
        print("\n❌ Requires GPU!")
        exit(1)
    
    print(f"\n✓ Running on: {torch.cuda.get_device_name()}")
    
    # Load real data
    print(f"\nLoading real data...")
    data = torch.load("/scratch/gpfs/IOJALVO/gnn-tracking/object_condensation/cms_mc/ptcut0p9_pc/part_0/data_0_s0.pt")
    
    x = data.x.to(device)
    # Project to 24D if needed
    if x.shape[1] != 24:
        projection = torch.randn(x.shape[1], 24, device=device)
        x = x @ projection
    
    # Normalize
    x = torch.nn.functional.normalize(x, p=2, dim=1)
    
    # Get batch
    if hasattr(data, 'batch') and data.batch is not None:
        batch = data.batch.to(device)
    else:
        batch = torch.zeros(len(x), dtype=torch.long, device=device)
    
    print(f"  Nodes: {len(x):,}")
    print(f"  Embedding dim: {x.shape[1]}")
    
    r = 0.4
    max_neighbors = 64
    
    print(f"\nParameters:")
    print(f"  r_emb: {r}")
    print(f"  max_num_neighbors: {max_neighbors}")
    
    # Warmup
    print(f"\nWarming up...")
    for _ in range(5):
        with torch.no_grad():
            edges = radius_graph(x, r, batch, loop=False, max_num_neighbors=max_neighbors)
    
    print(f"  Edges found: {edges.shape[1]:,}")
    
    # Test in pure loop - NO TRAINING, NO LIGHTNING, NO AUTOGRAD
    print(f"\nTesting stability over 100 iterations (NO training framework):")
    print(f"{'Iteration':<12} {'Time':<12} {'Edges':<15} {'Per-Node Time':<15}")
    print("-" * 80)
    
    times = []
    
    for i in range(100):
        # Completely isolated call - no autograd, no training context
        with torch.no_grad():
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            
            edges = radius_graph(x, r, batch, loop=False, max_num_neighbors=max_neighbors)
            
            torch.cuda.synchronize()
            t = (time.perf_counter() - t0) * 1000
            times.append(t)
        
        if (i + 1) % 10 == 0:
            avg = sum(times[-10:]) / 10
            per_node = (avg / len(x)) * 1000
            print(f"{i-9:2d}-{i+1:<8d} {avg:8.1f}ms  {edges.shape[1]:>12,} edges  {per_node:>10.2f}µs/node")
    
    print("\n" + "="*80)
    print("RESULTS")
    print("="*80)
    
    first10 = sum(times[:10]) / 10
    last10 = sum(times[-10:]) / 10
    middle10 = sum(times[45:55]) / 10
    
    print(f"\nTiming progression:")
    print(f"  Steps 1-10:   {first10:.1f}ms")
    print(f"  Steps 46-55:  {middle10:.1f}ms")
    print(f"  Steps 91-100: {last10:.1f}ms")
    print(f"  Slowdown: {last10/first10:.3f}x")
    
    if last10/first10 < 1.10:
        print(f"\n✅ STABLE! radius_graph itself is fine!")
        print(f"   The slowdown must be in the TRAINING FRAMEWORK (Lightning, autograd, logging)")
    elif last10/first10 < 1.50:
        print(f"\n⚠️  Some slowdown ({((last10/first10-1)*100):.0f}%), but less than in training")
        print(f"   Could be radius_graph OR made worse by training framework")
    else:
        print(f"\n❌ UNSTABLE! radius_graph itself has the bug")
        print(f"   Slowdown factor: {last10/first10:.2f}x")
    
    # Compare to your training measurements
    print(f"\n" + "="*80)
    print("COMPARISON TO YOUR TRAINING")
    print("="*80)
    
    print(f"\nThis isolated test:")
    print(f"  Per-node time: {(first10/len(x))*1000:.2f}µs → {(last10/len(x))*1000:.2f}µs")
    
    print(f"\nYour actual training (with framework):")
    print(f"  Per-node time: 1.93µs → 3.98µs (2.06x slowdown)")
    
    if last10/first10 < 1.20:
        print(f"\n🎯 CONCLUSION:")
        print(f"   radius_graph itself is relatively stable ({last10/first10:.2f}x)")
        print(f"   But training shows 2.06x slowdown")
        print(f"   → The problem is in PyTorch Lightning or training loop!")
        print(f"\n   Likely culprits:")
        print(f"   1. PyTorch Lightning's metric logging (on_step=True)")
        print(f"   2. Gradient accumulation (accumulate_grad_batches=5)")
        print(f"   3. Something in the model forward/backward pass")
    else:
        print(f"\n🎯 CONCLUSION:")
        print(f"   radius_graph itself shows {last10/first10:.2f}x slowdown")
        print(f"   This confirms it's a torch_cluster bug")


if __name__ == "__main__":
    test_raw_radius_graph_stability()





