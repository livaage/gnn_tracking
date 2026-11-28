#!/usr/bin/env python3
"""
Simulate multiple epochs to see if slowdown happens between epochs.
"""

import torch
from torch_cluster import radius_graph
import time
import gc


def simulate_training_epochs(num_epochs=5, steps_per_epoch=100):
    """
    Simulate training for multiple epochs to see if slowdown happens between epochs.
    """
    
    print("="*80)
    print(f"SIMULATING {num_epochs} EPOCHS × {steps_per_epoch} STEPS")
    print("="*80)
    
    device = torch.device('cuda')
    
    # Load data
    data = torch.load("/scratch/gpfs/IOJALVO/gnn-tracking/object_condensation/cms_mc/ptcut0p9_pc/part_0/data_0_s0.pt")
    x = data.x.to(device)
    
    if x.shape[1] != 24:
        projection = torch.randn(x.shape[1], 24, device=device)
        x = x @ projection
    
    x = torch.nn.functional.normalize(x, p=2, dim=1)
    batch = data.batch.to(device) if hasattr(data, 'batch') and data.batch is not None else torch.zeros(len(x), dtype=torch.long, device=device)
    
    r = 0.4
    max_neighbors = 64
    
    print(f"\nSetup: {len(x):,} nodes, r={r}, max_neighbors={max_neighbors}")
    
    epoch_times = []
    
    for epoch in range(num_epochs):
        print(f"\n" + "-"*80)
        print(f"EPOCH {epoch}")
        print("-"*80)
        
        epoch_start = time.perf_counter()
        step_times = []
        
        for step in range(steps_per_epoch):
            with torch.no_grad():
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                
                edges = radius_graph(x, r, batch, loop=False, max_num_neighbors=max_neighbors)
                
                torch.cuda.synchronize()
                t = (time.perf_counter() - t0) * 1000
                step_times.append(t)
        
        epoch_time = time.perf_counter() - epoch_start
        avg_step_time = sum(step_times) / len(step_times)
        per_node = (avg_step_time / len(x)) * 1000
        
        first10 = sum(step_times[:10]) / 10
        last10 = sum(step_times[-10:]) / 10
        
        epoch_times.append({
            'epoch': epoch,
            'total_time': epoch_time,
            'avg_step': avg_step_time,
            'per_node': per_node,
            'first10': first10,
            'last10': last10,
            'within_epoch_slowdown': last10 / first10
        })
        
        print(f"  Total time: {epoch_time:.1f}s")
        print(f"  Avg per step: {avg_step_time:.1f}ms ({per_node:.2f}µs/node)")
        print(f"  First 10 steps: {first10:.1f}ms")
        print(f"  Last 10 steps: {last10:.1f}ms")
        print(f"  Within-epoch slowdown: {last10/first10:.3f}x")
        
        # Simulate epoch end (like Lightning does)
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    
    # Analysis
    print(f"\n" + "="*80)
    print("CROSS-EPOCH ANALYSIS")
    print("="*80)
    
    print(f"\n{'Epoch':<8} {'Avg Time':<12} {'Per-Node':<15} {'Within-Epoch':<15} {'vs Epoch 0':<12}")
    print("-"*80)
    
    epoch0_avg = epoch_times[0]['avg_step']
    
    for et in epoch_times:
        slowdown_vs_e0 = et['avg_step'] / epoch0_avg
        print(f"{et['epoch']:<8} {et['avg_step']:8.1f}ms  {et['per_node']:>10.2f}µs/node  {et['within_epoch_slowdown']:>10.3f}x  {slowdown_vs_e0:>8.3f}x")
    
    print(f"\n" + "="*80)
    print("FINDINGS")
    print("="*80)
    
    # Check for cross-epoch slowdown
    final_epoch_avg = epoch_times[-1]['avg_step']
    cross_epoch_slowdown = final_epoch_avg / epoch0_avg
    
    print(f"\nCross-epoch slowdown:")
    print(f"  Epoch 0: {epoch0_avg:.1f}ms")
    print(f"  Epoch {num_epochs-1}: {final_epoch_avg:.1f}ms")
    print(f"  Slowdown: {cross_epoch_slowdown:.3f}x")
    
    if cross_epoch_slowdown > 1.2:
        print(f"\n❌ CROSS-EPOCH SLOWDOWN DETECTED!")
        print(f"   Even in isolation, radius_graph slows down across epochs")
        print(f"   This could be CUDA driver state, not Python/PyTorch")
    elif cross_epoch_slowdown < 1.1:
        print(f"\n✅ NO CROSS-EPOCH SLOWDOWN in isolation")
        print(f"   Your training slowdown must be from Lightning or model state")
    
    # Check within-epoch pattern
    avg_within_epoch = sum(et['within_epoch_slowdown'] for et in epoch_times) / len(epoch_times)
    
    print(f"\nWithin-epoch slowdown (average): {avg_within_epoch:.3f}x")
    
    if avg_within_epoch < 1.1:
        print(f"   ✅ Stable within each epoch")
    
    print(f"\n" + "="*80)
    print("COMPARISON TO YOUR ACTUAL TRAINING")
    print("="*80)
    
    print(f"\nYour training showed:")
    print(f"  Epoch 0: ~13 min for 100 batches")
    print(f"  Epoch 1: ~16 min for 100 batches (23% slower)")
    print(f"  Epoch 2: ~22 min for 100 batches (38% slower)")
    
    print(f"\nThis simulation (isolated radius_graph):")
    if len(epoch_times) >= 3:
        e0_time = epoch_times[0]['total_time']
        e1_time = epoch_times[1]['total_time']
        e2_time = epoch_times[2]['total_time']
        
        e1_slowdown = ((e1_time / e0_time) - 1) * 100
        e2_slowdown = ((e2_time / e0_time) - 1) * 100
        
        print(f"  Epoch 0: {e0_time:.1f}s")
        print(f"  Epoch 1: {e1_time:.1f}s ({e1_slowdown:+.0f}%)")
        print(f"  Epoch 2: {e2_time:.1f}s ({e2_slowdown:+.0f}%)")
        
        if abs(e1_slowdown) < 5 and abs(e2_slowdown) < 5:
            print(f"\n✅ NO significant cross-epoch slowdown in isolation!")
            print(f"   → The problem is in PyTorch Lightning, not radius_graph")


if __name__ == "__main__":
    simulate_training_epochs(num_epochs=5, steps_per_epoch=100)





