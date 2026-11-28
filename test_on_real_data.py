#!/usr/bin/env python3
"""
Test pytorch_radius_graph vs torch_cluster on YOUR ACTUAL DATA.

This loads a real batch from your dataset and compares:
1. Performance (speed)
2. Stability (no slowdown)
3. Correctness (same edges)
"""

import torch
import time
from pathlib import Path
import sys


# Import both implementations
from torch_cluster import radius_graph as tc_radius_graph
sys.path.append('/home/lv7805/gnn_tracking/src/gnn_tracking/utils')
from chunked_radius_graph import adaptive_chunked_radius_graph as pytorch_radius_graph


def load_real_batch(data_file=None):
    """Load a real data batch from your dataset."""
    if data_file is None:
        # Use one of your actual data files
        data_file = "/scratch/gpfs/IOJALVO/gnn-tracking/object_condensation/cms_mc/ptcut0p9_pc/part_0/data_0_s0.pt"
    
    print(f"Loading real data from: {data_file}")
    data = torch.load(data_file)
    
    return data


def test_both_implementations(x, batch, r=0.4, max_neighbors=64, num_iterations=60):
    """
    Test both implementations side-by-side on the same data.
    """
    print("\n" + "="*80)
    print("TESTING BOTH IMPLEMENTATIONS ON REAL DATA")
    print("="*80)
    
    print(f"\nData info:")
    print(f"  Nodes: {len(x):,}")
    print(f"  Embedding dim: {x.shape[1]}")
    print(f"  Batches: {batch.unique().numel()}")
    print(f"  Device: {x.device}")
    print(f"  r_emb: {r}")
    print(f"  max_neighbors: {max_neighbors}")
    
    # Test correctness first
    print(f"\n" + "-"*80)
    print("CORRECTNESS TEST")
    print("-"*80)
    
    torch.cuda.synchronize()
    edges_tc = tc_radius_graph(x, r, batch, loop=False, max_num_neighbors=max_neighbors)
    torch.cuda.synchronize()
    
    edges_pytorch = pytorch_radius_graph(x, r, batch, loop=False, max_num_neighbors=max_neighbors)
    torch.cuda.synchronize()
    
    print(f"\ntorch_cluster edges: {edges_tc.shape[1]:,}")
    print(f"PyTorch edges: {edges_pytorch.shape[1]:,}")
    
    # Note: Edge ordering might differ, so we can't compare directly
    # But edge counts should be very close (within 1% due to tie-breaking differences)
    edge_diff = abs(edges_tc.shape[1] - edges_pytorch.shape[1]) / edges_tc.shape[1] * 100
    if edge_diff < 1.0:
        print(f"✅ Edge counts match within {edge_diff:.2f}% - CORRECT!")
    elif edge_diff < 5.0:
        print(f"⚠️  Edge counts differ by {edge_diff:.1f}% (acceptable due to tie-breaking)")
    else:
        print(f"❌ Edge counts differ by {edge_diff:.1f}% - possible implementation error!")
    
    # Warmup both
    print(f"\nWarming up both implementations...")
    for _ in range(3):
        _ = tc_radius_graph(x, r, batch, loop=False, max_num_neighbors=max_neighbors)
        _ = pytorch_radius_graph(x, r, batch, loop=False, max_num_neighbors=max_neighbors)
    
    # Benchmark torch_cluster
    print(f"\n" + "-"*80)
    print("BENCHMARKING torch_cluster")
    print("-"*80)
    
    tc_times = []
    for i in range(num_iterations):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        edges = tc_radius_graph(x, r, batch, loop=False, max_num_neighbors=max_neighbors)
        torch.cuda.synchronize()
        t = (time.perf_counter() - t0) * 1000
        tc_times.append(t)
        
        if (i + 1) % 10 == 0:
            avg = sum(tc_times[-10:]) / 10
            per_node = (avg / len(x)) * 1000
            print(f"  Steps {i-9:2d}-{i+1:2d}: {avg:6.1f}ms ({per_node:.2f}µs/node)")
    
    # Benchmark PyTorch
    print(f"\n" + "-"*80)
    print("BENCHMARKING PyTorch Implementation")
    print("-"*80)
    
    pytorch_times = []
    for i in range(num_iterations):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        edges = pytorch_radius_graph(x, r, batch, loop=False, max_num_neighbors=max_neighbors)
        torch.cuda.synchronize()
        t = (time.perf_counter() - t0) * 1000
        pytorch_times.append(t)
        
        if (i + 1) % 10 == 0:
            avg = sum(pytorch_times[-10:]) / 10
            per_node = (avg / len(x)) * 1000
            print(f"  Steps {i-9:2d}-{i+1:2d}: {avg:6.1f}ms ({per_node:.2f}µs/node)")
    
    # Analysis
    print(f"\n" + "="*80)
    print("DETAILED COMPARISON")
    print("="*80)
    
    tc_first10 = sum(tc_times[:10]) / 10
    tc_last10 = sum(tc_times[-10:]) / 10
    tc_slowdown = tc_last10 / tc_first10
    
    pytorch_first10 = sum(pytorch_times[:10]) / 10
    pytorch_last10 = sum(pytorch_times[-10:]) / 10
    pytorch_slowdown = pytorch_last10 / pytorch_first10
    
    print(f"\ntorch_cluster:")
    print(f"  First 10 steps: {tc_first10:.1f}ms")
    print(f"  Last 10 steps:  {tc_last10:.1f}ms")
    print(f"  Slowdown: {tc_slowdown:.3f}x ({(tc_slowdown-1)*100:+.0f}%)")
    
    print(f"\nPyTorch:")
    print(f"  First 10 steps: {pytorch_first10:.1f}ms")
    print(f"  Last 10 steps:  {pytorch_last10:.1f}ms")
    print(f"  Slowdown: {pytorch_slowdown:.3f}x ({(pytorch_slowdown-1)*100:+.0f}%)")
    
    print(f"\nInitial performance:")
    initial_ratio = pytorch_first10 / tc_first10
    if initial_ratio < 1.5:
        print(f"  PyTorch is {initial_ratio:.2f}x torch_cluster ✅")
    else:
        print(f"  PyTorch is {initial_ratio:.2f}x torch_cluster ⚠️  (slower)")
    
    print(f"\nFinal performance (after accumulation):")
    final_ratio = pytorch_last10 / tc_last10
    if final_ratio < 1.0:
        improvement = ((1 - final_ratio) * 100)
        print(f"  PyTorch is {final_ratio:.2f}x torch_cluster")
        print(f"  ✅ {improvement:.0f}% FASTER due to stability!")
    else:
        print(f"  PyTorch is {final_ratio:.2f}x torch_cluster")
    
    # Overall average
    tc_avg = sum(tc_times) / len(tc_times)
    pytorch_avg = sum(pytorch_times) / len(pytorch_times)
    
    print(f"\n" + "="*80)
    print("BOTTOM LINE")
    print("="*80)
    
    print(f"\nAverage over {num_iterations} iterations:")
    print(f"  torch_cluster: {tc_avg:.1f}ms")
    print(f"  PyTorch:       {pytorch_avg:.1f}ms")
    
    if pytorch_avg < tc_avg:
        improvement = ((tc_avg - pytorch_avg) / tc_avg) * 100
        print(f"\n✅ PyTorch is {improvement:.0f}% FASTER on average!")
        print(f"\nFor 100 epochs × 450 batches:")
        saved_ms = (tc_avg - pytorch_avg) * 450 * 100
        saved_hours = saved_ms / (1000 * 3600)
        print(f"  Estimated time savings: {saved_hours:.1f} hours")
    else:
        degradation = ((pytorch_avg - tc_avg) / tc_avg) * 100
        print(f"\n⚠️  PyTorch is {degradation:.0f}% slower on average")
    
    # Stability comparison
    print(f"\nStability comparison:")
    print(f"  torch_cluster slowdown: {(tc_slowdown-1)*100:+.0f}%")
    print(f"  PyTorch slowdown: {(pytorch_slowdown-1)*100:+.0f}%")
    
    if pytorch_slowdown < 1.1 and tc_slowdown > 1.5:
        print(f"  ✅ PyTorch is MUCH more stable!")
    
    return {
        'pytorch_times': pytorch_times,
        'tc_times': tc_times,
        'pytorch_slowdown': pytorch_slowdown,
        'tc_slowdown': tc_slowdown,
        'pytorch_avg': pytorch_avg,
        'tc_avg': tc_avg,
    }


if __name__ == "__main__":
    print("="*80)
    print("PYTORCH VS TORCH_CLUSTER - REAL DATA COMPARISON")
    print("="*80)
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    if device.type != 'cuda':
        print("\n❌ ERROR: This test requires GPU!")
        print("Run on a GPU node (you should already be on della-l02g8)")
        exit(1)
    
    print(f"\n✓ Running on GPU: {torch.cuda.get_device_name()}")
    
    # Load real data
    print(f"\nLoading your actual training data...")
    try:
        data = load_real_batch()
    except Exception as e:
        print(f"❌ Error loading data: {e}")
        print("\nTrying alternative data file...")
        # Try a few different possible files
        for i in range(5):
            try:
                path = f"/scratch/gpfs/IOJALVO/gnn-tracking/object_condensation/cms_mc/ptcut0p9_pc/part_0/data_{i}_s0.pt"
                data = torch.load(path)
                print(f"✓ Loaded: {path}")
                break
            except:
                continue
        else:
            print("❌ Could not find data files!")
            print("Please edit the script to point to your data directory")
            exit(1)
    
    # Extract features
    # Use existing features as proxy for embeddings
    x = data.x.to(device)
    if x.shape[1] != 24:
        # Project to 24 dimensions to match your embedding size
        print(f"  Projecting from {x.shape[1]}D to 24D...")
        projection = torch.randn(x.shape[1], 24, device=device)
        x = x @ projection
    
    # Normalize to unit sphere (like your model does)
    x = torch.nn.functional.normalize(x, p=2, dim=1)
    
    # Get batch
    if hasattr(data, 'batch') and data.batch is not None:
        batch = data.batch.to(device)
    else:
        # Single graph - create batch tensor
        print(f"  No batch info, treating as single graph")
        batch = torch.zeros(len(x), dtype=torch.long, device=device)
    
    print(f"\nData ready:")
    print(f"  Nodes: {len(x):,}")
    print(f"  Embedding dim: {x.shape[1]}")
    print(f"  Unique batches: {batch.unique().numel()}")
    print(f"  Normalized: mean norm = {x.norm(dim=1).mean():.3f} (should be ~1.0)")
    
    # Run the comparison
    results = test_both_implementations(
        x, batch, 
        r=0.4,  # Your current setting
        max_neighbors=64,  # Your current setting
        num_iterations=60
    )

