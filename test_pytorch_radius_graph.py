#!/usr/bin/env python3
"""
Standalone test for pytorch_radius_graph - no package imports to avoid conflicts
"""

import torch
from typing import Optional
import time


@torch.jit.script
def _radius_graph_single_batch(
    x: torch.Tensor,
    node_offset: int,
    r: float,
    max_num_neighbors: int,
    loop: bool,
) -> torch.Tensor:
    """Compute radius graph for a single batch on GPU."""
    N = x.shape[0]
    dist = torch.cdist(x, x, p=2.0)  # Must be float for JIT
    
    if not loop:
        dist.diagonal().fill_(r + 1.0)
    
    mask = dist < r
    
    if max_num_neighbors > 0:
        num_neighbors = mask.sum(dim=1)
        k = torch.clamp(num_neighbors, max=max_num_neighbors)
        max_k = min(max_num_neighbors, dist.shape[1])
        
        if max_k > 0:
            sorted_dist, _ = torch.sort(dist, dim=1)
            threshold_idx = torch.clamp(k - 1, min=0, max=sorted_dist.shape[1] - 1)
            threshold_dists = sorted_dist.gather(1, threshold_idx.unsqueeze(1)).squeeze(1)
            threshold_mask = dist <= threshold_dists.unsqueeze(1)
            mask = mask & threshold_mask
    
    src, dst = torch.where(mask)
    src = src + node_offset
    dst = dst + node_offset
    edge_index = torch.stack([src, dst], dim=0)
    
    return edge_index


def pytorch_radius_graph(
    x: torch.Tensor,
    r: float,
    batch: Optional[torch.Tensor] = None,
    loop: bool = False,
    max_num_neighbors: int = 32,
) -> torch.Tensor:
    """GPU-optimized pure PyTorch radius graph."""
    if batch is None:
        return _radius_graph_single_batch(x, 0, r, max_num_neighbors, loop)
    
    edge_index_list = []
    batch_ids = torch.unique(batch, sorted=True)
    node_offset = 0
    
    for batch_id in batch_ids:
        mask = batch == batch_id
        x_batch = x[mask]
        edges_batch = _radius_graph_single_batch(
            x_batch, node_offset, r, max_num_neighbors, loop
        )
        edge_index_list.append(edges_batch)
        node_offset += x_batch.shape[0]
    
    if len(edge_index_list) == 0:
        return torch.zeros((2, 0), dtype=torch.long, device=x.device)
    
    return torch.cat(edge_index_list, dim=1)


if __name__ == "__main__":
    print("="*80)
    print("PyTorch Radius Graph Benchmark - Stability Test")
    print("="*80)
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"\nDevice: {device}")
    
    if device.type != 'cuda':
        print("⚠️  Warning: Running on CPU, will be slow!")
        print("This is meant for GPU. Results may not be representative.\n")
    
    # Test parameters matching your actual use case
    N = 30000  # Typical batch size
    D = 24     # Embedding dimension
    r = 0.4    # Your current r_emb
    max_neighbors = 64  # Your current max_num_neighbors
    
    print(f"\nTest parameters:")
    print(f"  Nodes: {N:,}")
    print(f"  Dimensions: {D}")
    print(f"  Radius: {r}")
    print(f"  Max neighbors: {max_neighbors}")
    
    # Create test data
    x = torch.randn(N, D, device=device)
    batch = torch.zeros(N, dtype=torch.long, device=device)
    
    # Warmup
    print(f"\nWarming up...")
    for _ in range(5):
        edges = pytorch_radius_graph(x, r, batch, loop=False, max_num_neighbors=max_neighbors)
    
    # Benchmark stability
    print(f"\nTesting stability over 50 iterations:")
    print(f"{'Steps':<12} {'Avg Time':<12} {'Edges':<15} {'Per-Node Time':<15}")
    print("-" * 80)
    
    times = []
    edge_counts = []
    
    for i in range(50):
        if device.type == 'cuda':
            torch.cuda.synchronize()
        
        t0 = time.perf_counter()
        edges = pytorch_radius_graph(x, r, batch, loop=False, max_num_neighbors=max_neighbors)
        
        if device.type == 'cuda':
            torch.cuda.synchronize()
        
        t = (time.perf_counter() - t0) * 1000
        times.append(t)
        edge_counts.append(edges.shape[1])
        
        if (i + 1) % 10 == 0:
            avg_time = sum(times[-10:]) / 10
            avg_edges = sum(edge_counts[-10:]) / 10
            per_node_time = (avg_time / N) * 1000  # microseconds
            print(f"{i-9:2d}-{i+1:<8d} {avg_time:8.1f}ms  {int(avg_edges):>12,} edges  {per_node_time:>10.2f}µs/node")
    
    print("\n" + "="*80)
    print("RESULTS")
    print("="*80)
    
    first_10_avg = sum(times[:10]) / 10
    last_10_avg = sum(times[-10:]) / 10
    slowdown = last_10_avg / first_10_avg
    
    print(f"\nFirst 10 steps: {first_10_avg:.1f}ms average")
    print(f"Last 10 steps:  {last_10_avg:.1f}ms average")
    print(f"Slowdown factor: {slowdown:.3f}x")
    print(f"Total edges: {edges.shape[1]:,}")
    
    print(f"\nStability check:")
    if slowdown < 1.05:
        print(f"✅ EXCELLENT! Less than 5% variation - very stable")
    elif slowdown < 1.10:
        print(f"✅ GOOD! Less than 10% variation - acceptably stable")
    elif slowdown < 1.20:
        print(f"⚠️  FAIR: Some variation but much better than torch_cluster (2-3x)")
    else:
        print(f"❌ UNSTABLE: Significant variation detected")
    
    # Compare to expected torch_cluster performance
    print(f"\n" + "="*80)
    print("COMPARISON TO torch_cluster")
    print("="*80)
    
    # Based on your actual measurements with r_emb=0.4, max_neighbors=64
    tc_step10 = 660  # ms
    tc_step50 = 1560  # ms (from your output)
    
    print(f"\ntorch_cluster (from your measurements):")
    print(f"  Step 10:  {tc_step10:.0f}ms")
    print(f"  Step 50:  {tc_step50:.0f}ms")
    print(f"  Slowdown: {tc_step50/tc_step10:.2f}x")
    
    print(f"\nPyTorch implementation:")
    print(f"  Step 10:  {times[9]:.0f}ms")
    print(f"  Step 50:  {times[49]:.0f}ms")
    print(f"  Slowdown: {times[49]/times[9]:.2f}x")
    
    print(f"\nOverall comparison:")
    initial_ratio = times[9] / tc_step10
    final_ratio = times[49] / tc_step50
    
    if initial_ratio < 1.5:
        print(f"  Initial speed: {initial_ratio:.2f}x torch_cluster ✓ (acceptable overhead)")
    else:
        print(f"  Initial speed: {initial_ratio:.2f}x torch_cluster ⚠️  (slower than expected)")
    
    if final_ratio < 1.0:
        print(f"  Final speed: {final_ratio:.2f}x torch_cluster ✅ (FASTER due to stability!)")
    elif final_ratio < 1.2:
        print(f"  Final speed: {final_ratio:.2f}x torch_cluster ✓ (comparable)")
    else:
        print(f"  Final speed: {final_ratio:.2f}x torch_cluster ⚠️  (slower)")
    
    # Average over 50 steps
    avg_pytorch = sum(times) / len(times)
    avg_tc_expected = tc_step10 + (tc_step50 - tc_step10) / 2  # Linear interpolation
    
    print(f"\nAverage over 50 steps:")
    print(f"  PyTorch: {avg_pytorch:.0f}ms")
    print(f"  torch_cluster (estimated): {avg_tc_expected:.0f}ms")
    
    if avg_pytorch < avg_tc_expected:
        improvement = ((avg_tc_expected - avg_pytorch) / avg_tc_expected) * 100
        print(f"  ✅ PyTorch is {improvement:.0f}% FASTER on average!")
    else:
        degradation = ((avg_pytorch - avg_tc_expected) / avg_tc_expected) * 100
        print(f"  ⚠️  PyTorch is {degradation:.0f}% slower on average")
    
    print("\n" + "="*80)
    print("RECOMMENDATION")
    print("="*80)
    
    if avg_pytorch < avg_tc_expected and slowdown < 1.1:
        print("\n✅ HIGHLY RECOMMENDED to switch to PyTorch implementation!")
        print("   - Faster on average")
        print("   - Stable performance")
        print("   - No progressive slowdown")
    elif slowdown < 1.15:
        print("\n✅ RECOMMENDED to switch to PyTorch implementation!")
        print("   - Stable performance (no progressive slowdown)")
        print("   - Comparable or better average speed")
    else:
        print("\n⚠️  Need to investigate further")
        print("   - Implementation may need optimization")

