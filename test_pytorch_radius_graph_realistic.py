#!/usr/bin/env python3
"""
Test pytorch_radius_graph with realistic data matching actual use case.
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


def create_realistic_data(num_graphs=20, nodes_per_graph=15000, D=24, device='cuda'):
    """
    Create clustered data that mimics particle tracks.
    
    This creates data with:
    - Multiple clusters per graph (like particles from same track)
    - Points close together within clusters
    - Realistic edge densities
    """
    all_x = []
    all_batch = []
    
    for graph_id in range(num_graphs):
        # Create 50-100 clusters (tracks) per graph
        num_clusters = torch.randint(50, 100, (1,)).item()
        points_per_cluster = nodes_per_graph // num_clusters
        
        # Generate cluster centers
        cluster_centers = torch.randn(num_clusters, D, device=device)
        
        # Generate points around each center
        graph_points = []
        for center in cluster_centers:
            # Points clustered around center with small variance
            # This mimics hits along a particle trajectory
            cluster_points = center + torch.randn(points_per_cluster, D, device=device) * 0.15
            graph_points.append(cluster_points)
        
        graph_x = torch.cat(graph_points, dim=0)
        graph_batch = torch.full((len(graph_x),), graph_id, dtype=torch.long, device=device)
        
        all_x.append(graph_x)
        all_batch.append(graph_batch)
    
    x = torch.cat(all_x, dim=0)
    batch = torch.cat(all_batch, dim=0)
    
    return x, batch


if __name__ == "__main__":
    print("="*80)
    print("PyTorch Radius Graph - REALISTIC DATA TEST")
    print("="*80)
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"\nDevice: {device}")
    
    if device.type != 'cuda':
        print("⚠️  Warning: This test requires GPU!")
        exit(1)
    
    # Realistic parameters matching your actual use case
    num_graphs = 20  # Typical batch size
    nodes_per_graph = 15000  # ~300k total nodes
    D = 24
    r = 0.4
    max_neighbors = 64
    
    print(f"\nGenerating realistic clustered data...")
    print(f"  Graphs: {num_graphs}")
    print(f"  Nodes per graph: {nodes_per_graph:,}")
    print(f"  Total nodes: {num_graphs * nodes_per_graph:,}")
    print(f"  Dimensions: {D}")
    print(f"  Radius: {r}")
    print(f"  Max neighbors: {max_neighbors}")
    
    x, batch = create_realistic_data(num_graphs, nodes_per_graph, D, device)
    
    print(f"\nData statistics:")
    print(f"  Total nodes: {len(x):,}")
    print(f"  Embedding shape: {x.shape}")
    print(f"  Batch shape: {batch.shape}")
    print(f"  Unique batches: {len(batch.unique())}")
    
    # Warmup
    print(f"\nWarming up...")
    for _ in range(3):
        edges = pytorch_radius_graph(x, r, batch, loop=False, max_num_neighbors=max_neighbors)
    
    print(f"  First warmup edges: {edges.shape[1]:,}")
    
    # Benchmark stability
    print(f"\nTesting stability over 60 iterations:")
    print(f"{'Steps':<12} {'Avg Time':<12} {'Edges':<18} {'Per-Node Time':<15} {'Edges/Node':<12}")
    print("-" * 90)
    
    times = []
    edge_counts = []
    
    for i in range(60):
        torch.cuda.synchronize()
        
        t0 = time.perf_counter()
        edges = pytorch_radius_graph(x, r, batch, loop=False, max_num_neighbors=max_neighbors)
        
        torch.cuda.synchronize()
        
        t = (time.perf_counter() - t0) * 1000
        times.append(t)
        edge_counts.append(edges.shape[1])
        
        if (i + 1) % 10 == 0:
            avg_time = sum(times[-10:]) / 10
            avg_edges = sum(edge_counts[-10:]) / 10
            per_node_time = (avg_time / len(x)) * 1000  # microseconds
            edges_per_node = avg_edges / len(x)
            print(f"{i-9:2d}-{i+1:<8d} {avg_time:8.1f}ms  {int(avg_edges):>15,} edges  {per_node_time:>10.2f}µs/node  {edges_per_node:>8.1f}")
    
    print("\n" + "="*80)
    print("RESULTS")
    print("="*80)
    
    first_10_avg = sum(times[:10]) / 10
    last_10_avg = sum(times[-10:]) / 10
    middle_10_avg = sum(times[25:35]) / 10
    slowdown = last_10_avg / first_10_avg
    
    print(f"\nTiming progression:")
    print(f"  Steps 1-10:   {first_10_avg:7.1f}ms average")
    print(f"  Steps 26-35:  {middle_10_avg:7.1f}ms average")
    print(f"  Steps 51-60:  {last_10_avg:7.1f}ms average")
    print(f"  Slowdown factor: {slowdown:.3f}x")
    
    print(f"\nEdge statistics:")
    print(f"  Average edges: {sum(edge_counts)/len(edge_counts):,.0f}")
    print(f"  Min edges: {min(edge_counts):,}")
    print(f"  Max edges: {max(edge_counts):,}")
    print(f"  Edges per node: {(sum(edge_counts)/len(edge_counts))/len(x):.1f}")
    
    print(f"\nStability check:")
    if slowdown < 1.05:
        print(f"  ✅ EXCELLENT! Less than 5% variation - very stable")
    elif slowdown < 1.10:
        print(f"  ✅ GOOD! Less than 10% variation - acceptably stable")
    elif slowdown < 1.20:
        print(f"  ⚠️  FAIR: {((slowdown-1)*100):.0f}% variation")
    else:
        print(f"  ❌ UNSTABLE: {((slowdown-1)*100):.0f}% variation")
    
    # Compare to torch_cluster
    print(f"\n" + "="*80)
    print("COMPARISON TO torch_cluster (from your actual measurements)")
    print("="*80)
    
    # Your actual measurements with r_emb=0.4, max_neighbors=64, ~300k nodes
    tc_step10_time = 660  # ms
    tc_step10_per_node = 1.93  # µs/node
    tc_step50_time = 1560  # ms  
    tc_step50_per_node = 4.90  # µs/node
    
    pytorch_step10_per_node = (times[9] / len(x)) * 1000
    pytorch_step50_per_node = (times[49] / len(x)) * 1000
    
    print(f"\ntorch_cluster (your measurements, ~300k nodes):")
    print(f"  Step 10:  {tc_step10_time:5.0f}ms ({tc_step10_per_node:.2f}µs/node)")
    print(f"  Step 50:  {tc_step50_time:5.0f}ms ({tc_step50_per_node:.2f}µs/node)")
    print(f"  Slowdown: {tc_step50_time/tc_step10_time:.2f}x per-step, {tc_step50_per_node/tc_step10_per_node:.2f}x per-node")
    
    print(f"\nPyTorch implementation (this test, {len(x):,} nodes):")
    print(f"  Step 10:  {times[9]:5.0f}ms ({pytorch_step10_per_node:.2f}µs/node)")
    print(f"  Step 50:  {times[49]:5.0f}ms ({pytorch_step50_per_node:.2f}µs/node)")
    print(f"  Slowdown: {times[49]/times[9]:.2f}x per-step, {pytorch_step50_per_node/pytorch_step10_per_node:.2f}x per-node")
    
    print(f"\nDirect comparison (per-node time):")
    if pytorch_step10_per_node < tc_step10_per_node * 1.5:
        print(f"  Initial: {pytorch_step10_per_node:.2f}µs vs {tc_step10_per_node:.2f}µs (torch_cluster)")
        print(f"           {pytorch_step10_per_node/tc_step10_per_node:.2f}x - ✅ Acceptable")
    else:
        print(f"  Initial: {pytorch_step10_per_node:.2f}µs vs {tc_step10_per_node:.2f}µs (torch_cluster)")
        print(f"           {pytorch_step10_per_node/tc_step10_per_node:.2f}x - ⚠️  Slower than expected")
    
    if pytorch_step50_per_node < tc_step50_per_node:
        improvement = ((tc_step50_per_node - pytorch_step50_per_node) / tc_step50_per_node) * 100
        print(f"  At step 50: {pytorch_step50_per_node:.2f}µs vs {tc_step50_per_node:.2f}µs (torch_cluster)")
        print(f"              ✅ {improvement:.0f}% FASTER due to stability!")
    else:
        print(f"  At step 50: {pytorch_step50_per_node:.2f}µs vs {tc_step50_per_node:.2f}µs (torch_cluster)")
        print(f"              {pytorch_step50_per_node/tc_step50_per_node:.2f}x")
    
    # Estimate total training time
    avg_pytorch = sum(times) / len(times)
    # Linear interpolation of torch_cluster slowdown over 60 steps
    tc_times_estimated = [tc_step10_time + (tc_step50_time - tc_step10_time) * (i / 49) for i in range(60)]
    avg_tc = sum(tc_times_estimated) / len(tc_times_estimated)
    
    print(f"\n" + "="*80)
    print("OVERALL PERFORMANCE")
    print("="*80)
    
    print(f"\nAverage time per batch over 60 steps:")
    print(f"  PyTorch: {avg_pytorch:.0f}ms")
    print(f"  torch_cluster (estimated): {avg_tc:.0f}ms")
    
    if avg_pytorch < avg_tc:
        improvement = ((avg_tc - avg_pytorch) / avg_tc) * 100
        print(f"  ✅ PyTorch is {improvement:.0f}% FASTER on average!")
    else:
        degradation = ((avg_pytorch - avg_tc) / avg_tc) * 100
        print(f"  ⚠️  PyTorch is {degradation:.0f}% slower on average")
    
    print(f"\nFor 100 epochs × 450 batches = 45,000 batches:")
    total_pytorch_hours = (avg_pytorch * 45000) / (1000 * 3600)
    total_tc_hours = (avg_tc * 45000) / (1000 * 3600)
    saved_hours = total_tc_hours - total_pytorch_hours
    
    print(f"  PyTorch: {total_pytorch_hours:.1f} hours")
    print(f"  torch_cluster: {total_tc_hours:.1f} hours")
    if saved_hours > 0:
        print(f"  ✅ Saves {saved_hours:.1f} hours of training time!")
    
    print(f"\n" + "="*80)
    print("RECOMMENDATION")
    print("="*80)
    
    if avg_pytorch < avg_tc and slowdown < 1.1:
        print("\n✅ HIGHLY RECOMMENDED to switch to PyTorch implementation!")
        print("   - Faster on average")
        print("   - Stable performance (no slowdown)")
        print("   - Will save significant training time")
    elif slowdown < 1.15:
        print("\n✅ RECOMMENDED to switch to PyTorch implementation!")
        print("   - Stable performance (no slowdown)")
        print("   - Comparable or better overall speed")
    else:
        print("\n⚠️  Results inconclusive - may need optimization")





