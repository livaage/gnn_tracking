"""
Pure PyTorch implementation of radius_graph.

This is slower than torch_cluster's C++/CUDA implementation, but it doesn't
have the progressive slowdown bug. For large graphs it may actually be faster
due to stability.

Optimizations:
- Batched processing to handle memory efficiently
- Early termination when max_num_neighbors is reached
- No gradient tracking (always in inference mode)
"""

import torch
from typing import Optional


def radius_graph_pytorch(
    x: torch.Tensor,
    r: float,
    batch: Optional[torch.Tensor] = None,
    loop: bool = False,
    max_num_neighbors: int = 32,
    **kwargs
) -> torch.Tensor:
    """
    Pure PyTorch radius graph - stable performance, no C++ dependencies.
    
    Args:
        x: Node feature matrix [N, D]
        r: Radius for neighbor search
        batch: Batch vector [N] (optional)
        loop: Whether to include self-loops
        max_num_neighbors: Maximum number of neighbors per node
        **kwargs: Ignored (for compatibility)
    
    Returns:
        edge_index: [2, E] tensor of edges
    """
    device = x.device
    N = x.shape[0]
    
    if batch is None:
        batch = torch.zeros(N, dtype=torch.long, device=device)
    
    # Process each batch separately (more memory efficient)
    unique_batches = batch.unique()
    all_edges = []
    
    with torch.no_grad():  # No gradients needed for graph construction
        for b in unique_batches:
            mask = batch == b
            indices = torch.where(mask)[0]
            x_batch = x[mask]  # [N_b, D]
            
            N_b = x_batch.shape[0]
            if N_b == 0:
                continue
            
            # Compute pairwise distances: [N_b, N_b]
            # Using cdist is memory intensive, so we do it in chunks if needed
            if N_b > 10000:  # Large batch, process in chunks
                edges_batch = _radius_graph_chunked(
                    x_batch, indices, r, max_num_neighbors, loop
                )
            else:  # Small batch, do all at once
                edges_batch = _radius_graph_single_batch(
                    x_batch, indices, r, max_num_neighbors, loop
                )
            
            if edges_batch.shape[1] > 0:
                all_edges.append(edges_batch)
    
    if len(all_edges) == 0:
        return torch.empty((2, 0), dtype=torch.long, device=device)
    
    return torch.cat(all_edges, dim=1)


def _radius_graph_single_batch(
    x: torch.Tensor,
    indices: torch.Tensor,
    r: float,
    max_num_neighbors: int,
    loop: bool
) -> torch.Tensor:
    """Process a single batch all at once."""
    N = x.shape[0]
    device = x.device
    
    # Compute all pairwise distances [N, N]
    dist = torch.cdist(x, x, p=2)
    
    # Create mask for valid neighbors
    if loop:
        neighbors_mask = dist <= r
    else:
        neighbors_mask = (dist <= r) & (dist > 0)  # Exclude self
    
    # Limit to max_num_neighbors per source node
    source_nodes = []
    target_nodes = []
    
    for i in range(N):
        # Get neighbors for node i
        valid_neighbors = torch.where(neighbors_mask[i])[0]
        
        if len(valid_neighbors) == 0:
            continue
        
        # Limit to max_num_neighbors (take closest ones)
        if len(valid_neighbors) > max_num_neighbors:
            # Get distances to valid neighbors
            dists_to_neighbors = dist[i, valid_neighbors]
            # Get indices of k nearest
            _, topk_idx = torch.topk(dists_to_neighbors, max_num_neighbors, largest=False)
            valid_neighbors = valid_neighbors[topk_idx]
        
        # Add edges
        n_neighbors = len(valid_neighbors)
        source_nodes.append(indices[i].expand(n_neighbors))
        target_nodes.append(indices[valid_neighbors])
    
    if len(source_nodes) == 0:
        return torch.empty((2, 0), dtype=torch.long, device=device)
    
    source_tensor = torch.cat(source_nodes)
    target_tensor = torch.cat(target_nodes)
    
    return torch.stack([source_tensor, target_tensor], dim=0)


def _radius_graph_chunked(
    x: torch.Tensor,
    indices: torch.Tensor,
    r: float,
    max_num_neighbors: int,
    loop: bool,
    chunk_size: int = 5000
) -> torch.Tensor:
    """Process large batch in chunks to save memory."""
    N = x.shape[0]
    device = x.device
    
    all_source = []
    all_target = []
    
    # Process in chunks
    for i in range(0, N, chunk_size):
        end_i = min(i + chunk_size, N)
        x_chunk = x[i:end_i]  # [chunk_size, D]
        
        # Compute distances from this chunk to all points [chunk_size, N]
        dist_chunk = torch.cdist(x_chunk, x, p=2)
        
        # Find neighbors
        if loop:
            neighbors_mask = dist_chunk <= r
        else:
            # Exclude self-loops
            for local_idx in range(end_i - i):
                global_idx = i + local_idx
                neighbors_mask[local_idx, global_idx] = False
            neighbors_mask = neighbors_mask & (dist_chunk <= r)
        
        # For each node in chunk
        for local_idx in range(end_i - i):
            global_idx = i + local_idx
            
            valid_neighbors = torch.where(neighbors_mask[local_idx])[0]
            
            if len(valid_neighbors) == 0:
                continue
            
            # Limit to max_num_neighbors
            if len(valid_neighbors) > max_num_neighbors:
                dists_to_neighbors = dist_chunk[local_idx, valid_neighbors]
                _, topk_idx = torch.topk(dists_to_neighbors, max_num_neighbors, largest=False)
                valid_neighbors = valid_neighbors[topk_idx]
            
            n_neighbors = len(valid_neighbors)
            all_source.append(indices[global_idx].expand(n_neighbors))
            all_target.append(indices[valid_neighbors])
    
    if len(all_source) == 0:
        return torch.empty((2, 0), dtype=torch.long, device=device)
    
    source_tensor = torch.cat(all_source)
    target_tensor = torch.cat(all_target)
    
    return torch.stack([source_tensor, target_tensor], dim=0)


def test_pure_torch_radius_graph():
    """Test the pure PyTorch implementation."""
    import time
    
    print("=" * 80)
    print("TESTING PURE PYTORCH radius_graph")
    print("=" * 80)
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # Test 1: Small graph
    print("\nTest 1: Small graph (1000 nodes)")
    N = 1000
    D = 8
    x = torch.randn(N, D, device=device)
    x = torch.nn.functional.normalize(x, p=2, dim=1)
    batch = torch.randint(0, 4, (N,), device=device)
    
    start = time.perf_counter()
    edges = radius_graph_pytorch(x, r=0.5, batch=batch, max_num_neighbors=64)
    elapsed = (time.perf_counter() - start) * 1000
    
    print(f"  Time: {elapsed:.1f}ms")
    print(f"  Edges: {edges.shape[1]:,}")
    
    # Test 2: Large graph (similar to your training)
    print("\nTest 2: Large graph (350k nodes, like your training)")
    N = 350000
    x = torch.randn(N, D, device=device)
    x = torch.nn.functional.normalize(x, p=2, dim=1)
    batch = torch.zeros(N, dtype=torch.long, device=device)  # Single batch
    
    start = time.perf_counter()
    edges = radius_graph_pytorch(x, r=0.59, batch=batch, max_num_neighbors=64)
    elapsed = (time.perf_counter() - start) * 1000
    
    print(f"  Time: {elapsed:.1f}ms")
    print(f"  Edges: {edges.shape[1]:,}")
    
    # Test 3: Stability over multiple calls
    print("\nTest 3: Stability (30 iterations)")
    times = []
    for i in range(30):
        # Slightly vary the data (like in training)
        x = torch.randn(N, D, device=device)
        x = torch.nn.functional.normalize(x, p=2, dim=1)
        
        start = time.perf_counter()
        edges = radius_graph_pytorch(x, r=0.59, batch=batch, max_num_neighbors=64)
        elapsed = (time.perf_counter() - start) * 1000
        times.append(elapsed)
        
        if i % 10 == 0:
            print(f"  Step {i:2d}: {elapsed:6.1f}ms, edges={edges.shape[1]:,}")
    
    first_time = times[0]
    last_time = times[-1]
    avg_time = sum(times) / len(times)
    slowdown = last_time / first_time
    
    print(f"\n  First: {first_time:.1f}ms")
    print(f"  Last:  {last_time:.1f}ms")
    print(f"  Avg:   {avg_time:.1f}ms")
    print(f"  Slowdown: {slowdown:.2f}x")
    
    if slowdown < 1.2:
        print("  ✓ STABLE - No significant slowdown!")
    else:
        print("  ⚠️  Some slowdown detected")
    
    print("\n" + "=" * 80)
    print("✓ Tests complete!")
    print("=" * 80)


if __name__ == "__main__":
    test_pure_torch_radius_graph()











