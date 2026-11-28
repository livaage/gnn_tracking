"""
Memory-efficient chunked radius_graph for large point clouds.

Instead of computing full N×N distance matrix (which requires N²×4 bytes),
we process in chunks to stay within GPU memory limits.
"""

import torch
from typing import Optional
import math
import time


def chunked_radius_graph(
    x: torch.Tensor,
    r: float,
    batch: Optional[torch.Tensor] = None,
    loop: bool = False,
    max_num_neighbors: int = 32,
    chunk_size: int = 5000,  # Process 5k nodes at a time
) -> torch.Tensor:
    """
    Memory-efficient radius graph using chunked computation.
    
    Args:
        x: Node features [N, D]
        r: Radius
        batch: Batch assignment [N]
        loop: Include self-loops
        max_num_neighbors: Max neighbors per node
        chunk_size: Number of source nodes to process at once
        
    Returns:
        edge_index: [2, E]
        
    Memory usage:
        O(chunk_size × N) instead of O(N²)
        Example: 5000 × 300k × 4 bytes = 6 GB (manageable!)
    """
    if batch is None:
        # Single batch
        batch = torch.zeros(len(x), dtype=torch.long, device=x.device)
    
    all_edges = []
    
    # Process each batch separately
    for batch_id in batch.unique():
        batch_mask = batch == batch_id
        x_batch = x[batch_mask]
        batch_node_indices = torch.where(batch_mask)[0]
        
        N = len(x_batch)
        
        # Process in chunks to avoid OOM
        num_chunks = math.ceil(N / chunk_size)
        
        for chunk_idx in range(num_chunks):
            start_idx = chunk_idx * chunk_size
            end_idx = min((chunk_idx + 1) * chunk_size, N)
            
            # Source nodes for this chunk
            x_src = x_batch[start_idx:end_idx]  # [chunk_size, D]
            
            # Compute distances from these sources to ALL targets
            # Shape: [chunk_size, N]
            dist = torch.cdist(x_src, x_batch, p=2.0)
            
            # Exclude self-loops if needed
            if not loop:
                # Set diagonal elements to large value
                for i in range(len(x_src)):
                    global_idx = start_idx + i
                    if global_idx < N:
                        dist[i, global_idx] = r + 1.0
            
            # Find neighbors within radius
            mask = dist < r  # [chunk_size, N]
            
            # Limit to max_num_neighbors per source node
            if max_num_neighbors > 0:
                # For each source node (row), keep only k closest neighbors
                num_neighbors = mask.sum(dim=1)  # [chunk_size]
                
                for i in range(len(x_src)):
                    if num_neighbors[i] > max_num_neighbors:
                        # Get k-th smallest distance
                        row_dist = dist[i]
                        kth_dist = torch.kthvalue(row_dist, max_num_neighbors + 1).values
                        mask[i] = mask[i] & (dist[i] <= kth_dist)
            
            # Convert to edge indices
            src_local, dst_local = torch.where(mask)
            src_global = src_local + start_idx  # Offset within batch
            
            # Map to global node indices
            src_nodes = batch_node_indices[src_global]
            dst_nodes = batch_node_indices[dst_local]
            
            chunk_edges = torch.stack([src_nodes, dst_nodes], dim=0)
            all_edges.append(chunk_edges)
    
    if len(all_edges) == 0:
        return torch.zeros((2, 0), dtype=torch.long, device=x.device)
    
    return torch.cat(all_edges, dim=1)


def adaptive_chunked_radius_graph(
    x: torch.Tensor,
    r: float,
    batch: Optional[torch.Tensor] = None,
    loop: bool = False,
    max_num_neighbors: int = 32,
) -> torch.Tensor:
    """
    Automatically choose chunk size based on available GPU memory.
    
    For N nodes and D dimensions:
    - Distance matrix for chunk: chunk_size × N × 4 bytes
    - Target: Use ~4 GB max
    - chunk_size = min(N, 4GB / (N × 4))
    """
    N = len(x)
    
    # Target 4 GB for distance matrix
    target_bytes = 4 * 1024**3
    bytes_per_element = 4  # float32
    
    # chunk_size × N × bytes_per_element <= target_bytes
    optimal_chunk_size = int(target_bytes / (N * bytes_per_element))
    
    # Clamp between reasonable bounds
    chunk_size = max(1000, min(optimal_chunk_size, 10000))
    
    return chunked_radius_graph(x, r, batch, loop, max_num_neighbors, chunk_size)


if __name__ == "__main__":
    print("Testing chunked radius_graph...")
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # Test with large data
    N = 300000
    D = 24
    
    x = torch.randn(N, D, device=device)
    x = torch.nn.functional.normalize(x, p=2, dim=1)
    batch = torch.zeros(N, dtype=torch.long, device=device)
    
    print(f"\nTesting with {N:,} nodes...")
    
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    
    edges = adaptive_chunked_radius_graph(x, r=0.4, batch=batch, max_num_neighbors=64)
    
    torch.cuda.synchronize()
    t = (time.perf_counter() - t0) * 1000
    
    print(f"✓ Completed in {t:.1f}ms")
    print(f"  Edges found: {edges.shape[1]:,}")
    print(f"  Edges per node: {edges.shape[1] / N:.1f}")

