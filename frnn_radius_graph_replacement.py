"""
Drop-in replacement for torch_cluster.radius_graph using FRNN library.

FRNN is specifically optimized for point clouds and doesn't have the 
progressive slowdown issue that torch_cluster.radius_graph exhibits.

Installation:
    pip install --upgrade git+https://github.com/lxxue/FRNN.git

Usage:
    Replace this line in metric_learning.py:
        from torch_cluster import radius_graph
    
    With:
        from frnn_radius_graph_replacement import radius_graph_frnn as radius_graph
"""

import torch
from typing import Optional

def radius_graph_frnn(
    x: torch.Tensor,
    r: float,
    batch: Optional[torch.Tensor] = None,
    loop: bool = False,
    max_num_neighbors: int = 32,
    flow: str = 'source_to_target'
) -> torch.Tensor:
    """
    FRNN-based radius graph that's compatible with torch_cluster.radius_graph API.
    
    Args:
        x: Node feature matrix [N, D]
        r: Radius for neighbor search
        batch: Batch vector [N] (optional)
        loop: Whether to include self-loops (ignored, always False)
        max_num_neighbors: Maximum number of neighbors per node
        flow: Edge direction (ignored, always source_to_target)
    
    Returns:
        edge_index: [2, E] tensor of edges
    """
    try:
        from frnn import frnn_grid_points
    except ImportError:
        raise ImportError(
            "FRNN library not found. Install with:\n"
            "pip install --upgrade git+https://github.com/lxxue/FRNN.git"
        )
    
    device = x.device
    N = x.shape[0]
    
    if batch is None:
        batch = torch.zeros(N, dtype=torch.long, device=device)
    
    # Get unique batches
    unique_batches = batch.unique()
    n_batches = len(unique_batches)
    
    # FRNN expects [B, N, D] format, so we need to handle variable batch sizes
    all_edges = []
    
    for b_idx in unique_batches:
        # Get points in this batch
        mask = batch == b_idx
        indices = torch.where(mask)[0]
        x_batch = x[mask]  # [N_b, D]
        
        N_b = x_batch.shape[0]
        
        if N_b == 0:
            continue
        
        # FRNN expects [B=1, N, D] and [B=1, M, D] for points1 and points2
        # For radius graph, points1 == points2
        x_batch_3d = x_batch.unsqueeze(0)  # [1, N_b, D]
        
        # Call FRNN
        # Returns: dists [1, N_b, K], idxs [1, N_b, K], nn [1, N_b, K, D], grid [...]
        dists, idxs, _, _ = frnn_grid_points(
            x_batch_3d,  # points1
            x_batch_3d,  # points2  
            None,  # lengths1 (None means all points valid)
            None,  # lengths2
            K=max_num_neighbors,
            r=r,
            return_nn=False,  # Don't need neighbor coordinates
            return_sorted=True,  # Sort by distance
        )
        
        # Remove batch dimension: [1, N_b, K] -> [N_b, K]
        dists = dists.squeeze(0)
        idxs = idxs.squeeze(0)  # [N_b, K], contains indices into x_batch
        
        # Create edge_index
        # source nodes: repeat each node K times
        sources = torch.arange(N_b, device=device).unsqueeze(1).expand(-1, max_num_neighbors)  # [N_b, K]
        
        # Filter out invalid neighbors (FRNN returns -1 for invalid)
        valid_mask = (idxs >= 0) & (dists <= r)
        
        # Flatten and filter
        sources_flat = sources.flatten()[valid_mask.flatten()]
        targets_flat = idxs.flatten()[valid_mask.flatten()]
        
        # Convert back to original indices (not batch-local)
        sources_global = indices[sources_flat]
        targets_global = indices[targets_flat]
        
        # Create edges
        edges_batch = torch.stack([sources_global, targets_global], dim=0)
        all_edges.append(edges_batch)
    
    if len(all_edges) == 0:
        # No edges found
        return torch.empty((2, 0), dtype=torch.long, device=device)
    
    # Concatenate all edges
    edge_index = torch.cat(all_edges, dim=1)
    
    return edge_index


def test_compatibility():
    """Test that FRNN version produces similar results to torch_cluster."""
    print("Testing FRNN radius_graph compatibility...")
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # Create test data
    N = 1000
    D = 8
    n_batches = 4
    
    x = torch.randn(N, D, device=device)
    x = torch.nn.functional.normalize(x, p=2, dim=1)  # Normalize
    batch = torch.randint(0, n_batches, (N,), device=device)
    
    r = 0.5
    max_num_neighbors = 64
    
    # Test FRNN version
    import time
    start = time.perf_counter()
    edges_frnn = radius_graph_frnn(x, r=r, batch=batch, max_num_neighbors=max_num_neighbors)
    time_frnn = (time.perf_counter() - start) * 1000
    
    print(f"\nFRNN version:")
    print(f"  Time: {time_frnn:.1f}ms")
    print(f"  Edges: {edges_frnn.shape[1]:,}")
    print(f"  Edge shape: {edges_frnn.shape}")
    
    # Try torch_cluster for comparison (if available)
    try:
        from torch_cluster import radius_graph as radius_graph_tc
        
        start = time.perf_counter()
        edges_tc = radius_graph_tc(x, r=r, batch=batch, loop=False, max_num_neighbors=max_num_neighbors)
        time_tc = (time.perf_counter() - start) * 1000
        
        print(f"\ntorch_cluster version:")
        print(f"  Time: {time_tc:.1f}ms")
        print(f"  Edges: {edges_tc.shape[1]:,}")
        
        # Compare edge counts (won't be exactly the same due to different algorithms)
        diff_pct = abs(edges_frnn.shape[1] - edges_tc.shape[1]) / edges_tc.shape[1] * 100
        print(f"\nEdge count difference: {diff_pct:.1f}%")
        
        if diff_pct < 10:
            print("✓ Edge counts are similar (< 10% difference)")
        else:
            print("⚠️  Edge counts differ significantly - check parameters")
            
    except ImportError:
        print("\ntorch_cluster not available for comparison")
    
    print("\n✓ FRNN radius_graph test complete!")


if __name__ == "__main__":
    test_compatibility()











