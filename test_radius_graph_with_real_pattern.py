#!/usr/bin/env python3
"""
Test radius_graph with the ACTUAL pattern from your training:
- Real batch sizes
- Real number of points
- Embeddings that cluster over time (like in training)
"""

import torch
from torch_cluster import radius_graph
import time

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print("=" * 80)
print("TESTING radius_graph WITH REAL TRAINING PATTERN")
print("=" * 80)

# Your actual data sizes
n_points_per_batch = [323258, 353575]  # From your debug output
n_dims = 8  # typical embedding dimension
r_emb = 0.59
max_num_neighbors = 64

print(f"\nSettings:")
print(f"  r_emb: {r_emb}")
print(f"  max_num_neighbors: {max_num_neighbors}")
print(f"  Points per batch: ~{sum(n_points_per_batch)//2:,}")

times = []
edge_counts = []

for step in range(30):
    # Alternate between two batch sizes (like real training)
    n_points = n_points_per_batch[step % 2]
    n_batches = 16
    
    # Create embeddings that cluster more over time (simulating training)
    # Start spread out, gradually cluster
    clustering_factor = 1.0 + step * 0.05  # Gets more clustered
    
    # Create some cluster centers
    n_clusters = 100
    cluster_centers = torch.randn(n_clusters, n_dims, device=device)
    
    # Assign points to clusters
    cluster_ids = torch.randint(0, n_clusters, (n_points,), device=device)
    
    # Points = cluster center + small noise (gets smaller as clustering increases)
    noise_scale = 1.0 / clustering_factor
    x = cluster_centers[cluster_ids] + noise_scale * torch.randn(n_points, n_dims, device=device)
    
    # Normalize (as we're now doing in the code)
    x = torch.nn.functional.normalize(x, p=2, dim=1)
    
    # Create batch indices
    batch = torch.randint(0, n_batches, (n_points,), device=device)
    
    # Time radius_graph with CUDA sync
    if torch.cuda.is_available():
        torch.cuda.empty_cache()  # Like we do in training
        torch.cuda.synchronize()
    
    start = time.perf_counter()
    
    edge_index = radius_graph(
        x,
        r=r_emb,
        batch=batch,
        loop=False,
        max_num_neighbors=max_num_neighbors,
    )
    
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    
    elapsed = (time.perf_counter() - start) * 1000  # ms
    times.append(elapsed)
    edge_counts.append(edge_index.shape[1])
    
    if step % 5 == 0 or step == 29:
        slowdown = elapsed / times[0] if times[0] > 0 else 1.0
        status = "⚠️" if slowdown > 1.5 else ""
        print(f"Step {step:2d}: {elapsed:7.1f}ms, edges={edge_index.shape[1]:9,}, "
              f"clustering={clustering_factor:.2f}, slowdown={slowdown:.2f}x {status}")

print("\n" + "=" * 80)
print("RESULTS")
print("=" * 80)

first_time = times[0]
last_time = times[-1]
avg_time = sum(times) / len(times)
slowdown = last_time / first_time if first_time > 0 else 1.0

first_edges = edge_counts[0]
last_edges = edge_counts[-1]

print(f"\nTime:")
print(f"  First: {first_time:.1f}ms")
print(f"  Last:  {last_time:.1f}ms") 
print(f"  Slowdown: {slowdown:.2f}x")

print(f"\nEdges:")
print(f"  First: {first_edges:,}")
print(f"  Last:  {last_edges:,}")
print(f"  Change: {(last_edges/first_edges - 1)*100:+.1f}%")

if slowdown > 1.5:
    print("\n⚠️  CONFIRMED: radius_graph shows progressive slowdown!")
    print("This is likely a bug in torch_cluster when called repeatedly.")
    print("\nPossible workarounds:")
    print("1. Restart Python process periodically (not practical)")
    print("2. Use a different library (FRNN)")
    print("3. Reduce batch size to limit impact")
    print("4. Report bug to torch_cluster maintainers")
else:
    print("\n✓ No significant slowdown detected")
    print("The issue in your training must be something else!")

