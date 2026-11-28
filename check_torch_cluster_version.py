#!/usr/bin/env python3
"""Check torch_cluster version and test if upgrading might help."""

import sys
import torch

print("=" * 80)
print("TORCH_CLUSTER DIAGNOSTIC")
print("=" * 80)

# Check PyTorch version
print(f"\nPyTorch version: {torch.__version__}")
print(f"CUDA available: {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"CUDA version: {torch.version.cuda}")

# Check torch_cluster
try:
    import torch_cluster
    print(f"\ntorch_cluster version: {torch_cluster.__version__}")
    print(f"torch_cluster location: {torch_cluster.__file__}")
except ImportError:
    print("\n❌ torch_cluster not found!")
    sys.exit(1)

# Test if radius_graph shows progressive slowdown
print("\n" + "=" * 80)
print("TESTING radius_graph FOR PROGRESSIVE SLOWDOWN")
print("=" * 80)

from torch_cluster import radius_graph
import time

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Simulate embeddings that are clustering (like in training)
n_points = 50000
n_dims = 8
batch_size = 16

# Create random points
x = torch.randn(n_points, n_dims, device=device)
batch = torch.randint(0, batch_size, (n_points,), device=device)

# Normalize to make them cluster-like
x = x / x.norm(dim=1, keepdim=True)

times = []
print(f"\nRunning radius_graph 50 times with {n_points:,} points...")
print("Step | Time (ms) | Slowdown")
print("-" * 40)

for step in range(50):
    # Gradually make embeddings cluster more (simulate training)
    if step > 0:
        # Make points cluster together slightly
        x = x + 0.01 * torch.randn_like(x)
        x = x / x.norm(dim=1, keepdim=True)
    
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    
    start = time.perf_counter()
    edge_index = radius_graph(
        x,
        r=1.0,
        batch=batch,
        loop=False,
        max_num_neighbors=256,
    )
    
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    
    elapsed = (time.perf_counter() - start) * 1000  # ms
    times.append(elapsed)
    
    if step % 10 == 0 or step == 49:
        slowdown = elapsed / times[0] if times[0] > 0 else 1.0
        status = "⚠️" if slowdown > 1.5 else ""
        print(f"{step:4d} | {elapsed:8.1f}  | {slowdown:5.2f}x {status}")
        print(f"       | Edges: {edge_index.shape[1]:,}")

print("\n" + "=" * 80)
print("RESULTS")
print("=" * 80)

first_time = times[0]
last_time = times[-1]
avg_time = sum(times) / len(times)
max_time = max(times)
slowdown_factor = last_time / first_time if first_time > 0 else 1.0

print(f"\nFirst iteration: {first_time:.1f}ms")
print(f"Last iteration:  {last_time:.1f}ms")
print(f"Average time:    {avg_time:.1f}ms")
print(f"Max time:        {max_time:.1f}ms")
print(f"Slowdown factor: {slowdown_factor:.2f}x")

if slowdown_factor > 1.5:
    print("\n⚠️  CONFIRMED: radius_graph shows progressive slowdown!")
    print("\nPossible solutions:")
    print("1. Upgrade torch_cluster to latest version")
    print("2. Switch to a different graph construction method")
    print("3. Report bug to torch_cluster maintainers")
else:
    print("\n✓ radius_graph performance is stable")
    print("The slowdown in your training must be from something else!")

print("\n" + "=" * 80)
print("RECOMMENDED ACTIONS")
print("=" * 80)

print("""
1. Try upgrading torch_cluster:
   pip install --upgrade torch-cluster

2. Check for known issues:
   https://github.com/rusty1s/pytorch_cluster/issues

3. If upgrade doesn't help, consider alternative graph construction:
   - Use frnn (Fast Radius Nearest Neighbors) library
   - Implement custom radius search with torch operations
   - Use different edge sampling strategy
""")

