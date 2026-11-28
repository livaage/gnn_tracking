# /home/lv7805/gnn_tracking/test_with_backward_pass.py

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_cluster import radius_graph
import time

device = torch.device('cuda')

# Load real data  
data = torch.load("/scratch/gpfs/IOJALVO/gnn-tracking/object_condensation/cms_mc/ptcut0p9_pc/part_0/data_0_s0.pt")
x_data = data.x.to(device)

if x_data.shape[1] != 24:
    proj = torch.randn(x_data.shape[1], 24, device=device)
    x_data = x_data @ proj

batch_data = data.batch.to(device) if hasattr(data, 'batch') and data.batch is not None else torch.zeros(len(x_data), dtype=torch.long, device=device)

# Create a simple model
model = nn.Linear(x_data.shape[1], 24).to(device)
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

print("Testing radius_graph WITH backward pass and optimizer.step()")
print("="*80)

times = []

for step in range(60):
    # Forward pass
    embeddings = model(x_data)
    embeddings_norm = F.normalize(embeddings, p=2, dim=1)
    
    # Time radius_graph
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    
    edges = radius_graph(embeddings_norm.detach(), r=0.4, batch=batch_data, 
                        loop=False, max_num_neighbors=64)
    
    torch.cuda.synchronize()
    t_radius = (time.perf_counter() - t0) * 1000
    times.append(t_radius)
    
    # Complete the training step (THIS IS KEY!)
    loss = embeddings.sum()  # Dummy loss
    loss.backward()
    optimizer.step()
    optimizer.zero_grad()
    
    if (step + 1) % 10 == 0:
        avg = sum(times[-10:]) / 10
        per_node = (avg / len(x_data)) * 1000
        print(f"Steps {step-8:2d}-{step+1:2d}: {avg:6.1f}ms ({per_node:.2f}µs/node)")

first10 = sum(times[:10]) / 10
last10 = sum(times[-10:]) / 10
print(f"\nFirst 10: {first10:.1f}ms")
print(f"Last 10: {last10:.1f}ms")  
print(f"Slowdown: {last10/first10:.3f}x")

if last10/first10 > 1.3:
    print("\n❌ FOUND IT! Backward/optimizer causes the slowdown!")
else:
    print("\n✅ Stable even with backward/optimizer")
