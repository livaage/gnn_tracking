# /home/lv7805/gnn_tracking/test_training_no_logging.py

import torch
import torch.nn as nn
from torch_cluster import radius_graph
import time

device = torch.device('cuda')

# Load real data files
data_files = []
for i in range(50):
    try:
        data = torch.load(f"/scratch/gpfs/IOJALVO/gnn-tracking/object_condensation/cms_mc/ptcut0p9_pc/part_0/data_{i}_s0.pt")
        data_files.append(data)
    except:
        break

print(f"Loaded {len(data_files)} files")

# Simple model
model = nn.Linear(22, 24).cuda()  # Your input dim is 14
optimizer = torch.optim.Adam(model.parameters())

times = []

for step in range(100):
    data = data_files[step % len(data_files)]
    x = data.x.cuda()
    
    # Forward
    embeddings = model(x)
    embeddings = torch.nn.functional.normalize(embeddings, p=2, dim=1)
    
    # Get batch
    batch = data.batch.cuda() if hasattr(data, 'batch') and data.batch is not None else torch.zeros(len(x), dtype=torch.long, device='cuda')
    
    # Time radius_graph
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    edges = radius_graph(embeddings.detach(), 0.4, batch, False, 32)
    torch.cuda.synchronize()
    t = (time.perf_counter() - t0) * 1000
    times.append((t, len(x)))
    
    # Complete training step
    loss = embeddings.sum()
    loss.backward()
    optimizer.step()
    optimizer.zero_grad()
    
    # NO LOGGING AT ALL!
    
    if (step + 1) % 10 == 0:
        recent = times[-10:]
        avg_per_node = sum(t/n for t, n in recent) / 10 * 1000
        print(f"Steps {step-8:2d}-{step+1:2d}: {avg_per_node:.2f}µs/node")

first10_per_node = sum(t/n for t, n in times[:10]) / 10 * 1000
last10_per_node = sum(t/n for t, n in times[-10:]) / 10 * 1000
print(f"\nFirst 10: {first10_per_node:.2f}µs/node")
print(f"Last 10: {last10_per_node:.2f}µs/node")
print(f"Slowdown: {last10_per_node/first10_per_node:.3f}x")

if last10_per_node / first10_per_node > 1.3:
    print("\n❌ Slowdown happens even WITHOUT Lightning!")
else:
    print("\n✅ Stable without Lightning - the problem IS Lightning!")
