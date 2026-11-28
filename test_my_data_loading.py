#!/usr/bin/env python3
"""
Test data loading speed for your specific training setup.
Works with your PyTorch Lightning CLI config files.
"""

import sys
import time
import torch
import gc
from pathlib import Path

# Add your path
sys.path.insert(0, str(Path.home() / "gnn_tracking" / "src"))

from gnn_tracking.utils.loading import TrackingDataModule


def test_dataloader_from_config(config_path: str, num_batches: int = 100):
    """
    Test data loading speed using your actual config file.
    
    Args:
        config_path: Path to your YAML config file
        num_batches: Number of batches to test
    """
    import yaml
    
    print("="*80)
    print("TESTING YOUR DATA LOADING")
    print("="*80)
    
    # Load config
    with open(config_path) as f:
        config = yaml.safe_load(f)
    
    # Extract data config
    data_config = config.get('data', {})
    
    print(f"\nConfig file: {config_path}")
    print(f"Data config keys: {list(data_config.keys())}")
    
    # Check if using point_cloud_builder
    if 'builder_params' in data_config:
        print("\n⚠️  WARNING: You're using point_cloud_builder!")
        print("   This is known to have memory leaks causing slowdown.")
        print(f"   Builder params: {data_config['builder_params']}")
    else:
        print("\n✓  Using pre-processed .pt files")
    
    # Create data module
    print("\nCreating data module...")
    data_module = TrackingDataModule(**data_config)
    data_module.setup("fit")
    
    # Get train dataloader
    train_loader = data_module.train_dataloader()
    
    print(f"Train dataset size: {len(data_module.datasets['train'])}")
    print(f"Batch size: {data_config.get('train', {}).get('batch_size', 1)}")
    print(f"Num workers: {data_config.get('cpus', 1)}")
    
    # Test loading speed
    print(f"\n{'='*80}")
    print(f"LOADING {num_batches} BATCHES")
    print(f"{'='*80}\n")
    
    times = []
    mem_history = []
    
    for idx, batch in enumerate(train_loader):
        if idx >= num_batches:
            break
        
        start = time.time()
        
        # Access batch data
        if hasattr(batch, 'x'):
            _ = batch.x
        if hasattr(batch, 'edge_index'):
            _ = batch.edge_index
        
        # Ensure transfers complete
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        
        elapsed = time.time() - start
        times.append(elapsed)
        
        # Check memory
        if torch.cuda.is_available():
            mem = torch.cuda.memory_allocated() / 1024**3
        else:
            import psutil, os
            mem = psutil.Process(os.getpid()).memory_info().rss / 1024**3
        mem_history.append(mem)
        
        # Print progress
        if idx % 10 == 0:
            nodes = batch.num_nodes if hasattr(batch, 'num_nodes') else 'N/A'
            edges = batch.edge_index.shape[1] if hasattr(batch, 'edge_index') else 'N/A'
            print(f"Batch {idx:3d}: {elapsed*1000:7.2f}ms  "
                  f"(Memory: {mem:.2f}GB, Nodes: {nodes}, Edges: {edges})")
    
    # Analysis
    print(f"\n{'='*80}")
    print("RESULTS")
    print(f"{'='*80}\n")
    
    # Timing analysis
    first_10_avg = sum(times[:10]) / 10 if len(times) >= 10 else times[0]
    last_10_avg = sum(times[-10:]) / 10 if len(times) >= 10 else times[-1]
    overall_avg = sum(times) / len(times)
    
    slowdown = last_10_avg / first_10_avg if first_10_avg > 0 else 1
    
    print(f"Timing:")
    print(f"  First 10 average:  {first_10_avg*1000:7.2f}ms")
    print(f"  Last 10 average:   {last_10_avg*1000:7.2f}ms")
    print(f"  Overall average:   {overall_avg*1000:7.2f}ms")
    print(f"  Slowdown factor:   {slowdown:.2f}x")
    
    # Memory analysis
    mem_growth = mem_history[-1] - mem_history[0]
    print(f"\nMemory:")
    print(f"  Starting:  {mem_history[0]:.2f}GB")
    print(f"  Ending:    {mem_history[-1]:.2f}GB")
    print(f"  Growth:    {mem_growth:+.2f}GB")
    
    # Verdict
    print(f"\n{'='*80}")
    if slowdown > 2.0:
        print("🔴 DATA LOADING IS SLOWING DOWN SIGNIFICANTLY!")
        print(f"\n   Slowdown: {slowdown:.1f}x over {num_batches} batches")
        if 'builder_params' in data_config:
            print("\n   CAUSE: point_cloud_builder memory leak")
            print("\n   SOLUTIONS:")
            print("   1. Pre-process data: Use .pt files instead of on-the-fly processing")
            print("   2. Apply memory leak fix to point_cloud_builder.py")
        else:
            print("\n   CAUSE: Unknown - check TrackingDataset.get() method")
        return True
    elif slowdown > 1.5:
        print("🟡 DATA LOADING HAS MODERATE SLOWDOWN")
        print(f"\n   Slowdown: {slowdown:.1f}x")
        print("   This may compound over longer training runs")
        return True
    elif mem_growth > 1.0:
        print("🟡 MEMORY IS LEAKING")
        print(f"\n   Memory growth: {mem_growth:.2f}GB over {num_batches} batches")
        print("   This will eventually cause slowdown")
        return True
    else:
        print("✅ DATA LOADING IS STABLE!")
        print("\n   The slowdown is NOT in data loading.")
        print("   Next: Profile the training loop (model/loss/optimizer)")
        return False


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Test data loading speed")
    parser.add_argument("--config", "-c", required=True, help="Path to your config YAML file")
    parser.add_argument("--num-batches", "-n", type=int, default=100, 
                        help="Number of batches to test (default: 100)")
    
    args = parser.parse_args()
    
    test_dataloader_from_config(args.config, args.num_batches)

