#!/usr/bin/env python3
"""
Test if data loading itself is slowing down.
This isolates the data loading from the training.
"""

import time
import torch
import gc

# Adjust these imports to match your setup
# from your_training_script import get_dataloader

def test_data_loading_speed(dataloader, num_batches=100):
    """
    Test if data loading slows down over time.
    
    This will tell you if the problem is in:
    - point_cloud_builder
    - Dataset loading
    - DataLoader workers
    """
    print("="*80)
    print("TESTING DATA LOADING SPEED")
    print("="*80)
    
    times = []
    mem_history = []
    
    for idx, batch in enumerate(dataloader):
        if idx >= num_batches:
            break
        
        start = time.time()
        
        # Just access the batch data
        if hasattr(batch, 'x'):
            _ = batch.x
        if hasattr(batch, 'edge_index'):
            _ = batch.edge_index
            
        # Ensure any CUDA transfers are complete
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
        
        # Print every 10 steps
        if idx % 10 == 0:
            print(f"Batch {idx:3d}: {elapsed*1000:7.2f}ms  (Memory: {mem:.2f}GB)")
    
    # Analysis
    print("\n" + "="*80)
    print("ANALYSIS")
    print("="*80)
    
    # Timing analysis
    first_10_avg = sum(times[:10]) / 10
    last_10_avg = sum(times[-10:]) / 10
    overall_avg = sum(times) / len(times)
    
    slowdown = last_10_avg / first_10_avg if first_10_avg > 0 else 1
    
    print(f"\nTiming:")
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
    if slowdown > 1.5:
        print("⚠️  DATA LOADING IS SLOWING DOWN!")
        print("\nThis is the problem! It's in your data loading pipeline:")
        print("  - If using point_cloud_builder: Apply the fix from MEMORY_LEAK_FIX_SUMMARY.md")
        print("  - If using pre-processed .pt files: Check TrackingDataset.get() method")
        print("  - Check DataLoader num_workers setting")
        return True
    elif mem_growth > 1.0:
        print("⚠️  DATA LOADING IS LEAKING MEMORY!")
        print(f"\nMemory grew by {mem_growth:.2f}GB over {num_batches} batches")
        print("  - This will eventually cause slowdown")
        print("  - Check point_cloud_builder or dataset caching")
        return True
    else:
        print("✓  Data loading speed is stable")
        print("\nThe slowdown is NOT in data loading. Check:")
        print("  - Model forward/backward pass")
        print("  - Loss function")
        print("  - Optimizer")
        return False


if __name__ == "__main__":
    print("""
    Data Loading Speed Test
    ========================
    
    This will test if your data loading is slowing down.
    
    Usage:
    
    ```python
    from test_data_loading_only import test_data_loading_speed
    from your_training_script import get_dataloader
    
    dataloader = get_dataloader()  # Your training dataloader
    test_data_loading_speed(dataloader, num_batches=100)
    ```
    
    If this shows slowdown, the problem is in your data loading pipeline,
    most likely the point_cloud_builder.
    """)


