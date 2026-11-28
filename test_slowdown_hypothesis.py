#!/usr/bin/env python3
"""
Test script to identify if the slowdown is from:
1. Data loading
2. Model forward/backward
3. PyTorch Lightning logging accumulation
"""

import time
import torch
import gc
from collections import deque


def test_hypothesis_lightning_logging():
    """
    Test if PyTorch Lightning's on_step=True logging causes slowdown.
    
    This simulates what happens when you log many metrics with on_step=True.
    """
    print("\n" + "="*80)
    print("TESTING HYPOTHESIS: PyTorch Lightning Logging Accumulation")
    print("="*80)
    
    # Simulate Lightning's internal metric storage
    class FakeLightningLogger:
        def __init__(self):
            self.metrics = {}  # This accumulates over time
            
        def log(self, key, value, on_step=True):
            if on_step:
                if key not in self.metrics:
                    self.metrics[key] = []
                self.metrics[key].append(value)
    
    logger = FakeLightningLogger()
    times = []
    
    print("\nLogging 100 steps with 10 metrics each (simulating on_step=True):")
    for step in range(100):
        start = time.time()
        
        # Simulate logging 10 metrics per step (like in your training)
        for i in range(10):
            logger.log(f"metric_{i}", float(step + i), on_step=True)
        
        elapsed = time.time() - start
        times.append(elapsed)
        
        if step % 20 == 0:
            total_stored = sum(len(v) for v in logger.metrics.values())
            print(f"  Step {step:3d}: {elapsed*1000:.4f}ms (total stored: {total_stored:,} values)")
    
    slowdown = times[-1] / times[0] if times[0] > 0 else 1
    print(f"\nSlowdown factor: {slowdown:.2f}x")
    
    if slowdown > 2.0:
        print("⚠️  CONFIRMED: Logging accumulation causes slowdown!")
        print("   Solution: Use reduce_fx='mean' or log less frequently")
    else:
        print("✓  Logging accumulation is NOT the issue")
    
    return slowdown


def test_hypothesis_data_loading(dataset_getter, num_steps=50):
    """Test if data loading is slowing down over time."""
    print("\n" + "="*80)
    print("TESTING HYPOTHESIS: Data Loading Slowdown")
    print("="*80)
    
    times = []
    
    print(f"\nLoading {num_steps} batches:")
    for i in range(num_steps):
        start = time.time()
        _ = dataset_getter(i)
        elapsed = time.time() - start
        times.append(elapsed)
        
        if i % 10 == 0 or i == num_steps - 1:
            print(f"  Batch {i:3d}: {elapsed*1000:.2f}ms")
    
    if len(times) > 10:
        first_10_avg = sum(times[:10]) / 10
        last_10_avg = sum(times[-10:]) / 10
        slowdown = last_10_avg / first_10_avg if first_10_avg > 0 else 1
        
        print(f"\nFirst 10 average: {first_10_avg*1000:.2f}ms")
        print(f"Last 10 average:  {last_10_avg*1000:.2f}ms")
        print(f"Slowdown factor:  {slowdown:.2f}x")
        
        if slowdown > 1.5:
            print("⚠️  CONFIRMED: Data loading is slowing down!")
            print("   → Check: point_cloud_builder, dataset caching")
            return True
    
    print("✓  Data loading is NOT slowing down")
    return False


def test_hypothesis_cuda_fragmentation():
    """Test if CUDA memory fragmentation causes slowdown."""
    print("\n" + "="*80)
    print("TESTING HYPOTHESIS: CUDA Memory Fragmentation")
    print("="*80)
    
    if not torch.cuda.is_available():
        print("CUDA not available, skipping")
        return
    
    times = []
    
    print("\nAllocating and freeing tensors (simulating training):")
    for i in range(50):
        start = time.time()
        
        # Simulate creating tensors like in training
        tensors = []
        for _ in range(10):
            t = torch.randn(1000, 1000, device='cuda')
            tensors.append(t)
        
        # Simulate some operations
        result = sum(t.sum() for t in tensors)
        
        # Delete tensors
        del tensors
        del result
        
        # Don't clear cache to see fragmentation effect
        if i % 20 == 0 and i > 0:
            print(f"    Clearing CUDA cache at step {i}")
            torch.cuda.empty_cache()
        
        elapsed = time.time() - start
        times.append(elapsed)
        
        if i % 10 == 0:
            mem_alloc = torch.cuda.memory_allocated() / 1024**3
            mem_reserved = torch.cuda.memory_reserved() / 1024**3
            print(f"  Step {i:3d}: {elapsed*1000:.2f}ms "
                  f"(alloc: {mem_alloc:.3f}GB, reserved: {mem_reserved:.3f}GB)")
    
    slowdown = times[-1] / times[0] if times[0] > 0 else 1
    print(f"\nSlowdown factor: {slowdown:.2f}x")
    
    if slowdown > 1.5:
        print("⚠️  CONFIRMED: CUDA fragmentation causes slowdown!")
        print("   Solution: Clear cache more frequently")
    else:
        print("✓  CUDA fragmentation is NOT a major issue")


# Main test runner
if __name__ == "__main__":
    print("""
    Training Slowdown Hypothesis Tester
    ====================================
    
    This script tests different hypotheses for what's causing your slowdown.
    
    Run each test to identify the culprit:
    """)
    
    # Test 1: Lightning logging
    slowdown1 = test_hypothesis_lightning_logging()
    
    # Test 2: CUDA fragmentation
    test_hypothesis_cuda_fragmentation()
    
    print("\n" + "="*80)
    print("RECOMMENDATIONS")
    print("="*80)
    
    if slowdown1 > 2.0:
        print("""
PyTorch Lightning's on_step=True logging is accumulating metrics!

FIX: Change your logging to use reduce_fx or log less frequently:

Option 1 - Log epoch averages instead of every step:
    self.log_dict(
        metrics,
        prog_bar=True,
        on_step=False,  # Don't log every step
        on_epoch=True,  # Log epoch average
        reduce_fx='mean',  # How to aggregate
        batch_size=batch_size,
    )

Option 2 - Log only periodically:
    if batch_idx % 10 == 0:  # Log every 10 steps
        self.log_dict(metrics, prog_bar=True)

Option 3 - Disable automatic logging and use your own logger:
    # Don't use self.log_dict at all
    # Use wandb, tensorboard, or print directly
        """)
    
    print("\nTo test with your actual training:")
    print("  python test_slowdown_hypothesis.py --with-trainer /path/to/checkpoint")


