#!/usr/bin/env python3
"""
Test if GPU memory fragmentation is causing slowdown.
"""

import torch
import time


def test_fragmentation():
    """Test if memory fragmentation affects performance."""
    if not torch.cuda.is_available():
        print("CUDA not available")
        return
    
    print("="*80)
    print("GPU MEMORY FRAGMENTATION TEST")
    print("="*80)
    
    # Clear everything first
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    
    print("\n1. Testing with clean memory...")
    times_clean = []
    for i in range(20):
        start = time.time()
        x = torch.randn(10000, 10000, device='cuda')
        torch.cuda.synchronize()
        elapsed = time.time() - start
        times_clean.append(elapsed)
        del x
        if i == 0:
            print(f"   First allocation: {elapsed*1000:.2f}ms")
    
    avg_clean = sum(times_clean) / len(times_clean)
    print(f"   Average: {avg_clean*1000:.2f}ms")
    
    # Now fragment memory
    print("\n2. Fragmenting memory...")
    fragments = []
    for i in range(100):
        fragments.append(torch.randn(1000, 1000, device='cuda'))
    
    # Delete every other fragment to create holes
    for i in range(0, len(fragments), 2):
        del fragments[i]
    
    print(f"   Reserved: {torch.cuda.memory_reserved()/1024**3:.2f}GB")
    print(f"   Allocated: {torch.cuda.memory_allocated()/1024**3:.2f}GB")
    print(f"   Fragmentation: {(torch.cuda.memory_reserved() - torch.cuda.memory_allocated())/1024**3:.2f}GB wasted")
    
    print("\n3. Testing with fragmented memory...")
    times_fragmented = []
    for i in range(20):
        start = time.time()
        x = torch.randn(10000, 10000, device='cuda')
        torch.cuda.synchronize()
        elapsed = time.time() - start
        times_fragmented.append(elapsed)
        del x
        if i == 0:
            print(f"   First allocation: {elapsed*1000:.2f}ms")
    
    avg_fragmented = sum(times_fragmented) / len(times_fragmented)
    print(f"   Average: {avg_fragmented*1000:.2f}ms")
    
    # Analysis
    slowdown = avg_fragmented / avg_clean
    print(f"\n{'='*80}")
    print("RESULTS")
    print(f"{'='*80}")
    print(f"Clean memory:       {avg_clean*1000:.2f}ms")
    print(f"Fragmented memory:  {avg_fragmented*1000:.2f}ms")
    print(f"Slowdown factor:    {slowdown:.2f}x")
    
    if slowdown > 1.3:
        print("\n🔴 FRAGMENTATION CAUSES SLOWDOWN!")
        print("\nSOLUTION: Call torch.cuda.empty_cache() every step")
    else:
        print("\n✓ Fragmentation doesn't significantly affect performance")
    
    # Cleanup
    del fragments
    torch.cuda.empty_cache()


if __name__ == "__main__":
    test_fragmentation()

