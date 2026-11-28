#!/usr/bin/env python3
"""
Quick script to profile individual training step components.
This will help identify which specific part is slowing down.
"""

import time
import torch
import gc
from contextlib import contextmanager


@contextmanager
def timer(name):
    """Context manager to time code blocks."""
    start = time.time()
    yield
    elapsed = time.time() - start
    print(f"  {name:.<40} {elapsed:.4f}s")


class DetailedTrainingProfiler:
    """Profile each component of the training step."""
    
    def __init__(self):
        self.timings = {}
        self.step_count = 0
        
    def profile_training_step(self, module, batch, batch_idx):
        """Profile a single training step in detail."""
        print(f"\n{'='*80}")
        print(f"DETAILED PROFILE - Step {batch_idx}")
        print(f"{'='*80}")
        
        total_start = time.time()
        
        # Memory before
        if torch.cuda.is_available():
            torch.cuda.synchronize()
            mem_before = torch.cuda.memory_allocated() / 1024**3
            print(f"GPU Memory at start: {mem_before:.3f} GB")
        
        # Profile data preprocessing
        with timer("1. Data preprocessing"):
            batch_preprocessed = module.data_preproc(batch)
        
        # Profile forward pass
        with timer("2. Forward pass"):
            out = module(batch_preprocessed, _preprocessed=True)
        
        # Profile loss calculation
        with timer("3. Loss calculation"):
            loss, loss_dct = module.get_losses(out, batch_preprocessed)
        
        # Profile backward pass
        with timer("4. Backward pass"):
            if hasattr(module, 'manual_backward'):
                module.manual_backward(loss)
            else:
                loss.backward()
        
        # Profile optimizer step
        with timer("5. Optimizer step"):
            if hasattr(module, 'optimizers'):
                opt = module.optimizers()
                opt.step()
                opt.zero_grad()
        
        # Profile logging
        with timer("6. Logging"):
            # Simulate what happens in training_step
            loss_dct_clean = {k: float(v) if isinstance(v, torch.Tensor) else v
                              for k, v in loss_dct.items()}
        
        # Memory after
        if torch.cuda.is_available():
            torch.cuda.synchronize()
            mem_after = torch.cuda.memory_allocated() / 1024**3
            mem_diff = mem_after - mem_before
            print(f"\nGPU Memory at end:   {mem_after:.3f} GB ({mem_diff:+.3f} GB)")
            
            # Check for memory leaks
            if mem_diff > 0.01:  # More than 10MB growth
                print(f"⚠️  WARNING: Step leaked {mem_diff*1024:.1f} MB!")
        
        total_time = time.time() - total_start
        print(f"\nTotal step time:     {total_time:.4f}s")
        print(f"{'='*80}\n")
        
        return total_time


# Quick test to identify if it's DataLoader or training
def profile_dataloader_vs_training(trainer, num_steps=10):
    """Profile DataLoader separately from training."""
    print("\n" + "="*80)
    print("PROFILING DATA LOADING vs TRAINING")
    print("="*80)
    
    dataloader = trainer.train_dataloader
    model = trainer.lightning_module
    
    # Profile just data loading
    print("\n1. PROFILING DATA LOADING ONLY:")
    data_load_times = []
    for i, batch in enumerate(dataloader):
        if i >= num_steps:
            break
        start = time.time()
        _ = batch  # Just access the batch
        elapsed = time.time() - start
        data_load_times.append(elapsed)
        print(f"  Step {i}: {elapsed:.4f}s")
    
    avg_load = sum(data_load_times) / len(data_load_times)
    first_vs_last = data_load_times[-1] / data_load_times[0] if data_load_times[0] > 0 else 1
    
    print(f"\n  Average load time: {avg_load:.4f}s")
    print(f"  First vs Last:     {first_vs_last:.2f}x")
    
    if first_vs_last > 1.5:
        print(f"  ⚠️  DATA LOADING IS SLOWING DOWN!")
        print(f"  → Check: point_cloud_builder, dataset caching, worker processes")
    
    return data_load_times


def analyze_model_buffers(model):
    """Check if model has growing buffers."""
    print("\n" + "="*80)
    print("ANALYZING MODEL BUFFERS")
    print("="*80)
    
    total_params = 0
    total_buffers = 0
    
    for name, param in model.named_parameters():
        total_params += param.numel()
    
    for name, buffer in model.named_buffers():
        size = buffer.numel()
        total_buffers += size
        if size > 1000:  # Print large buffers
            print(f"  {name}: {size:,} elements ({buffer.element_size() * size / 1024**2:.2f} MB)")
    
    print(f"\nTotal parameters: {total_params:,}")
    print(f"Total buffers:    {total_buffers:,}")
    
    if total_buffers > total_params * 0.1:
        print(f"⚠️  WARNING: Buffers are unusually large!")


def check_gradient_accumulation(model):
    """Check if gradients are being properly zeroed."""
    print("\n" + "="*80)
    print("CHECKING GRADIENT ACCUMULATION")
    print("="*80)
    
    has_grad = 0
    total = 0
    
    for name, param in model.named_parameters():
        total += 1
        if param.grad is not None:
            has_grad += 1
            if param.grad.abs().max() > 0:
                print(f"  {name}: grad exists (max={param.grad.abs().max():.6f})")
    
    if has_grad > 0:
        print(f"\n⚠️  WARNING: {has_grad}/{total} parameters still have gradients!")
        print(f"  → Gradients may not be properly zeroed")


# Usage example
if __name__ == "__main__":
    print("""
    Detailed Training Profiler
    ==========================
    
    This will help identify which specific component is causing the slowdown.
    
    Usage in your training script:
    
    ```python
    from debug_training_step import DetailedTrainingProfiler
    
    profiler = DetailedTrainingProfiler()
    
    # In your training loop:
    for batch_idx, batch in enumerate(train_dataloader):
        if batch_idx % 10 == 0:  # Profile every 10 steps
            profiler.profile_training_step(model, batch, batch_idx)
        else:
            # Normal training
            ...
    ```
    
    Or use the quick trainer profiler:
    
    ```python
    from debug_training_step import profile_dataloader_vs_training
    
    # After creating trainer
    profile_dataloader_vs_training(trainer, num_steps=20)
    ```
    """)


