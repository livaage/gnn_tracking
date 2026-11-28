#!/usr/bin/env python3
"""
Diagnostic script to identify training slowdown causes.
Run this during training to monitor memory and timing.
"""

import time
import torch
import psutil
import os
import gc
from collections import deque
from pytorch_lightning.callbacks import Callback


class TrainingDiagnostics:
    """Monitor training performance and memory usage to identify slowdowns."""
    
    def __init__(self, window_size=10, log_interval=1):
        """
        Args:
            window_size: Number of steps to average for timing
            log_interval: Log every N steps
        """
        self.step_times = deque(maxlen=window_size)
        self.log_interval = log_interval
        self.start_time = None
        self.step_count = 0
        self.initial_throughput = None
        
        # Memory tracking
        self.gpu_memory_history = []
        self.cpu_memory_history = []
        
        # Timing tracking
        self.timing_history = []
        
    def start_step(self):
        """Call at the start of each training step."""
        self.start_time = time.time()
        
    def end_step(self):
        """Call at the end of each training step."""
        if self.start_time is None:
            return
            
        step_time = time.time() - self.start_time
        self.step_times.append(step_time)
        self.step_count += 1
        
        # Log diagnostics
        if self.step_count % self.log_interval == 0:
            self._log_diagnostics(step_time)
            
        self.start_time = None
    
    def _log_diagnostics(self, current_step_time):
        """Log current diagnostics."""
        avg_step_time = sum(self.step_times) / len(self.step_times)
        
        # Calculate throughput (samples/sec, assuming batch_size=1 for simplicity)
        current_throughput = 1.0 / avg_step_time if avg_step_time > 0 else 0
        
        if self.initial_throughput is None:
            self.initial_throughput = current_throughput
            
        # Calculate slowdown factor
        slowdown_factor = self.initial_throughput / current_throughput if current_throughput > 0 else float('inf')
        
        # Get memory usage
        gpu_allocated, gpu_reserved, cpu_mem = self._get_memory_usage()
        
        # Store history
        self.timing_history.append({
            'step': self.step_count,
            'step_time': current_step_time,
            'avg_time': avg_step_time,
            'throughput': current_throughput,
            'slowdown': slowdown_factor
        })
        self.gpu_memory_history.append(gpu_allocated)
        self.cpu_memory_history.append(cpu_mem)
        
        # Print diagnostics
        print(f"\n{'='*80}")
        print(f"STEP {self.step_count} DIAGNOSTICS")
        print(f"{'='*80}")
        print(f"  Current step time:    {current_step_time:.3f}s")
        print(f"  Average step time:    {avg_step_time:.3f}s (last {len(self.step_times)} steps)")
        print(f"  Current throughput:   {current_throughput:.2f} samples/sec")
        print(f"  Slowdown factor:      {slowdown_factor:.2f}x")
        
        if gpu_allocated is not None:
            print(f"  GPU memory allocated: {gpu_allocated:.2f} GB")
            print(f"  GPU memory reserved:  {gpu_reserved:.2f} GB")
            
            # Check for memory growth
            if len(self.gpu_memory_history) > 10:
                recent_avg = sum(self.gpu_memory_history[-10:]) / 10
                old_avg = sum(self.gpu_memory_history[:10]) / 10
                growth = recent_avg - old_avg
                if growth > 0.1:  # More than 100MB growth
                    print(f"  ⚠️  GPU MEMORY GROWING: +{growth:.2f} GB")
        
        print(f"  CPU memory:           {cpu_mem:.2f} GB")
        
        # Check for CPU memory growth
        if len(self.cpu_memory_history) > 10:
            recent_avg = sum(self.cpu_memory_history[-10:]) / 10
            old_avg = sum(self.cpu_memory_history[:10]) / 10
            growth = recent_avg - old_avg
            if growth > 0.1:  # More than 100MB growth
                print(f"  ⚠️  CPU MEMORY GROWING: +{growth:.2f} GB")
        
        # Warnings
        if slowdown_factor > 2.0:
            print(f"\n  ⚠️  WARNING: Training has slowed down by {slowdown_factor:.1f}x!")
            self._diagnose_slowdown()
        
        print(f"{'='*80}\n")
    
    def _get_memory_usage(self):
        """Get current memory usage."""
        # GPU memory
        gpu_allocated = None
        gpu_reserved = None
        if torch.cuda.is_available():
            gpu_allocated = torch.cuda.memory_allocated() / 1024**3
            gpu_reserved = torch.cuda.memory_reserved() / 1024**3
        
        # CPU memory
        process = psutil.Process(os.getpid())
        cpu_mem = process.memory_info().rss / 1024**3
        
        return gpu_allocated, gpu_reserved, cpu_mem
    
    def _diagnose_slowdown(self):
        """Attempt to diagnose the cause of slowdown."""
        print("\n  DIAGNOSTIC ANALYSIS:")
        
        # Check memory growth
        if len(self.gpu_memory_history) > 10:
            gpu_growth = self.gpu_memory_history[-1] - self.gpu_memory_history[0]
            if gpu_growth > 0.5:
                print(f"    - GPU memory has grown by {gpu_growth:.2f} GB")
                print(f"      → Likely cause: Memory leak or accumulation")
                print(f"      → Check: DataLoader workers, tensor accumulation, metric logging")
        
        if len(self.cpu_memory_history) > 10:
            cpu_growth = self.cpu_memory_history[-1] - self.cpu_memory_history[0]
            if cpu_growth > 0.5:
                print(f"    - CPU memory has grown by {cpu_growth:.2f} GB")
                print(f"      → Likely cause: Data loading or preprocessing accumulation")
                print(f"      → Check: point_cloud_builder, dataset caching")
        
        # Check if memory is stable but slow
        if len(self.gpu_memory_history) > 10:
            recent_gpu_std = torch.tensor(self.gpu_memory_history[-10:]).std().item() if self.gpu_memory_history[-1] is not None else 0
            if recent_gpu_std < 0.1 and self.timing_history[-1]['slowdown'] > 2.0:
                print(f"    - Memory is stable but throughput is degrading")
                print(f"      → Likely cause: GPU memory fragmentation")
                print(f"      → Try: More frequent torch.cuda.empty_cache()")
        
        print()
    
    def force_cleanup(self):
        """Force aggressive memory cleanup."""
        print("  Running aggressive memory cleanup...")
        
        # Clear Python garbage
        collected = gc.collect()
        print(f"    - Python GC collected {collected} objects")
        
        # Clear CUDA cache
        if torch.cuda.is_available():
            before = torch.cuda.memory_allocated() / 1024**3
            torch.cuda.empty_cache()
            torch.cuda.synchronize()
            after = torch.cuda.memory_allocated() / 1024**3
            freed = before - after
            print(f"    - Freed {freed:.2f} GB from CUDA cache")
    
    def summarize(self):
        """Print final summary."""
        if not self.timing_history:
            return
            
        print(f"\n{'='*80}")
        print(f"TRAINING DIAGNOSTICS SUMMARY")
        print(f"{'='*80}")
        print(f"  Total steps:          {self.step_count}")
        print(f"  Initial throughput:   {self.initial_throughput:.2f} samples/sec")
        print(f"  Final throughput:     {self.timing_history[-1]['throughput']:.2f} samples/sec")
        print(f"  Final slowdown:       {self.timing_history[-1]['slowdown']:.2f}x")
        
        if self.gpu_memory_history and self.gpu_memory_history[0] is not None:
            gpu_growth = self.gpu_memory_history[-1] - self.gpu_memory_history[0]
            print(f"  GPU memory growth:    {gpu_growth:+.2f} GB")
        
        cpu_growth = self.cpu_memory_history[-1] - self.cpu_memory_history[0]
        print(f"  CPU memory growth:    {cpu_growth:+.2f} GB")
        print(f"{'='*80}\n")


# Example usage in PyTorch Lightning callback
class DiagnosticCallback(Callback):
    """PyTorch Lightning callback to monitor training."""
    
    def __init__(self, log_interval=1):
        super().__init__()
        self.diagnostics = TrainingDiagnostics(window_size=10, log_interval=log_interval)
    
    def on_train_batch_start(self, trainer, pl_module, batch, batch_idx):
        self.diagnostics.start_step()
    
    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
        self.diagnostics.end_step()
        
        # Force cleanup every 50 steps
        if batch_idx % 50 == 0:
            self.diagnostics.force_cleanup()
    
    def on_train_end(self, trainer, pl_module):
        self.diagnostics.summarize()


# Standalone usage example
if __name__ == "__main__":
    print("""
    Training Slowdown Diagnostic Tool
    ==================================
    
    To use this diagnostic tool:
    
    1. As a PyTorch Lightning Callback:
       ```python
       from diagnose_slowdown import DiagnosticCallback
       
       trainer = Trainer(
           callbacks=[DiagnosticCallback(log_interval=10)]
       )
       ```
    
    2. Manual instrumentation:
       ```python
       from diagnose_slowdown import TrainingDiagnostics
       
       diagnostics = TrainingDiagnostics(log_interval=10)
       
       for batch_idx, batch in enumerate(dataloader):
           diagnostics.start_step()
           
           # Your training code here
           loss = model(batch)
           loss.backward()
           optimizer.step()
           
           diagnostics.end_step()
       
       diagnostics.summarize()
       ```
    
    This will help identify:
    - Memory leaks (growing GPU/CPU memory)
    - Memory fragmentation (stable memory but degrading performance)
    - Progressive slowdowns
    """)


