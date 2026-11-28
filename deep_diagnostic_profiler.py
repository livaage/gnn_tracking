#!/usr/bin/env python3
"""
Deep diagnostic to find what's accumulating and causing slowdown.
"""

import torch
import gc
import time
import psutil
import os
from pytorch_lightning import Callback


class DeepDiagnosticCallback(Callback):
    """Comprehensive profiling to find the accumulation source."""
    
    def __init__(self, log_every_n_steps=10):
        super().__init__()
        self.log_every_n_steps = log_every_n_steps
        self.step_times = []
        self.initial_state = None
        self.process = psutil.Process(os.getpid())
        
    def on_train_start(self, trainer, pl_module):
        """Capture initial state."""
        self.initial_state = self._get_state_snapshot()
        print("\n" + "="*80)
        print("DEEP DIAGNOSTIC STARTED")
        print("="*80)
        
    def on_train_batch_start(self, trainer, pl_module, batch, batch_idx):
        """Mark start of batch."""
        if batch_idx % self.log_every_n_steps == 0:
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            self.batch_start_time = time.perf_counter()
            
    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
        """Comprehensive diagnostics after each batch."""
        if batch_idx % self.log_every_n_steps != 0:
            return
            
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        batch_time = (time.perf_counter() - self.batch_start_time) * 1000
        self.step_times.append(batch_time)
        
        print(f"\n{'='*80}")
        print(f"DEEP DIAGNOSTIC - Step {batch_idx}")
        print(f"{'='*80}")
        
        # 1. Timing analysis
        print(f"\n📊 TIMING:")
        print(f"  Current batch time: {batch_time:.1f}ms")
        if len(self.step_times) > 1:
            first_time = self.step_times[0]
            slowdown = batch_time / first_time
            print(f"  Slowdown vs step 0: {slowdown:.2f}x ({batch_time:.1f}ms vs {first_time:.1f}ms)")
            
        # 2. CUDA memory analysis
        if torch.cuda.is_available():
            self._print_cuda_memory()
            
        # 3. Python object count
        self._print_python_objects()
        
        # 4. PyTorch internal state
        self._print_pytorch_state()
        
        # 5. Process memory
        self._print_process_memory()
        
        # 6. Gradient/autograd state
        self._print_autograd_state(pl_module)
        
        print(f"{'='*80}\n")
        
    def _get_state_snapshot(self):
        """Capture current state for comparison."""
        state = {
            'cuda_allocated': torch.cuda.memory_allocated() if torch.cuda.is_available() else 0,
            'cuda_reserved': torch.cuda.memory_reserved() if torch.cuda.is_available() else 0,
            'python_objects': len(gc.get_objects()),
            'process_memory_mb': self.process.memory_info().rss / 1024 / 1024,
        }
        return state
        
    def _print_cuda_memory(self):
        """Detailed CUDA memory analysis."""
        print(f"\n💾 CUDA MEMORY:")
        allocated = torch.cuda.memory_allocated() / 1024**3
        reserved = torch.cuda.memory_reserved() / 1024**3
        free, total = torch.cuda.mem_get_info()
        free_gb = free / 1024**3
        total_gb = total / 1024**3
        
        print(f"  Allocated: {allocated:.2f} GB")
        print(f"  Reserved:  {reserved:.2f} GB")
        print(f"  Free:      {free_gb:.2f} GB / {total_gb:.2f} GB")
        
        if self.initial_state:
            allocated_growth = allocated - (self.initial_state['cuda_allocated'] / 1024**3)
            reserved_growth = reserved - (self.initial_state['cuda_reserved'] / 1024**3)
            print(f"  Growth since start:")
            print(f"    Allocated: +{allocated_growth:.2f} GB")
            print(f"    Reserved:  +{reserved_growth:.2f} GB")
            
        # Memory fragmentation
        fragmentation = (reserved - allocated) / reserved * 100 if reserved > 0 else 0
        print(f"  Fragmentation: {fragmentation:.1f}% ({reserved-allocated:.2f} GB wasted)")
        
        # Get memory summary
        print(f"\n  Top 5 allocations:")
        try:
            snapshot = torch.cuda.memory_snapshot()
            if snapshot:
                allocations = {}
                for entry in snapshot:
                    if entry.get('state') == 'active_allocated':
                        size_mb = entry.get('size', 0) / 1024**2
                        addr = entry.get('address', 'unknown')
                        allocations[addr] = size_mb
                
                for i, (addr, size_mb) in enumerate(sorted(allocations.items(), key=lambda x: -x[1])[:5]):
                    print(f"    {i+1}. {size_mb:.1f} MB")
        except Exception as e:
            print(f"    (Could not get snapshot: {e})")
            
    def _print_python_objects(self):
        """Track Python object growth."""
        print(f"\n🐍 PYTHON OBJECTS:")
        current_objects = len(gc.get_objects())
        print(f"  Total objects: {current_objects:,}")
        
        if self.initial_state:
            growth = current_objects - self.initial_state['python_objects']
            print(f"  Growth since start: +{growth:,} objects")
            
        # Count by type
        type_counts = {}
        for obj in gc.get_objects():
            t = type(obj).__name__
            type_counts[t] = type_counts.get(t, 0) + 1
            
        print(f"\n  Top 10 object types:")
        for i, (obj_type, count) in enumerate(sorted(type_counts.items(), key=lambda x: -x[1])[:10]):
            print(f"    {i+1}. {obj_type}: {count:,}")
            
    def _print_pytorch_state(self):
        """Check PyTorch internal state."""
        print(f"\n⚡ PYTORCH STATE:")
        
        # Tensor count
        tensor_count = sum(1 for obj in gc.get_objects() if torch.is_tensor(obj))
        print(f"  Live tensors: {tensor_count:,}")
        
        # Gradient tracking
        tensors_with_grad = sum(1 for obj in gc.get_objects() 
                                if torch.is_tensor(obj) and obj.requires_grad)
        print(f"  Tensors tracking gradients: {tensors_with_grad:,}")
        
        # Autograd graph depth
        try:
            grad_fn_count = sum(1 for obj in gc.get_objects() 
                               if hasattr(obj, '__class__') and 'AccumulateGrad' in str(obj.__class__))
            print(f"  AccumulateGrad nodes: {grad_fn_count:,}")
        except:
            pass
            
        # CUDA operations
        if torch.cuda.is_available():
            device_count = torch.cuda.device_count()
            print(f"  CUDA devices: {device_count}")
            
            # Check for cached graphs
            try:
                print(f"  CUDA caching allocator blocks: {torch.cuda.memory_stats().get('num_alloc_retries', 'N/A')}")
            except:
                pass
                
    def _print_process_memory(self):
        """System memory usage."""
        print(f"\n🖥️  PROCESS MEMORY:")
        mem_info = self.process.memory_info()
        rss_mb = mem_info.rss / 1024 / 1024
        vms_mb = mem_info.vms / 1024 / 1024
        
        print(f"  RSS: {rss_mb:.1f} MB")
        print(f"  VMS: {vms_mb:.1f} MB")
        
        if self.initial_state:
            growth_mb = rss_mb - self.initial_state['process_memory_mb']
            print(f"  Growth since start: +{growth_mb:.1f} MB")
            
    def _print_autograd_state(self, pl_module):
        """Check autograd/gradient state."""
        print(f"\n🔄 AUTOGRAD STATE:")
        
        # Check if any parameters have accumulated gradients
        params_with_grad = 0
        total_grad_norm = 0.0
        
        for name, param in pl_module.named_parameters():
            if param.grad is not None:
                params_with_grad += 1
                total_grad_norm += param.grad.norm().item()
                
        print(f"  Parameters with gradients: {params_with_grad}")
        if params_with_grad > 0:
            print(f"  Total gradient norm: {total_grad_norm:.2f}")
            print(f"  ⚠️  WARNING: Gradients not cleared! This could cause accumulation.")
            
        # Check grad_fn references
        try:
            params_with_grad_fn = sum(1 for p in pl_module.parameters() 
                                     if p.grad_fn is not None)
            print(f"  Parameters with grad_fn: {params_with_grad_fn}")
        except:
            pass


def analyze_slowdown_pattern(log_file='deep_diagnostic.log'):
    """
    Analyze the diagnostic log to find correlations.
    Run this after training completes.
    """
    print("\n" + "="*80)
    print("SLOWDOWN PATTERN ANALYSIS")
    print("="*80)
    
    # This would parse the log file and look for correlations
    # between slowdown and various metrics
    
    print("\nLooking for correlations between:")
    print("  - Slowdown factor")
    print("  - CUDA memory growth")
    print("  - Python object count")
    print("  - Tensor count")
    print("  - Gradient state")
    print("\nThis will tell us what's actually causing the slowdown!")


if __name__ == "__main__":
    print("Add this callback to your trainer:")
    print("""
from deep_diagnostic_profiler import DeepDiagnosticCallback

trainer = Trainer(
    callbacks=[
        DeepDiagnosticCallback(log_every_n_steps=10),
        # ... your other callbacks
    ]
)
""")





