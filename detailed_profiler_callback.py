#!/usr/bin/env python3
"""
Detailed profiler that breaks down each training step component.
"""

import time
import torch
from pytorch_lightning.callbacks import Callback
from collections import defaultdict


class DetailedProfilingCallback(Callback):
    """Profile each component of training step to find bottleneck."""
    
    def __init__(self, log_interval=10):
        super().__init__()
        self.log_interval = log_interval
        self.timings = defaultdict(list)
        self.step_count = 0
        
    def on_train_batch_start(self, trainer, pl_module, batch, batch_idx):
        if batch_idx % self.log_interval == 0:
            self.current_batch_idx = batch_idx
            self.start_time = time.time()
            if torch.cuda.is_available():
                torch.cuda.synchronize()
    
    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
        if batch_idx % self.log_interval == 0:
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            
            total_time = time.time() - self.start_time
            self.timings['total'].append(total_time)
            self.step_count += 1
            
            # Print detailed breakdown
            if len(self.timings['total']) > 1:
                print(f"\n{'='*80}")
                print(f"DETAILED PROFILE - Step {batch_idx}")
                print(f"{'='*80}")
                
                # Show timing
                first_time = self.timings['total'][0]
                current_time = self.timings['total'][-1]
                slowdown = current_time / first_time if first_time > 0 else 1
                
                print(f"Total step time: {current_time:.3f}s (first was {first_time:.3f}s)")
                print(f"Slowdown:        {slowdown:.2f}x")
                
                # Memory info
                if torch.cuda.is_available():
                    mem_alloc = torch.cuda.memory_allocated() / 1024**3
                    mem_reserved = torch.cuda.memory_reserved() / 1024**3
                    print(f"GPU Memory:      {mem_alloc:.2f}GB allocated, {mem_reserved:.2f}GB reserved")
                
                # Diagnosis
                if slowdown > 1.5:
                    print(f"\n⚠️  SLOWDOWN DETECTED!")
                    print(f"\nPossible causes:")
                    if mem_reserved > 10 and mem_alloc < 1:
                        print("  - GPU memory fragmentation (high reserved, low allocated)")
                        print("    → Try torch.cuda.empty_cache() more frequently")
                    print("  - Accumulating computation graphs")
                    print("    → Check if tensors are properly detached")
                    print("  - Inefficient operations getting slower")
                    print("    → Use PyTorch profiler to see which operations")
                
                print(f"{'='*80}\n")


class ComponentTimingCallback(Callback):
    """
    Time individual components by monkey-patching the training step.
    This is more invasive but gives exact timings.
    """
    
    def __init__(self, log_interval=10):
        super().__init__()
        self.log_interval = log_interval
        self.component_times = defaultdict(lambda: defaultdict(list))
        
    def on_train_start(self, trainer, pl_module):
        """Wrap the training_step to add timing."""
        original_training_step = pl_module.training_step
        
        def timed_training_step(batch, batch_idx):
            if batch_idx % self.log_interval == 0:
                timings = {}
                
                # Time preprocessing
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                start = time.time()
                batch_prep = pl_module.data_preproc(batch)
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                timings['preproc'] = time.time() - start
                
                # Time forward pass
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                start = time.time()
                out = pl_module(batch_prep, _preprocessed=True)
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                timings['forward'] = time.time() - start
                
                # Time loss calculation
                start = time.time()
                loss, loss_dct = pl_module.get_losses(out, batch_prep)
                timings['loss'] = time.time() - start
                
                # Store timings
                for component, t in timings.items():
                    self.component_times[component]['times'].append(t)
                    self.component_times[component]['step'].append(batch_idx)
                
                # Print analysis
                self._print_analysis(batch_idx)
                
                # Continue with normal logging
                loss_dct_clean = {k: float(v) if isinstance(v, torch.Tensor) else v
                                  for k, v in loss_dct.items()}
                from gnn_tracking.utils.dictionaries import add_key_suffix
                pl_module.log_dict(
                    add_key_suffix(loss_dct_clean, "_train"),
                    prog_bar=True,
                    on_step=True,
                    batch_size=trainer.train_dataloader.batch_size,
                )
                
                del out, loss_dct
                return loss
            else:
                # Normal execution without timing
                return original_training_step(batch, batch_idx)
        
        pl_module.training_step = timed_training_step
    
    def _print_analysis(self, batch_idx):
        """Print component timing analysis."""
        if all(len(v['times']) < 2 for v in self.component_times.values()):
            return
        
        print(f"\n{'='*80}")
        print(f"COMPONENT TIMING - Step {batch_idx}")
        print(f"{'='*80}")
        print(f"{'Component':<15} {'First':>10} {'Current':>10} {'Slowdown':>10}")
        print(f"{'-'*50}")
        
        for component in ['preproc', 'forward', 'loss']:
            if component in self.component_times:
                times = self.component_times[component]['times']
                if len(times) >= 2:
                    first = times[0]
                    current = times[-1]
                    slowdown = current / first if first > 0 else 1
                    
                    marker = " ⚠️" if slowdown > 1.5 else ""
                    print(f"{component:<15} {first*1000:9.1f}ms {current*1000:9.1f}ms {slowdown:9.2f}x{marker}")
        
        print(f"{'='*80}\n")

