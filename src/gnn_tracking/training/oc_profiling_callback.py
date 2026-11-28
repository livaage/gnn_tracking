"""
Callback to profile OC training including backward and optimizer steps.
"""

import time
import torch
from pytorch_lightning.callbacks import Callback


class OCProfilingCallback(Callback):
    """Profile complete training step including backward and optimizer."""
    
    def __init__(self, log_interval=10):
        super().__init__()
        self.log_interval = log_interval
        self.step_times = {}
        
    def on_train_batch_start(self, trainer, pl_module, batch, batch_idx):
        if batch_idx % self.log_interval == 0:
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            self.step_times[batch_idx] = {'start': time.perf_counter()}
    
    def on_after_backward(self, trainer, pl_module):
        batch_idx = trainer.global_step
        if batch_idx in self.step_times:
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            self.step_times[batch_idx]['after_backward'] = time.perf_counter()
    
    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
        if batch_idx in self.step_times:
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            end_time = time.perf_counter()
            
            times = self.step_times[batch_idx]
            start = times['start']
            after_bwd = times.get('after_backward', end_time)
            
            # Calculate component times
            # Forward pass was already printed by the training_step
            # Now we can calculate backward and optimizer times
            forward_time = times.get('forward_total', 0)  # From training_step if available
            backward_time = (after_bwd - start - forward_time/1000) * 1000
            optimizer_time = (end_time - after_bwd) * 1000
            total_time = (end_time - start) * 1000
            
            print(f"\n[COMPLETE STEP TIMING] Step {batch_idx}:")
            print(f"  Forward (from training_step): ~{forward_time:.1f}ms")
            print(f"  Backward pass:                 {backward_time:8.1f}ms ({backward_time/total_time*100:5.1f}%)")
            print(f"  Optimizer step:                {optimizer_time:8.1f}ms ({optimizer_time/total_time*100:5.1f}%)")
            print(f"  ═══════════════════════════════════════════")
            print(f"  TOTAL STEP TIME:               {total_time:8.1f}ms")
            print(f"  Expected throughput:           {1000/total_time:.2f} it/s")
            
            if total_time > 5000:  # More than 5 seconds
                print(f"\n  ⚠️  EXTREMELY SLOW STEP!")
                if backward_time > total_time * 0.5:
                    print(f"     → Backward pass is the bottleneck ({backward_time/1000:.1f}s)")
                if optimizer_time > total_time * 0.3:
                    print(f"     → Optimizer step is slow ({optimizer_time/1000:.1f}s)")
            
            # Cleanup
            del self.step_times[batch_idx]










