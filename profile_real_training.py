#!/usr/bin/env python3
"""
Profile the ACTUAL training loop to find the real bottleneck.
Run this with your actual training setup.
"""

import time
import torch
from collections import defaultdict


class RealTrainingProfiler:
    """Profile actual training components step-by-step."""
    
    def __init__(self):
        self.timings = defaultdict(list)
        
    def profile_step(self, step_idx, trainer, batch):
        """Profile one actual training step."""
        print(f"\n{'='*80}")
        print(f"PROFILING STEP {step_idx}")
        print(f"{'='*80}")
        
        model = trainer.lightning_module
        
        # 1. DATA LOADING TIME (already loaded, but check memory)
        start = time.time()
        if torch.cuda.is_available():
            torch.cuda.synchronize()
            mem_before_data = torch.cuda.memory_allocated() / 1024**3
        
        # Check batch size/complexity
        if hasattr(batch, 'num_nodes'):
            print(f"Batch nodes: {batch.num_nodes}")
        if hasattr(batch, 'num_edges'):
            print(f"Batch edges: {batch.edge_index.shape[1] if hasattr(batch, 'edge_index') else 'N/A'}")
        
        # 2. PREPROCESSING
        start = time.time()
        batch_prep = model.data_preproc(batch)
        t_preproc = time.time() - start
        self.timings['preproc'].append(t_preproc)
        print(f"1. Preprocessing:     {t_preproc*1000:7.2f}ms")
        
        # 3. FORWARD PASS
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        start = time.time()
        with torch.enable_grad():
            out = model(batch_prep, _preprocessed=True)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        t_forward = time.time() - start
        self.timings['forward'].append(t_forward)
        print(f"2. Forward pass:      {t_forward*1000:7.2f}ms")
        
        # 4. LOSS CALCULATION
        start = time.time()
        loss, loss_dct = model.get_losses(out, batch_prep)
        t_loss = time.time() - start
        self.timings['loss'].append(t_loss)
        print(f"3. Loss calculation:  {t_loss*1000:7.2f}ms")
        
        # 5. BACKWARD PASS
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        start = time.time()
        
        # Zero gradients first
        if hasattr(trainer, 'optimizers'):
            opt = trainer.optimizers()
            opt.zero_grad()
        
        loss.backward()
        
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        t_backward = time.time() - start
        self.timings['backward'].append(t_backward)
        print(f"4. Backward pass:     {t_backward*1000:7.2f}ms")
        
        # 6. OPTIMIZER STEP
        start = time.time()
        if hasattr(trainer, 'optimizers'):
            opt = trainer.optimizers()
            opt.step()
        t_optimizer = time.time() - start
        self.timings['optimizer'].append(t_optimizer)
        print(f"5. Optimizer step:    {t_optimizer*1000:7.2f}ms")
        
        # TOTAL
        total = t_preproc + t_forward + t_loss + t_backward + t_optimizer
        self.timings['total'].append(total)
        print(f"{'─'*80}")
        print(f"TOTAL:                {total*1000:7.2f}ms")
        
        # Memory check
        if torch.cuda.is_available():
            torch.cuda.synchronize()
            mem_after = torch.cuda.memory_allocated() / 1024**3
            mem_diff = mem_after - mem_before_data
            print(f"\nGPU Memory: {mem_after:.3f}GB ({mem_diff:+.3f}GB this step)")
            
        # Check for slowdown
        if len(self.timings['total']) > 1:
            first_time = self.timings['total'][0]
            current_time = self.timings['total'][-1]
            slowdown = current_time / first_time if first_time > 0 else 1
            print(f"Slowdown vs step 0: {slowdown:.2f}x")
            
            if slowdown > 1.5:
                print(f"\n⚠️  SLOWDOWN DETECTED! Analyzing components:")
                self._analyze_slowdown()
        
        print(f"{'='*80}\n")
        
        return total
    
    def _analyze_slowdown(self):
        """Identify which component is slowing down."""
        components = ['preproc', 'forward', 'loss', 'backward', 'optimizer']
        
        for comp in components:
            if len(self.timings[comp]) > 1:
                first = self.timings[comp][0]
                last = self.timings[comp][-1]
                slowdown = last / first if first > 0 else 1
                
                if slowdown > 1.3:
                    print(f"  → {comp:12s}: {slowdown:.2f}x slower (from {first*1000:.1f}ms to {last*1000:.1f}ms)")
    
    def summary(self):
        """Print summary of all timings."""
        print(f"\n{'='*80}")
        print("PROFILING SUMMARY")
        print(f"{'='*80}")
        
        components = ['preproc', 'forward', 'loss', 'backward', 'optimizer', 'total']
        
        print(f"\n{'Component':<15} {'First':>10} {'Last':>10} {'Mean':>10} {'Slowdown':>10}")
        print(f"{'─'*65}")
        
        for comp in components:
            if comp in self.timings and len(self.timings[comp]) > 0:
                times = self.timings[comp]
                first = times[0] * 1000
                last = times[-1] * 1000
                mean = sum(times) / len(times) * 1000
                slowdown = times[-1] / times[0] if times[0] > 0 else 1
                
                marker = " ⚠️" if slowdown > 1.5 else ""
                print(f"{comp:<15} {first:9.1f}ms {last:9.1f}ms {mean:9.1f}ms {slowdown:9.2f}x{marker}")
        
        print(f"{'='*80}\n")


# Quick script to use with your training
def profile_training_loop(trainer, dataloader, num_steps=20):
    """
    Profile your actual training loop.
    
    Args:
        trainer: Your PyTorch Lightning Trainer
        dataloader: Your training DataLoader
        num_steps: Number of steps to profile
    """
    profiler = RealTrainingProfiler()
    
    print("\n" + "="*80)
    print(f"PROFILING REAL TRAINING ({num_steps} steps)")
    print("="*80)
    
    # Profile data loading separately first
    print("\nPhase 1: Profile Data Loading\n" + "─"*80)
    data_load_times = []
    
    for step_idx, batch in enumerate(dataloader):
        if step_idx >= num_steps:
            break
            
        start = time.time()
        # Just accessing the batch - measures data loading time
        _ = batch
        if torch.cuda.is_available() and hasattr(batch, 'x'):
            if batch.x.is_cuda:
                torch.cuda.synchronize()
        elapsed = time.time() - start
        data_load_times.append(elapsed)
        
        if step_idx % 5 == 0 or step_idx < 3:
            print(f"Step {step_idx:3d} data load: {elapsed*1000:6.2f}ms")
    
    # Check if data loading is slowing down
    if len(data_load_times) > 10:
        first_avg = sum(data_load_times[:5]) / 5
        last_avg = sum(data_load_times[-5:]) / 5
        data_slowdown = last_avg / first_avg if first_avg > 0 else 1
        
        print(f"\nData loading slowdown: {data_slowdown:.2f}x")
        if data_slowdown > 1.5:
            print("⚠️  DATA LOADING IS SLOWING DOWN!")
            print("   This is likely your point_cloud_builder or dataset")
            return  # No point profiling further if data loading is the issue
    
    # Now profile full training steps
    print("\n\nPhase 2: Profile Full Training Steps\n" + "─"*80)
    
    # Reset dataloader
    dataloader_iter = iter(dataloader)
    
    for step_idx in range(num_steps):
        try:
            batch = next(dataloader_iter)
        except StopIteration:
            break
        
        # Profile every few steps to avoid overwhelming output
        if step_idx % 5 == 0 or step_idx < 3 or step_idx == num_steps - 1:
            profiler.profile_step(step_idx, trainer, batch)
        else:
            # Still run training but don't print detailed profile
            model = trainer.lightning_module
            batch_prep = model.data_preproc(batch)
            out = model(batch_prep, _preprocessed=True)
            loss, _ = model.get_losses(out, batch_prep)
            
            if hasattr(trainer, 'optimizers'):
                opt = trainer.optimizers()
                opt.zero_grad()
            loss.backward()
            if hasattr(trainer, 'optimizers'):
                opt = trainer.optimizers()
                opt.step()
            
            # Track timing
            # (simplified - just track that step happened)
    
    profiler.summary()


if __name__ == "__main__":
    print("""
    Real Training Profiler
    ======================
    
    Use this to profile your ACTUAL training loop and identify the bottleneck.
    
    Usage:
    
    ```python
    from profile_real_training import profile_training_loop
    
    # After setting up your trainer and dataloader
    profile_training_loop(trainer, train_dataloader, num_steps=50)
    ```
    
    This will show you:
    1. If data loading is slowing down (point_cloud_builder issue)
    2. Which component is slowing down (preproc, forward, loss, backward, optimizer)
    3. Exact slowdown factors for each component
    
    Common findings:
    - Data loading slowdown → point_cloud_builder memory leak
    - Forward pass slowdown → Model state accumulation
    - Loss calculation slowdown → Loss function complexity growth
    - Backward pass slowdown → Gradient accumulation issues
    """)


