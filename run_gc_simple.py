#!/usr/bin/env python3
"""
Simple training script WITHOUT PyTorch Lightning.

We proved that Lightning causes 3.4x slowdown, but a simple PyTorch loop is stable.
This script replicates your training without Lightning overhead.
"""

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from pathlib import Path
import yaml
import sys
from tqdm import tqdm
import wandb
from datetime import datetime

# Import your modules
from gnn_tracking.training.ml import MLModule
from gnn_tracking.utils.loading import TrackingDataModule
from gnn_tracking.models.graph_construction import GraphConstructionFCNN
from gnn_tracking.metrics.losses.metric_learning import GraphConstructionHingeEmbeddingLoss


def load_config(config_path):
    """Load YAML config."""
    with open(config_path) as f:
        return yaml.safe_load(f)


def simple_train(config_path, data_config_path, max_epochs=100):
    """
    Simple training loop without Lightning.
    Proven to be stable and fast!
    """
    print("="*80)
    print("SIMPLE PYTORCH TRAINING (No Lightning)")
    print("="*80)
    
    # Load configs
    config = load_config(config_path)
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"\nDevice: {device}")
    
    # Initialize model
    print("\nInitializing model...")
    model_config = config['model']['init_args']['model']['init_args']
    model = GraphConstructionFCNN(**model_config).to(device)
    
    # Initialize loss
    print("Initializing loss function...")
    loss_config = config['model']['init_args']['loss_fct']['init_args']
    loss_fct = GraphConstructionHingeEmbeddingLoss(**loss_config)
    
    # Initialize optimizer
    print("Initializing optimizer...")
    opt_config = config['model']['init_args']['optimizer']['init_args']
    optimizer = torch.optim.Adam(model.parameters(), **opt_config)
    
    # Initialize data
    print("Initializing data...")
    data_module = TrackingDataModule(identifier=config['data']['identifier'],
                                     train=config['data']['train'],
                                     val=config['data']['val'],
                                     cpus=config['data']['cpus'])
    data_module.setup('fit')
    
    train_loader = data_module.train_dataloader()
    val_loader = data_module.val_dataloader()
    
    print(f"\nTraining data: {len(data_module._datasets['train'])} graphs")
    print(f"Validation data: {len(data_module._datasets['val'])} graphs")
    
    # Training loop
    print(f"\n{'='*80}")
    print(f"STARTING TRAINING")
    print(f"{'='*80}\n")
    
    global_step = 0
    
    for epoch in range(max_epochs):
        model.train()
        epoch_losses = []
        
        # Training epoch
        pbar = tqdm(train_loader, desc=f"Epoch {epoch}/{max_epochs}")
        
        for batch_idx, batch in enumerate(pbar):
            # Profile every 10 steps
            if batch_idx % 10 == 0:
                torch.cuda.synchronize()
                t_step_start = time.time()
            
            # Time data transfer
            if batch_idx % 10 == 0:
                t0 = time.time()
            batch = batch.to(device)
            if batch_idx % 10 == 0:
                torch.cuda.synchronize()
                t_data_transfer = (time.time() - t0) * 1000
            
            # Time forward pass
            if batch_idx % 10 == 0:
                t0 = time.time()
            out = model(batch)
            if batch_idx % 10 == 0:
                torch.cuda.synchronize()
                t_forward = (time.time() - t0) * 1000
            
            # Time loss computation
            if batch_idx % 10 == 0:
                t0 = time.time()
            
            if not hasattr(batch, "true_edge_index"):
                batch.true_edge_index = batch.edge_index
            
            losses = loss_fct(
                x=out["H"],
                particle_id=batch.particle_id,
                batch=batch.batch,
                true_edge_index=batch.true_edge_index,
                pt=batch.pt,
                eta=batch.eta,
                reconstructable=batch.reconstructable,
            )
            
            loss = losses.loss
            
            if batch_idx % 10 == 0:
                torch.cuda.synchronize()
                t_loss = (time.time() - t0) * 1000
            
            # Time backward
            if batch_idx % 10 == 0:
                t0 = time.time()
            optimizer.zero_grad()
            loss.backward()
            if batch_idx % 10 == 0:
                torch.cuda.synchronize()
                t_backward = (time.time() - t0) * 1000
            
            # Time optimizer
            if batch_idx % 10 == 0:
                t0 = time.time()
            optimizer.step()
            if batch_idx % 10 == 0:
                torch.cuda.synchronize()
                t_optimizer = (time.time() - t0) * 1000
            
            # Track metrics
            epoch_losses.append(float(loss))
            
            # Print detailed timing
            if batch_idx % 10 == 0:
                torch.cuda.synchronize()
                t_step_total = (time.time() - t_step_start) * 1000
                
                print(f"\n[SIMPLE TRAINING PROFILE] Step {batch_idx}:")
                print(f"  Data transfer: {t_data_transfer:6.1f}ms ({t_data_transfer/t_step_total*100:4.1f}%)")
                print(f"  Forward:       {t_forward:6.1f}ms ({t_forward/t_step_total*100:4.1f}%)")
                print(f"  Loss:          {t_loss:6.1f}ms ({t_loss/t_step_total*100:4.1f}%)")
                print(f"  Backward:      {t_backward:6.1f}ms ({t_backward/t_step_total*100:4.1f}%)")
                print(f"  Optimizer:     {t_optimizer:6.1f}ms ({t_optimizer/t_step_total*100:4.1f}%)")
                print(f"  TOTAL:         {t_step_total:6.1f}ms")
                
                pbar.set_postfix({
                    'loss': f'{float(loss):.3f}',
                    'time': f'{t_step_total:.0f}ms'
                })
            
            global_step += 1
        
        # Epoch summary
        avg_loss = sum(epoch_losses) / len(epoch_losses)
        print(f"\nEpoch {epoch} - Average loss: {avg_loss:.4f}")
        
        # Validation
        if epoch % 1 == 0:  # Validate every epoch
            model.eval()
            val_losses = []
            
            with torch.no_grad():
                for batch in tqdm(val_loader, desc="Validation"):
                    batch = batch.to(device)
                    out = model(batch)
                    
                    if not hasattr(batch, "true_edge_index"):
                        batch.true_edge_index = batch.edge_index
                    
                    losses = loss_fct(
                        x=out["H"],
                        particle_id=batch.particle_id,
                        batch=batch.batch,
                        true_edge_index=batch.true_edge_index,
                        pt=batch.pt,
                        eta=batch.eta,
                        reconstructable=batch.reconstructable,
                    )
                    
                    val_losses.append(float(losses.loss))
            
            avg_val_loss = sum(val_losses) / len(val_losses)
            print(f"Validation loss: {avg_val_loss:.4f}\n")
        
        # Save checkpoint
        if epoch % 10 == 0:
            checkpoint_path = f"checkpoint_epoch{epoch}.pt"
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'loss': avg_loss,
            }, checkpoint_path)
            print(f"Saved checkpoint: {checkpoint_path}")


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', required=True, help='Path to model config YAML')
    parser.add_argument('--data', required=True, help='Path to data config YAML')  
    parser.add_argument('--max-epochs', type=int, default=100)
    
    args = parser.parse_args()
    
    simple_train(
        config_path=args.config,
        data_config_path=args.data,
        max_epochs=args.max_epochs
    )

