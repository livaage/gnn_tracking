"""Lightning module for object condensation training."""

# Ignore unused arguments because of save_hyperparameters
# ruff: noqa: ARG002

import collections
from typing import Any

import torch
from torch import Tensor
from torch_geometric.data import Data

from gnn_tracking.metrics.losses import MultiLossFct
from gnn_tracking.postprocessing.clusterscanner import ClusterScanner
from gnn_tracking.training.base import TrackingModule
from gnn_tracking.utils.dictionaries import add_key_suffix, to_floats
from gnn_tracking.utils.lightning import obj_from_or_to_hparams
from gnn_tracking.utils.oom import tolerate_some_oom_errors


class TCModule(TrackingModule):
    # noinspection PyUnusedLocal
    def __init__(
        self,
        *,
        loss_fct: MultiLossFct,
        cluster_scanner: ClusterScanner | None = None,
        debug_timing: bool = False,
        **kwargs,
    ):
        """Object condensation for tracks. This lightning module implements
        losses, training, and validation steps. k:w


        Args:
            loss_fct:
            cluster_scanner:
            debug_timing: If True, print detailed timing breakdown every 10 steps
            **kwargs: Passed on to `TrackingModule`
        """
        super().__init__(**kwargs)
        self.loss_fct = obj_from_or_to_hparams(self, "loss_fct", loss_fct)
        self.cluster_scanner = obj_from_or_to_hparams(
            self, "cluster_scanner", cluster_scanner
        )
        self._cluster_scan_input = collections.defaultdict(list)
        self._best_cluster_params = {}
        self.debug_timing = debug_timing

    def is_last_val_batch(self, batch_idx: int) -> bool:
        """Are we validating the last batch of the validation set?"""
        return batch_idx == self.trainer.num_val_batches[0] - 1

    def get_losses(
        self, out: dict[str, Any], data: Data
    ) -> tuple[Tensor, dict[str, float]]:
        losses = self.loss_fct(
            x=out["H"],
            particle_id=data.particle_id,
            beta=out["B"],
            pt=data.pt,
            reconstructable=data.reconstructable,
            eta=data.eta,
            ec_hit_mask=out.get("ec_hit_mask"),
            batch=data.batch,
            true_edge_index=getattr(data, "true_edges", None),
        )
        metrics = (
            losses.loss_dct
            | to_floats(add_key_suffix(losses.weighted_losses, "_weighted"))
            | to_floats(losses.extra_metrics)
        )
        metrics["total"] = float(losses.loss)
        return losses.loss, metrics

    @tolerate_some_oom_errors
    def training_step(self, data: Data, batch_idx: int) -> Tensor:
        # DEBUG: Time EVERYTHING to find bottlenecks (only if debug_timing enabled)
        import time
        
        profile_this_step = self.debug_timing and (batch_idx % 10 == 0)
        
        if profile_this_step:
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            step_total_start = time.perf_counter()
        
        # Time preprocessing  
        if profile_this_step:
            # Track what preprocessing does
            data_before_nodes = data.num_nodes if hasattr(data, 'num_nodes') else 0
            data_before_edges = data.edge_index.shape[1] if hasattr(data, 'edge_index') else 0
            has_preproc = (self.preproc is not None)
            preproc_type = type(self.preproc).__name__ if has_preproc else "None"
            
            t_prep_start = time.perf_counter()
        data = self.data_preproc(data)
        if profile_this_step:
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            t_prep = (time.perf_counter() - t_prep_start) * 1000
            
            data_after_nodes = data.num_nodes if hasattr(data, 'num_nodes') else 0
            data_after_edges = data.edge_index.shape[1] if hasattr(data, 'edge_index') else 0
            
            print(f"\n[PREPROCESSING DETAIL] Step {batch_idx}:")
            print(f"  Preproc module: {preproc_type}")
            print(f"  Time: {t_prep:.1f}ms ({t_prep/1000:.2f}s)")
            print(f"  Before: {data_before_nodes:,} nodes, {data_before_edges:,} edges")
            print(f"  After:  {data_after_nodes:,} nodes, {data_after_edges:,} edges")
            if has_preproc and t_prep > 1000:
                print(f"  ⚠️  Preprocessing is building graph on-the-fly ({t_prep/1000:.1f}s)")
                print(f"     This includes metric learning + radius_graph")
                print(f"     SOLUTION: Pre-build graphs offline and load .pt files instead!")
        
        # Time forward pass
        if profile_this_step:
            t_fwd_start = time.perf_counter()
        out = self(data, _preprocessed=True)
        if profile_this_step:
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            t_fwd = (time.perf_counter() - t_fwd_start) * 1000
        
        # Time loss calculation
        if profile_this_step:
            t_loss_start = time.perf_counter()
        loss, loss_dct = self.get_losses(out, data)
        if profile_this_step:
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            t_loss = (time.perf_counter() - t_loss_start) * 1000
        
        # Time logging
        if profile_this_step:
            t_log_start = time.perf_counter()
        self.log_dict(
            add_key_suffix(loss_dct, "_train"),
            prog_bar=True,
            on_step=True,
            batch_size=self.trainer.train_dataloader.batch_size,  # pyright: ignore[reportOptionalMemberAccess]
        )
        if profile_this_step:
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            t_log = (time.perf_counter() - t_log_start) * 1000
        
        # Print breakdown BEFORE returning (to measure what happens after)
        if profile_this_step:
            total = t_prep + t_fwd + t_loss + t_log
            
            # Get graph statistics to correlate with timing
            n_nodes = data.num_nodes if hasattr(data, 'num_nodes') else 0
            n_edges = data.edge_index.shape[1] if hasattr(data, 'edge_index') else 0
            edges_per_node = n_edges / n_nodes if n_nodes > 0 else 0
            
            # Check output sizes
            h_dim = out["H"].shape if "H" in out else "N/A"
            b_dim = out["B"].shape if "B" in out else "N/A"
            
            # Estimate expected time based on graph size (rough heuristic)
            expected_time_ms = n_nodes * 0.01 + n_edges * 0.001  # Very rough
            
            print(f"\n[OC TRAINING BREAKDOWN] Step {batch_idx}:")
            print(f"  📊 Graph size: {n_nodes:,} nodes, {n_edges:,} edges ({edges_per_node:.1f} edges/node)")
            print(f"  📊 Output dims: H={h_dim}, B={b_dim}")
            print(f"  Preprocessing: {t_prep:8.1f}ms ({t_prep/total*100:5.1f}%)")
            print(f"  Forward pass:  {t_fwd:8.1f}ms ({t_fwd/total*100:5.1f}%)")
            print(f"  Loss calc:     {t_loss:8.1f}ms ({t_loss/total*100:5.1f}%)")
            print(f"  Logging:       {t_log:8.1f}ms ({t_log/total*100:5.1f}%)")
            print(f"  SUBTOTAL:      {total:8.1f}ms ({total/1000:.2f}s)")
            print(f"  Expected rate: {1000/total:.2f} it/s")
            
            if total > 5000:
                print(f"\n  ⚠️  SLOW BATCH DETECTED!")
                print(f"     This batch is taking {total/1000:.1f} seconds")
                print(f"     Graph has {n_nodes:,} nodes and {n_edges:,} edges")
                print(f"     Forward: {t_fwd/1000:.1f}s, Loss: {t_loss/1000:.1f}s")

        assert isinstance(loss, Tensor)
        
        # Store timing reference before returning (backward happens after return)
        if profile_this_step:
            if not hasattr(self, '_profile_times'):
                self._profile_times = {}
            self._profile_times[batch_idx] = {
                'step_start': step_total_start,
                'forward_total': total
            }
        
        return loss

    def validation_step(self, data: Data, batch_idx: int) -> None:
        data = self.data_preproc(data)
        out = self(data, _preprocessed=True)
        loss, metrics = self.get_losses(out, data)
        metrics |= self._evaluate_cluster_metrics(out, data, batch_idx)
        self.log_dict_with_errors(
            metrics,
            batch_size=self.trainer.val_dataloaders.batch_size,  # pyright: ignore[reportOptionalMemberAccess]
        )

    def _evaluate_cluster_metrics(
        self, out: dict[str, Any], data: Data, batch_idx: int
    ) -> dict[str, float]:
        """Evaluate cluster metrics."""
        if self.cluster_scanner is None:
            return {}
        self.cluster_scanner(data, out, batch_idx)
        if not self.is_last_val_batch(batch_idx):
            return {}
        return self.cluster_scanner.get_foms()

    def highlight_metric(self, metric: str) -> bool:
        return metric in [
            "attractive",
            "repulsive",
            "trk.lhc_pt0.9",
            "trk.perfect_pt0.9",
            "trk.double_majority_pt0.9",
        ]
