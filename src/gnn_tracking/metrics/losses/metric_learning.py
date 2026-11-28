import torch
from pytorch_lightning.core.mixins.hparams_mixin import HyperparametersMixin
from torch import Tensor as T
from torch.linalg import norm
from torch.nn.functional import relu

from gnn_tracking.metrics.losses import MultiLossFct, MultiLossFctReturn
from gnn_tracking.utils.graph_masks import get_good_node_mask_tensors
from torch_cluster import radius_graph

# ruff: noqa: ARG002


# @torch.jit.script
def _hinge_loss_components(
    *,
    x: T,
    att_edges: T,
    rep_edges: T,
    r_emb_hinge: float,
    p_attr: float,
    p_rep: float,
    n_hits_oi: int,
    normalization: str,
) -> tuple[T, T]:
    eps = 1e-8
    min_dist = 1e-6
    max_pow = 1e6  # Cap power operations to prevent overflow

    # Clamp distances to prevent zero gradients
    dists_att = torch.clamp(norm(x[att_edges[0]] - x[att_edges[1]], dim=-1), min=min_dist)
    norm_att = att_edges.shape[1] + eps
    # Clamp power result to prevent overflow
    powered_att = torch.clamp(torch.pow(dists_att, p_attr), max=max_pow)
    v_att = torch.sum(powered_att) / norm_att

    dists_rep = torch.clamp(norm(x[rep_edges[0]] - x[rep_edges[1]], dim=-1), min=min_dist)
    # There is no "good" way to normalize this: The naive way would be
    # to normalize to the number of repulsive edges, but this number
    # gets smaller and smaller as the training progresses, making the objective
    # increasingly harder.
    # The maximal number of edges that can be in the radius graph is proportional
    # to the number of hits of interest, so we normalize by this number.
    if normalization == "n_rep_edges":
        norm_rep = rep_edges.shape[1] + eps
    elif normalization == "n_hits_oi":
        norm_rep = n_hits_oi + eps
    elif normalization == "n_att_edges":
        norm_rep = att_edges.shape[1] + eps
    else:
        msg = f"Normalization {normalization} not recognized."
        raise ValueError(msg)
    # Note: Relu necessary for p < 1
    # Clamp power result to prevent overflow
    powered_rep = torch.clamp(torch.pow(dists_rep, p_rep), max=max_pow)
    v_rep = torch.sum(torch.nn.functional.relu(r_emb_hinge - powered_rep)) / norm_rep

    return v_att, v_rep


class GraphConstructionHingeEmbeddingLoss(MultiLossFct, HyperparametersMixin):
    # noinspection PyUnusedLocal
    def __init__(
        self,
        *,
        lw_repulsive: float = 1.0,
        r_emb: float = 1.0,
        max_num_neighbors: int = 256,
        pt_thld: float = 0.9,
        max_eta: float = 4.0,
        p_attr: float = 1.0,
        p_rep: float = 1.0,
        rep_normalization: str = "n_hits_oi",
        rep_oi_only: bool = True,
        normalize_embeddings: bool = True,  # Normalize to prevent slowdown
        debug_timing: bool = False,  # Print detailed timing every 10 steps
    ):
        """Loss for graph construction using metric learning.

        Args:
            lw_repulsive: Loss weight for repulsive part of potential loss
            r_emb: Radius for edge construction (on unit sphere if normalize_embeddings=True)
            max_num_neighbors: Maximum number of neighbors in radius graph building.
                See https://github.com/rusty1s/pytorch_cluster#radius-graph
            pt_thld: pt threshold for particles of interest
            max_eta: maximum eta for particles of interest
            p_attr: Power for the attraction term (default 1: linear loss)
            p_rep: Power for the repulsion term (default 1: linear loss)
            rep_normalization: Normalization for the repulsive term. Can be either
                "n_rep_edges" (normalizes by the number of repulsive edges < r_emb) or
                "n_hits_oi" (normalizes by the number of hits of interest) or
                "n_att_edges" (normalizes by the number of attractive edges of interest)
                RECOMMENDED: Use "n_hits_oi" with normalize_embeddings=True for stability
            rep_oi_only: Only consider repulsion between hits if at least one
                of the hits is of interest
            normalize_embeddings: If True, normalize embeddings to unit sphere before
                graph construction. This prevents the progressive slowdown in radius_graph.
                IMPORTANT: When True, r_emb operates on unit sphere (max distance = 2.0)
            debug_timing: If True, print detailed timing breakdown every 10 steps.
                Useful for diagnosing performance issues. Set to False for production training.
        """
        super().__init__()
        self.save_hyperparameters()

    def _get_edges(
        self, *, x: T, batch: T, true_edge_index: T, mask: T, particle_id: T
    ) -> tuple[T, T]:
        """Returns edge index for graph"""
        import time

        t0 = time.perf_counter()
        
        # Normalize embeddings to unit sphere if enabled (prevents slowdown)
        if self.hparams.normalize_embeddings:
            x = torch.nn.functional.normalize(x, dim=-1)
        
        # DIAGNOSTIC: Check tensor properties that might affect radius_graph speed
        # Print at start AND at step 10 to verify training vs validation
        should_print = False
        if self.hparams.debug_timing:
            if not hasattr(self, '_tensor_props_logged'):
                should_print = True
                self._tensor_props_logged = True
            elif hasattr(self, '_edge_timing_counter') and self._edge_timing_counter == 10:
                should_print = True
        
        if should_print:
            stage = "TRAINING" if self.training else "VALIDATION"
            print(f"\n[TENSOR PROPERTIES - {stage}]:")
            print(f"  x.requires_grad: {x.requires_grad}")
            print(f"  x.is_contiguous(): {x.is_contiguous()}")
            print(f"  x.is_leaf: {x.is_leaf}")
            print(f"  x.grad_fn: {x.grad_fn}")
            print(f"  batch.requires_grad: {batch.requires_grad}")
            print(f"  batch.is_contiguous(): {batch.is_contiguous()}")
        
        # Don't detach - we need gradients for loss backpropagation!
        # radius_graph itself doesn't need gradients, but the normalized embeddings do
        t_contiguous = (time.perf_counter() - t0) * 1000

        # NOTE: Avoid global synchronizations and cache flushing in the hot path.
        # These can dramatically slow training. We keep timing accurate enough
        # without forcing a full device sync here.
        t1 = time.perf_counter()

        near_edges = radius_graph(
            x,
            r=self.hparams.r_emb,
            batch=batch,
            loop=False,
            max_num_neighbors=self.hparams.max_num_neighbors,
        )
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        t_radius = (time.perf_counter() - t1) * 1000

        # Every edge has to start at a particle of interest, so no special
        # case with noise
        t2 = time.perf_counter()
        if self.hparams.rep_oi_only:
            rep_edges = near_edges[:, mask[near_edges[0]]]
        else:
            rep_edges = near_edges
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        t_mask_filter = (time.perf_counter() - t2) * 1000

        t3 = time.perf_counter()
        rep_edges = rep_edges[:, particle_id[rep_edges[0]] != particle_id[rep_edges[1]]]
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        t_particle_filter = (time.perf_counter() - t3) * 1000

        t4 = time.perf_counter()
        att_edges = true_edge_index[:, mask[true_edge_index[0]]]
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        t_att_edges = (time.perf_counter() - t4) * 1000

        # Debug timing breakdown (only if enabled)
        if self.hparams.debug_timing:
            if not hasattr(self, '_edge_timing_counter'):
                self._edge_timing_counter = 0
            self._edge_timing_counter += 1

            if self._edge_timing_counter % 10 == 0:
                # Debug: Check embedding statistics
                emb_norms = torch.norm(x, dim=1)
                emb_mean_norm = emb_norms.mean().item()
                emb_max_norm = emb_norms.max().item()
                emb_min_norm = emb_norms.min().item()

                # Check how many nodes hit max_num_neighbors
                edges_per_node = torch.bincount(near_edges[0], minlength=x.shape[0])
                nodes_at_max = (edges_per_node >= self.hparams.max_num_neighbors).sum().item()
                pct_at_max = (nodes_at_max / x.shape[0]) * 100

                total_time = t_contiguous + t_radius + t_mask_filter + t_particle_filter + t_att_edges
                print(f"\n[_GET_EDGES BREAKDOWN] Step {self._edge_timing_counter}:")
                print(f"  r_emb: {self.hparams.r_emb}")
                print(f"  Embedding norms: mean={emb_mean_norm:.3f}, max={emb_max_norm:.3f}, min={emb_min_norm:.3f}")
                print(f"  Nodes at max_neighbors ({self.hparams.max_num_neighbors}): {nodes_at_max}/{x.shape[0]} ({pct_at_max:.1f}%)")
                print(f"  contiguous:      {t_contiguous:6.1f}ms ({t_contiguous/total_time*100:5.1f}%)")
                print(f"  radius_graph:    {t_radius:6.1f}ms ({t_radius/total_time*100:5.1f}%)")
                print(f"  mask_filter:     {t_mask_filter:6.1f}ms ({t_mask_filter/total_time*100:5.1f}%)")
                print(f"  particle_filter: {t_particle_filter:6.1f}ms ({t_particle_filter/total_time*100:5.1f}%)")
                print(f"  att_edges:       {t_att_edges:6.1f}ms ({t_att_edges/total_time*100:5.1f}%)")
                print(f"  TOTAL:           {total_time:6.1f}ms")
                print(f"  near_edges: {near_edges.shape[1]:,}, rep_edges: {rep_edges.shape[1]:,}, att_edges: {att_edges.shape[1]:,}")
                print(f"  Per-node time: {t_radius/x.shape[0]*1000:.2f}µs per node")

        return att_edges, rep_edges

    # noinspection PyUnusedLocal
    def forward(
        self,
        *,
        x: T,
        particle_id: T,
        batch: T,
        true_edge_index: T,
        pt: T,
        eta: T,
        reconstructable: T,
        **kwargs,
    ) -> MultiLossFctReturn:
        if true_edge_index is None:
            msg = (
                "True_edge_index must be given and not be None. Are you trying to use "
                "this loss for OC training? In this case, double check that you are "
                "properly passing on the true edges."
            )
            raise ValueError(msg)
        mask = get_good_node_mask_tensors(
            pt=pt,
            particle_id=particle_id,
            reconstructable=reconstructable,
            eta=eta,
            pt_thld=self.hparams.pt_thld,
            max_eta=self.hparams.max_eta,
        )
        # oi = of interest
        n_hits_oi = mask.sum()
        
        # Normalize embeddings if enabled (must match _get_edges behavior)
        if self.hparams.normalize_embeddings:
            x_for_loss = torch.nn.functional.normalize(x, dim=-1)
        else:
            x_for_loss = x

        # DEBUG: Time the edge construction
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        import time
        get_edges_start = time.perf_counter()

        att_edges, rep_edges = self._get_edges(
            x=x,
            batch=batch,
            true_edge_index=true_edge_index,
            mask=mask,
            particle_id=particle_id,
        )

        if torch.cuda.is_available():
            torch.cuda.synchronize()
        get_edges_time = (time.perf_counter() - get_edges_start) * 1000  # ms

        # DEBUG: Time the loss computation
        loss_compute_start = time.perf_counter()
        attr, rep = _hinge_loss_components(
            x=x_for_loss,
            att_edges=att_edges,
            rep_edges=rep_edges,
            r_emb_hinge=self.hparams.r_emb,
            p_attr=self.hparams.p_attr,
            p_rep=self.hparams.p_rep,
            n_hits_oi=n_hits_oi,
            normalization=self.hparams.rep_normalization,
        )

        if torch.cuda.is_available():
            torch.cuda.synchronize()
        loss_compute_time = (time.perf_counter() - loss_compute_start) * 1000  # ms

        # Print debug info every 10 steps (only if enabled)
        if self.hparams.debug_timing:
            if not hasattr(self, '_debug_step_counter'):
                self._debug_step_counter = 0
            self._debug_step_counter += 1

            if self._debug_step_counter % 10 == 0:
                print(f"\n[LOSS DEBUG] Step {self._debug_step_counter}: "
                      f"att_edges={att_edges.shape[1]:,}, "
                      f"rep_edges={rep_edges.shape[1]:,}, "
                      f"get_edges_time={get_edges_time:.1f}ms, "
                      f"loss_compute_time={loss_compute_time:.1f}ms")

        losses = {
            "attractive": attr,
            "repulsive": rep,
        }
        weights: dict[str, float] = {
            "attractive": 1.0,
            "repulsive": self.hparams.lw_repulsive,
        }
        extra = {
            "n_hits_oi": n_hits_oi,
            "n_edges_att": att_edges.shape[1],
            "n_edges_rep": rep_edges.shape[1],
        }
        return MultiLossFctReturn(
            loss_dct=losses,
            weight_dct=weights,
            extra_metrics=extra,
        )


@torch.jit.script
def _old_hinge_loss_components(
    *,
    x: T,
    edge_index: T,
    particle_id: T,
    pt: T,
    r_emb_hinge: float,
    pt_thld: float,
    p_attr: float,
    p_rep: float,
) -> tuple[T, T]:
    min_dist = 1e-6
    max_pow = 1e6
    eps = 1e-8

    true_edge = (particle_id[edge_index[0]] == particle_id[edge_index[1]]) & (
        particle_id[edge_index[0]] > 0
    )
    true_high_pt_edge = true_edge & (pt[edge_index[0]] > pt_thld)
    dists = torch.clamp(norm(x[edge_index[0]] - x[edge_index[1]], dim=-1), min=min_dist)
    normalization = true_high_pt_edge.sum() + eps

    # Clamp power operations to prevent overflow/underflow
    powered_att = torch.clamp(torch.pow(dists[true_high_pt_edge], p_attr), max=max_pow)
    powered_rep = torch.clamp(torch.pow(dists[~true_edge], p_rep), max=max_pow)

    return (
        torch.sum(powered_att) / normalization,
        torch.sum(relu(r_emb_hinge - powered_rep)) / normalization
    )


class OldGraphConstructionHingeEmbeddingLoss(MultiLossFct, HyperparametersMixin):
    # noinspection PyUnusedLocal
    def __init__(
        self,
        *,
        r_emb=1,
        max_num_neighbors: int = 256,
        attr_pt_thld: float = 0.9,
        p_attr: float = 1,
        p_rep: float = 1,
        lw_repulsive: float = 1.0,
    ):
        """Loss for graph construction using metric learning.

        Args:
            r_emb: Radius for edge construction
            max_num_neighbors: Maximum number of neighbors in radius graph building.
                See https://github.com/rusty1s/pytorch_cluster#radius-graph
            p_attr: Power for the attraction term (default 1: linear loss)
            p_rep: Power for the repulsion term (default 1: linear loss)
        """
        super().__init__()
        self.save_hyperparameters()

    def _build_graph(self, x: T, batch: T, true_edge_index: T, pt: T) -> T:
        true_edge_mask = pt[true_edge_index[0]] > self.hparams.attr_pt_thld
        near_edges = radius_graph(
            x,
            r=self.hparams.r_emb,
            batch=batch,
            loop=False,
            max_num_neighbors=self.hparams.max_num_neighbors,
        )
        return torch.unique(
            torch.cat([true_edge_index[:, true_edge_mask], near_edges], dim=-1), dim=-1
        )

    # noinspection PyUnusedLocal
    def forward(
        self, *, x: T, particle_id: T, batch: T, true_edge_index: T, pt: T, **kwargs
    ) -> dict[str, T]:
        edge_index = self._build_graph(
            x=x, batch=batch, true_edge_index=true_edge_index, pt=pt
        )
        attr, rep = _old_hinge_loss_components(
            x=x,
            edge_index=edge_index,
            particle_id=particle_id,
            r_emb_hinge=self.hparams.r_emb,
            pt=pt,
            pt_thld=self.hparams.attr_pt_thld,
            p_attr=self.hparams.p_attr,
            p_rep=self.hparams.p_rep,
        )
        losses = {
            "attractive": attr,
            "repulsive": rep,
        }
        weights: dict[str, float] = {
            "attractive": 1.0,
            "repulsive": self.hparams.lw_repulsive,
        }
        extra = {}
        return MultiLossFctReturn(
            loss_dct=losses,
            weight_dct=weights,
            extra_metrics=extra,
        )
