"""Models for embeddings used for graph construction."""

# Ignore unused arguments because of save_hyperparameters
# ruff: noqa: ARG002

from typing import Callable

import numpy as np
import torch
import torch.nn
from pytorch_lightning.core.mixins.hparams_mixin import HyperparametersMixin
from torch import Tensor as T
from torch import nn
from torch.jit import script as jit
from torch_cluster import knn_graph
from torch_geometric.data import Data

try:
    import faiss
    import faiss.gpu_wrappers as gw
    # Enable native PyTorch tensor support in Faiss (including CUDA tensors)
    # This patches the Faiss Python bindings so that Index.add/search, etc.,
    # accept torch.Tensor directly without going through numpy / .cpu().
    try:  # pragma: no cover - best-effort optional import
        import faiss.contrib.torch_utils  # noqa: F401
    except Exception:
        # If this fails, Faiss will fall back to its default behavior.
        # The GPU radius-graph helper below expects this to work for CUDA tensors,
        # so in practice this should be available with faiss-gpu-cu12.
        pass

    # Patch missing constants in FAISS GPU wrappers (bug in FAISS 1.8.0)
    if not hasattr(gw, "DistanceDataType_F32"):
        gw.DistanceDataType_F32 = 0  # Float32 distance data type
    if not hasattr(gw, "IndicesDataType_I64"):
        gw.IndicesDataType_I64 = 1  # Int64 indices data type
    FAISS_AVAILABLE = True
except ImportError:
    FAISS_AVAILABLE = False

from gnn_tracking.models.mlp import MLP, HeterogeneousResFCNN, ResFCNN, ResMLP
from gnn_tracking.models.resin import ResIN
from gnn_tracking.utils.asserts import assert_feat_dim
from gnn_tracking.utils.lightning import get_model, obj_from_or_to_hparams
from gnn_tracking.utils.log import logger
from gnn_tracking.utils.torch_utils import freeze_if


class GraphConstructionFCNN(ResFCNN, HyperparametersMixin):
    def __init__(
        self,
        *,
        in_dim: int,
        hidden_dim: int,
        out_dim: int,
        depth: int,
        alpha: float = 0.6,
    ):
        """Fully connected neural network for graph construction.
        Contains additional normalization parameter for the latent space.
        """
        super().__init__(
            in_dim=in_dim,
            hidden_dim=hidden_dim,
            out_dim=out_dim,
            depth=depth,
            alpha=alpha,
            bias=False,
        )
        self._latent_normalization = torch.nn.Parameter(
            torch.tensor([1.0]), requires_grad=True
        )
        self.save_hyperparameters()

    def forward(self, data: Data) -> dict[str, T]:
        out = super().forward(data.x) * self._latent_normalization
        return {"H": out}


class GraphConstructionFCNN_ResMLP(ResMLP, HyperparametersMixin):
    def __init__(
        self,
        *,
        in_dim: int,
        hidden_dim: int,
        out_dim: int,
        depth: int,
        alpha: float = 0.6,
    ):
        """Fully connected neural network for graph construction.
        Contains additional normalization parameter for the latent space.
        """
        super().__init__(
            in_dim=in_dim,
            hidden_dim=hidden_dim,
            out_dim=out_dim,
            depth=depth,
            alpha=alpha,
            bias=False,
        )
        self._latent_normalization = torch.nn.Parameter(
            torch.tensor([1.0]), requires_grad=True
        )
        self.save_hyperparameters()

    def forward(self, data: Data) -> dict[str, T]:
        out = super().forward(data.x) * self._latent_normalization
        return {"H": out}


class GraphConstructionHeteroResFCNN(HeterogeneousResFCNN, HyperparametersMixin):
    def __init__(
        self,
        *,
        in_dim: int,
        hidden_dim: int,
        out_dim: int,
        depth: int,
        alpha: float = 0.6,
    ):
        """Fully connected neural network for graph construction.
        Fully heterogeneous (i.e., two separate MLPs for node and edge features).
        Contains additional normalization parameter for the latent space.
        """
        super().__init__(
            in_dim=in_dim,
            hidden_dim=hidden_dim,
            out_dim=out_dim,
            depth=depth,
            alpha=alpha,
            bias=False,
        )
        self._latent_normalization = torch.nn.Parameter(
            torch.tensor([1.0]), requires_grad=True
        )
        self.save_hyperparameters()

    def forward(self, data: Data) -> dict[str, T]:
        out = super().forward(data.x, layer=data.layer) * self._latent_normalization
        return {"H": out}


class GraphConstructionHeteroEncResFCNN(nn.Module, HyperparametersMixin):
    def __init__(
        self,
        *,
        in_dim: int,
        hidden_dim_enc: int,
        hidden_dim: int,
        out_dim: int,
        depth_enc: int,
        depth: int,
        alpha: float = 0.6,
    ):
        """Fully connected neural network for graph construction.
        Heterogeneous encoding.
        Contains additional normalization parameter for the latent space.
        """
        super().__init__()
        self.encoder = HeterogeneousResFCNN(
            in_dim=in_dim,
            hidden_dim=hidden_dim_enc,
            out_dim=hidden_dim,
            depth=depth_enc,
            alpha=alpha,
            bias=False,
        )
        self.fcnn = ResFCNN(
            in_dim=hidden_dim,
            hidden_dim=hidden_dim,
            out_dim=out_dim,
            depth=depth,
            alpha=alpha,
            bias=False,
        )
        self._latent_normalization = torch.nn.Parameter(
            torch.tensor([1.0]), requires_grad=True
        )
        self.save_hyperparameters()

    def forward(self, data: Data) -> dict[str, T]:
        assert_feat_dim(data.x, self.hparams.in_dim)
        enc = torch.nn.functional.relu(self.encoder(data.x, layer=data.layer))
        assert_feat_dim(enc, self.hparams.hidden_dim)
        out = self.fcnn(enc)
        assert_feat_dim(out, self.hparams.out_dim)
        out *= self._latent_normalization
        return {"H": out}


class GraphConstructionResIN(nn.Module, HyperparametersMixin):
    # noinspection PyUnusedLocal
    def __init__(
        self,
        *,
        node_indim: int,
        edge_indim: int,
        h_outdim: int = 8,
        hidden_dim: int = 40,
        alpha: float = 0.5,
        n_layers: int = 1,
        alpha_fcnn: float = 0.5,
    ):
        """Graph construction refinement with a stack of interaction network with
        residual connections between them. Refinement means that we assume that we're
        starting of the latent space and edges from `GraphConstructionFCNN`.

        Args:
            node_indim: Input dimension of the node features
            edge_indim: Input dimension of the edge features
            h_outdim: Output dimension of the node features
            hidden_dim: All other dimensions
            alpha: Strength of residual connections for the INs
            n_layers: Number of INs
            alpha_fcnn: Strength of residual connections connecting back to the initial
                latent space from the FCNN (assuming that the first `h_outdim` features
                are its latent space output)
        """
        super().__init__()
        self.save_hyperparameters()
        self._node_encoder = jit(
            MLP(
                input_size=node_indim,
                output_size=hidden_dim,
                hidden_dim=hidden_dim,
                L=2,
                bias=False,
            )
        )
        self._edge_encoder = jit(
            MLP(
                input_size=edge_indim,
                output_size=hidden_dim,
                hidden_dim=hidden_dim,
                L=2,
                bias=False,
            )
        )
        self._resin = ResIN(
            node_dim=hidden_dim,
            edge_dim=hidden_dim,
            object_hidden_dim=hidden_dim,
            relational_hidden_dim=hidden_dim,
            n_layers=n_layers,
            alpha=alpha,
        )
        self._decoder: Callable = jit(  # type: ignore
            MLP(
                input_size=hidden_dim,
                output_size=h_outdim,
                hidden_dim=hidden_dim,
                L=2,
                bias=False,
            )
        )
        self._latent_normalization = torch.nn.Parameter(
            torch.tensor([1.0]), requires_grad=True
        )

    def forward(self, data: Data) -> dict[str, T]:
        x_fcnn = data.x[:, : self.hparams.h_outdim]
        assert_feat_dim(data.x, self.hparams.node_indim)
        assert_feat_dim(data.edge_attr, self.hparams.edge_indim)
        x = self._node_encoder(data.x)
        assert_feat_dim(x, self.hparams.hidden_dim)
        edge_attr = self._edge_encoder(data.edge_attr)
        assert_feat_dim(edge_attr, self.hparams.hidden_dim)
        x, _, _ = self._resin(x, data.edge_index, edge_attr)
        assert_feat_dim(x, self.hparams.hidden_dim)
        delta = self._decoder(x)
        assert_feat_dim(delta, self.hparams.h_outdim)
        h = self.hparams.alpha_fcnn * x_fcnn + (1 - self.hparams.alpha_fcnn) * delta
        h *= self._latent_normalization
        return {"H": h}


def radius_graph_faiss_gpu(
    x: T,
    r: float,
    batch: T | None = None,
    loop: bool = False,
    max_num_neighbors: int = 32,
    flow: str = "source_to_target",
) -> T:
    """
    FAISS-GPU kNN-based radius_graph replacement:
    - x: [N, D] torch.cuda.FloatTensor
    - batch: [N] torch.LongTensor or None
    - all compute on GPU via faiss.GpuIndexFlatL2

    NOTE:
    - Originally we used r as a hard radius cut and filtered neighbors by
      distance <= r after a kNN search.
    - For performance, this implementation now does **pure kNN** on FAISS:
      each node connects to up to `max_num_neighbors` nearest neighbors,
      and `r` is currently **not** used to drop edges.
    """
    if x.device.type != "cuda":
        raise RuntimeError(f"radius_graph_faiss_gpu expects CUDA tensor, got {x.device}")

    x = x.detach().contiguous().float()        # [N, D]
    N, D = x.shape

    # One GPU resource object per call
    res = faiss.StandardGpuResources()

    def _one_batch(idx: T) -> T:
        # idx: 1D CUDA LongTensor of indices into x
        n = idx.numel()
        if n == 0:
            return x.new_empty(2, 0, dtype=torch.long)

        xb = x.index_select(0, idx)            # [n, D], still on GPU

        # Build FAISS GPU index for this batch
        index = faiss.GpuIndexFlatL2(res, D)
        index.add(xb)                          # xb is torch.cuda.FloatTensor

        # Choose k (respect loop/self-edge logic)
        k = min(max_num_neighbors, n - (0 if loop else 1))
        if k <= 0:
            return x.new_empty(2, 0, dtype=torch.long)

        # Search (FAISS-GPU returns torch.cuda tensors when given torch.cuda inputs)
        D2, I = index.search(xb, k + (0 if loop else 1))   # [n, k_search] each

        # Build local edges
        if loop:
            # keep all k neighbors (including self if FAISS returns it)
            rows = torch.arange(n, device=x.device).repeat_interleave(k)
            cols = I[:, :k].reshape(-1)
        else:
            # skip self in col 0, take next k
            rows = torch.arange(n, device=x.device).repeat_interleave(k)
            cols = I[:, 1 : k + 1].reshape(-1)

        # Pure kNN: keep all k neighbors (no radius filter).
        # Map local indices back to global indices
        src = idx[rows]
        dst = idx[cols]
        return torch.stack([src, dst], dim=0)  # [2, E_local]

    if batch is None:
        idx_all = torch.arange(N, device=x.device, dtype=torch.long)
        edge_index = _one_batch(idx_all)
    else:
        edge_list = []
        # unique per-graph ids on GPU
        for bval in batch.unique():
            mask = batch == bval
            idx = mask.nonzero(as_tuple=False).flatten()
            edge_list.append(_one_batch(idx))
        if not edge_list:
            edge_index = x.new_empty(2, 0, dtype=torch.long)
        else:
            edge_index = torch.cat(edge_list, dim=1)

    if flow == "target_to_source":
        edge_index = edge_index.flip(0)

    return edge_index


def knn_with_max_radius(x: T, k: int, max_radius: float | None = None) -> T:
    """A version of kNN that excludes edges with a distance larger than a given radius.

    Args:
        x:
        k: Number of neighbors
        max_radius:

    Returns:
        edge index
    """
    edge_index = knn_graph(x, k=k)
    if max_radius is not None:
        dists = (x[edge_index[0]] - x[edge_index[1]]).norm(dim=-1)
        edge_index = edge_index[:, dists < max_radius]
    return edge_index


class MLGraphConstruction(nn.Module, HyperparametersMixin):
    # noinspection PyUnusedLocal
    def __init__(
        self,
        ml: torch.nn.Module | None = None,
        *,
        ec: torch.nn.Module | None = None,
        max_radius: float = 1,
        max_num_neighbors: int = 64,
        use_embedding_features=False,
        ratio_of_false=None,
        build_edge_features=True,
        ec_threshold=None,
        ml_freeze: bool = True,
        ec_freeze: bool = True,
        embedding_slice: tuple[int | None, int | None] = (None, None),
        debug_timing: bool = False,
    ):
        """Builds graph from embedding space. If you want to start from a checkpoint,
        use `MLGraphConstruction.from_chkpt`.

        Args:
            ml: Metric learning embedding module. If not specified, it is assumed that
                the node features from the data object are already the embedding
                coordinates. To use a subset of the embedding coordinates, use
                ``embedding_slice``.
            ec: Directly apply edge filter
            max_radius: Maximum radius for kNN
            max_num_neighbors: Number of neighbors for kNN (reduced from 256 to 64 for better performance)
            use_embedding_features: Add embedding space features to node features
                (only if ``ml`` is not None)
            ratio_of_false: Subsample false edges (using truth information)
            build_edge_features: Build edge features (as difference and sum of node
                features).
            ec_threshold: EC threshold for edge filter/classification
            embedding_slice: Used if ``ml`` is None. If not None, all node features
                are used. If a tuple, the first element is the start index and the
                second element is the end index.
        """
        super().__init__()
        self.save_hyperparameters(ignore=["ml", "ec"])
        self._ml = freeze_if(obj_from_or_to_hparams(self, "ml", ml), ml_freeze)
        self._ef = freeze_if(obj_from_or_to_hparams(self, "ec", ec), ec_freeze)
        self._validate_config()

    def _validate_config(self) -> None:
        """Ensure that config makes sense."""
        if self._ef is not None and self.hparams.ec_threshold is None:
            msg = "ec_threshold must be set if ec/ef is not None"
            raise ValueError(msg)
        if self._ml is None and self.hparams.use_embedding_features:
            msg = "use_embedding_features requires ml to be not None"
            raise ValueError(msg)
        if self._ml is not None and self.hparams.embedding_slice != (None, None):
            msg = "embedding_slice requires ml to be None"
            raise ValueError(msg)
        if self.hparams.build_edge_features and self.hparams.ratio_of_false:
            logger.warning(
                "Subsampling false edges. This might not make sense"
                " for message passing."
            )

    @classmethod
    def from_chkpt(
        cls,
        ml_chkpt_path: str = "",
        ec_chkpt_path: str = "",
        *,
        ml_class_name: str = "gnn_tracking.training.ml.MLModule",
        ec_class_name: str = "gnn_tracking.training.ec.ECModule",
        ml_model_only: bool = True,
        ec_model_only: bool = True,
        **kwargs,
    ) -> "MLGraphConstruction":
        """Build `MLGraphConstruction` from checkpointed models.

        Args:
            ml_chkpt_path: Path to metric learning checkpoint
            ec_chkpt_path: Path to edge filter checkpoint. If empty, no EC will be
                used.
            ml_class_name: Class name of metric learning lightning module
                (default should almost always be fine)
            ec_class_name: Class name of edge filter lightning module
                (default should almost always be fine)
            ml_model_only: Only the torch model is loaded (excluding preprocessing
                steps from the lightning module)
            ec_model_only: See ``ml_model_only``
            **kwargs: Additional arguments passed to `MLGraphConstruction`
        """
        ml = get_model(ml_class_name, ml_chkpt_path, whole_module=not ml_model_only)
        ec = get_model(ec_class_name, ec_chkpt_path, whole_module=not ec_model_only)
        return cls(
            ml=ml,
            ec=ec,
            **kwargs,
        )

    @property
    def out_dim(self) -> tuple[int, int]:
        """Returns node, edge, output dims"""
        if self._ml is None:
            msg = "Cannot infer output dimension without ML model"
            raise RuntimeError(msg)
        node_dim: int = self._ml.in_dim  # type: ignore
        if self.hparams.use_embedding_features:
            node_dim += self._ml.out_dim  # type: ignore
        edge_dim = 2 * node_dim if self.hparams.build_edge_features else 0
        return node_dim, edge_dim

    def forward(self, data: Data) -> Data:
        if self.hparams.debug_timing:
            import time
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            total_start = time.perf_counter()
        
        if not hasattr(data, "true_edge_index"):
            # For the point cloud data, we unfortunately saved the true edges
            # simply as edge_index. We need to make sure that we keep the
            # true edge information around and don't overwrite it.
            data.true_edge_index = data.edge_index
        
        # Time ML model
        if self.hparams.debug_timing and self._ml is not None:
            t_ml_start = time.perf_counter()
        
        if self._ml is not None:
            mo = self._ml(data)
            embedding_features = mo["H"]
            # Normalize embeddings to improve knn_graph performance
            embedding_features = torch.nn.functional.normalize(embedding_features, dim=-1)
        else:
            s = self.hparams.embedding_slice
            embedding_features = data.x[:, s[0] : s[1]]
        
        if self.hparams.debug_timing and self._ml is not None:
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            t_ml = (time.perf_counter() - t_ml_start) * 1000
        
        # Time knn_graph
        if self.hparams.debug_timing:
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            t_knn_start = time.perf_counter()
        
        edge_index = knn_with_max_radius(
            embedding_features,
            max_radius=self.hparams.max_radius,
            k=self.hparams.max_num_neighbors,
        )
        
        if self.hparams.debug_timing:
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            t_knn = (time.perf_counter() - t_knn_start) * 1000
        
        # Time label generation
        if self.hparams.debug_timing:
            t_label_start = time.perf_counter()
        
        y: T = (  # type: ignore
            data.particle_id[edge_index[0]] == data.particle_id[edge_index[1]]
        ) & (data.particle_id[edge_index[0]] > 0)
        
        if self.hparams.debug_timing:
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            t_label = (time.perf_counter() - t_label_start) * 1000
        
        if not self._ml or not self.hparams.use_embedding_features:
            x = data.x
        else:
            x = torch.cat((mo["H"], data.x), dim=1)
        # print(edge_index.shape, )
        if self.hparams.ratio_of_false and self.training:
            num_true = y.sum()
            num_false_to_keep = int(num_true * self.hparams.ratio_of_false)
            false_edges = edge_index[:, ~y][:, :num_false_to_keep]
            true_edges = edge_index[:, y]
            edge_index = torch.cat((false_edges, true_edges), dim=1)
            y = torch.cat(
                (
                    torch.zeros(false_edges.shape[1], device=y.device),
                    torch.ones(true_edges.shape[1], device=y.device),
                )
            )
        
        # Time edge feature building
        if self.hparams.debug_timing:
            t_edge_feat_start = time.perf_counter()
        
        edge_features = None
        if self.hparams.build_edge_features:
            edge_features = torch.cat(
                (
                    x[edge_index[0]] - x[edge_index[1]],
                    x[edge_index[0]] + x[edge_index[1]],
                ),
                dim=1,
            )
        
        if self.hparams.debug_timing:
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            t_edge_feat = (time.perf_counter() - t_edge_feat_start) * 1000
        if self._ef is not None:
            if self.hparams.debug_timing:
                t_ef_start = time.perf_counter()
            
            w = self._ef(edge_features)["W"]
            mask = w > self.hparams.ef_threshold
            edge_index = edge_index[:, mask]
            y = y[mask]
            edge_features = edge_features[mask]
            
            if self.hparams.debug_timing:
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                t_ef = (time.perf_counter() - t_ef_start) * 1000
        else:
            t_ef = 0
        
        # Print debug breakdown
        if self.hparams.debug_timing:
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            total_time = (time.perf_counter() - total_start) * 1000
            
            if not hasattr(self, '_mlgc_counter'):
                self._mlgc_counter = 0
            self._mlgc_counter += 1
            
            if self._mlgc_counter % 10 == 0:
                print(f"\n[MLGraphConstruction BREAKDOWN] Call {self._mlgc_counter}:")
                if self._ml is not None:
                    print(f"  ML model:        {t_ml:8.1f}ms ({t_ml/total_time*100:5.1f}%)")
                print(f"  knn_graph:       {t_knn:8.1f}ms ({t_knn/total_time*100:5.1f}%)")
                print(f"  Label gen:       {t_label:8.1f}ms ({t_label/total_time*100:5.1f}%)")
                print(f"  Edge features:   {t_edge_feat:8.1f}ms ({t_edge_feat/total_time*100:5.1f}%)")
                if self._ef is not None:
                    print(f"  Edge filter:     {t_ef:8.1f}ms ({t_ef/total_time*100:5.1f}%)")
                print(f"  TOTAL:           {total_time:8.1f}ms ({total_time/1000:.2f}s)")
                print(f"  Edges created: {edge_index.shape[1]:,}")

        return Data(
            x=x,
            edge_index=edge_index,
            true_edges=data.true_edge_index,
            y=y.long(),
            pt=data.pt,
            particle_id=data.particle_id,
            sector=data.sector,
            reconstructable=data.reconstructable,
            edge_attr=edge_features,
            eta=data.eta,
            layer=data.layer,
        )


class MLGraphConstructionFromChkpt(nn.Module, HyperparametersMixin):
    def __new__(cls, *args, **kwargs) -> MLGraphConstruction:
        """Alias for `MLGraphConstruction.from_chkpt` for use in yaml files"""
        return MLGraphConstruction.from_chkpt(*args, **kwargs)


class MLPCTransformer(nn.Module, HyperparametersMixin):
    # noinspection PyUnusedLocal
    def __init__(
        self,
        model: nn.Module,
        *,
        original_features: bool = False,
        freeze: bool = True,
    ):
        """Transforms a point cloud (PC) using a metric learning (ML) model.
        This is just a thin wrapper around the ML module with specification of what
        to do with the resulting latent space.
        In contrast to `MLGraphConstructionFromChkpt`, this class does not build a
        graph from the latent space but returns a transformed point cloud.
        Use `MLPCTransformer.from_ml_chkpt` to build from a checkpointed ML model.

        .. warning::
            In the current implementation, the original ``Data`` object is modified
            by `forward`.

        Args:
            model: Metric learning model. Should return latent space with key "H"
            original_features: Include original node features as node features (after
                the transformed ones)
        """
        super().__init__()
        self._ml: nn.Module = freeze_if(
            obj_from_or_to_hparams(self, "ml", model), freeze
        )
        self.save_hyperparameters(ignore=["model"])

    @classmethod
    def from_ml_chkpt(
        cls,
        chkpt_path: str,
        *,
        class_name: str = "gnn_tracking.training.ml.MLModule",
        **kwargs,
    ):
        """Build `MLPCTransformer` from checkpointed ML model.

        Args:
            chkpt_path: Path to checkpoint
            class_name: Lightning module class name that was used for training.
                Probably default covers most cases.
            **kwargs: Additional kwargs passed to `MLPCTransformer` constructor
        """
        ml_model = get_model(class_name, chkpt_path)
        return cls(
            ml_model,
            **kwargs,
        )

    def forward(self, data: Data) -> Data:
        out = self._ml(data)
        if self.hparams.original_features:
            data.x = torch.cat((out["H"], data.x), dim=1)
        else:
            data.x = out["H"]
        return data


class MLPCTransformerFromMLChkpt(MLPCTransformer):
    def __new__(cls, *args, **kwargs) -> MLPCTransformer:
        """Alias for `MLPCTransformer.from_ml_chkpt` for use in yaml configs"""
        return MLPCTransformer.from_ml_chkpt(*args, **kwargs)  # type: ignore
