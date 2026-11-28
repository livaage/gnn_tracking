from functools import partial
from pathlib import Path

import torch

from gnn_tracking.training.ml import MLModule
from gnn_tracking.models.graph_construction import GraphConstructionFCNN
from gnn_tracking.metrics.losses.metric_learning import GraphConstructionHingeEmbeddingLoss
from pytorch_lightning import Trainer
from gnn_tracking.utils.loading import TrackingDataModule
from gnn_tracking.training.callbacks import PrintValidationMetrics
from gnn_tracking.utils.versioning import assert_version_geq

from torch_geometric.data import Data
from torch import nn
from pytorch_lightning.core.mixins.hparams_mixin import HyperparametersMixin


assert_version_geq("23.12.0")

from gnn_tracking.preprocessing.point_cloud_builder import CMSPointCloudBuilder
data_path = Path.cwd().resolve().parent.parent / "test-data" / "data" / "raw"
# if this assert fails, make sure your data_path is correct

cms_data_path = Path("/scratch/gpfs/IOJALVO/gnn-tracking/object_condensation/cms_mc/mc_rootfiles/")
cms_outdir = Path("/scratch/gpfs/IOJALVO/gnn-tracking/object_condensation/cms_mc/cms_mc_point_clouds/")

outdir = cms_outdir
pc_builder = CMSPointCloudBuilder(
    indir=cms_data_path,
    outdir=cms_outdir,
    n_sectors=1,
    pixel_only=False,
    redo=True,
    measurement_mode=False,
    sector_di=0,  # doesn't matter with n_sectors=1
    sector_ds=1.3,  # doesn't matter with n_sectors=1
    thld=0.9,  # Only matters for measurement mode
    log_level=0,
    detector_config = data_path / "detector_kaggle.csv",
    add_true_edges=True,
    write_output=True,
    collect_data=True,
    data_type = 'CMS_MC',
    feature_names = ('phi', 'eta_rz', 'u', 'v'),
    feature_scale = [1,1,1,1]
)
hits = pc_builder.process(start = 0, stop=1)
type(hits)
