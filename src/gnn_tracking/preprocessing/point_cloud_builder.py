"""Build point clouds from the input data files."""

import collections
import itertools
import logging
import traceback
from abc import ABC, abstractmethod
from collections import defaultdict
from pathlib import Path, PurePath
from typing import Any, Literal, Protocol, runtime_checkable

import awkward as ak
import numpy as np
import pandas as pd
import torch
import uproot
from torch_geometric.data import Data

import gnn_tracking.preprocessing.exatrkx_cell_features as ecf
from gnn_tracking.utils.log import get_logger

pd.options.mode.chained_assignment = None  # default='warn'

DEFAULT_FEATURES = (
    "r",
    "phi",
    "z",
    "eta_rz",
    "u",
    "v",
    "charge_frac",
    "leta",
    "lphi",
    "lx",
    "ly",
    "lz",
    "geta",
    "gphi",
)
_DEFAULT_FEATURE_SCALE = tuple(1 for _ in DEFAULT_FEATURES)

# CMS-specific features including covariance matrix and cluster sizes
CMS_FEATURES = (
    "r",
    "phi",
    "z",
    "eta_rz",
    "u",
    "v",
    "charge_frac",
    "leta",
    "lphi",
    "lx",
    "ly",
    "lz",
    "geta",
    "gphi",
    # Covariance matrix elements
    "xx",
    "xy",
    "yy",
    "yz",
    "zz",
    "zx",
    # Cluster sizes
    "cluster_size_col",
    "cluster_size_row",
)
_CMS_FEATURE_SCALE = tuple(1 for _ in CMS_FEATURES)

MD_FEATURES = [
    "MD_0_r",
    "MD_1_r",
    "MD_0_x",
    "MD_1_x",
    "MD_0_y",
    "MD_1_y",
    "MD_0_z",
    "MD_1_z",
    "MD_eta",
    "MD_phi",
    "MD_dphichange",
    "MD_pt",
]
MD_COLS = [
    "MD_pt",
    "MD_eta",
    "MD_phi",
    "MD_dphichange",
    "MD_isFake",
    "MD_tpType",
    "MD_detId",
    "MD_layer",
    "MD_0_r",
    "MD_0_x",
    "MD_0_y",
    "MD_0_z",
    "MD_1_r",
    "MD_1_x",
    "MD_1_y",
    "MD_1_z",
]
LS_COLS = [
    "LS_sim_pt",
    "LS_sim_eta",
    "LS_sim_phi",
    "LS_MD_idx0",
    "LS_MD_idx1",
    "LS_isFake",
]
# TODO: In need of refactoring: load_point_clouds should be factored out (this should
#   only be used for building the graphs), and the parsing of the filenames should be
#   done with the function that is also used in build_point_clouds
#   Split up in feature building and sectorization?
#   Class should be refactored as well: Most methods, attributes are private, many are
#   static. Refactoring to be subclass of HyperparametersMixin would allow to easily
#   save all hyperparameters in yaml output file which could be useful for versioning

# For timing performance, the costly functions are loading the data (36%),
# appending features (22%), and getting edges (25%).


@runtime_checkable
class DatasetReader(Protocol):
    """Protocol defining the interface for dataset readers"""

    def read_event(self, event_id: int) -> pd.DataFrame:
        """Read a single event from the dataset"""


class BasePointCloudBuilder(ABC):
    """Base class for point cloud building"""

    def __init__(
        self,
        *,
        outdir: str | PurePath,
        indir: str | PurePath,
        detector_config: PurePath,
        n_sectors: int,
        redo: bool = True,
        pixel_only: bool = True,
        sector_di: float = 0.0001,
        sector_ds: float = 1.1,
        measurement_mode: bool = False,
        thld: float = 0.5,
        remove_noise: bool = False,
        write_output: bool = True,
        log_level=logging.INFO,
        collect_data: bool = False,
        feature_names: tuple = DEFAULT_FEATURES,
        feature_scale: tuple = _DEFAULT_FEATURE_SCALE,
        add_true_edges: bool = False,
        return_data: bool = False,
        data_type: str = Literal["TrackML", "CMS_MC", "MD", "CMS_Run3"],
        pt_threshold_for_truth_edges: float = 0.0,
        connect_all_track_hits: bool = True,
    ):
        """Build point clouds, that is, read the input data files and convert them
        to pytorch geometric data objects (without any edges yet).

        Args:
            outdir: Directory for the output files
            indir: Directory for the input files
            detector_config: Path to the detector configuration file
            n_sectors: Total number of sectors
            redo: Re-compute the point cloud even if it is found
            pixel_only: Construct tracks only from pixel layers
            sector_di: The intercept offset for the extended sector
            sector_ds: The slope offset for the extended sector
            measurement_mode: Produce statistics about the sectorization
            thld: Threshold pt for measurements
            remove_noise: Remove hits with particle_id==0
            write_output: Store the point clouds in a torch .pt file
            log_level: Specify INFO (0) or DEBUG (>0)
            collect_data: Collect data in memory
            feature_names: Names of features to add
            feature_scale: Scale of features
            add_true_edges: Add true edges to the point cloud
            pt_threshold_for_truth_edges: Minimum pt value for particles to include in truth edges (default: 0.0)
            connect_all_track_hits: If True, connect all hits within each track. If False, connect only subsequent hits ordered by r,z.
        """
        self.outdir = Path(outdir)
        self.outdir.mkdir(parents=True, exist_ok=True)
        self.initial_outdir = self.outdir
        self.indir = Path(indir)
        self.n_sectors = n_sectors
        self.redo = redo
        self.pixel_only = pixel_only
        self.sector_di = sector_di
        self.sector_ds = sector_ds
        self.measurement_mode = measurement_mode
        self.thld = thld
        self.stats = {}
        self.remove_noise = remove_noise
        self.measurements: list[dict[str, Any]] = []
        self.write_output = write_output
        self.feature_names = list(feature_names)
        self.feature_scale = list(feature_scale)
        assert len(self.feature_names) == len(self.feature_scale)
        self.return_data = return_data
        self.data_type = data_type
        self.prefixes: list[Path] = []
        # Does an output file for a given key exist?
        self.exists: dict[str, bool] = {}
        self.outfiles = [child.name for child in self.outdir.iterdir()]
        # Sort the files to keep unit tests fixed on different platforms
        if self.data_type != "MD":
            self.infiles = sorted(self.indir.iterdir())
        else:
            self.infiles = self.indir
        self.data_list: list[Data] = []
        self.logger = get_logger("PointCloudBuilder", level=log_level)
        self._collect_data = collect_data
        self.add_true_edges = add_true_edges
        self.pt_threshold_for_truth_edges = pt_threshold_for_truth_edges
        self.connect_all_track_hits = connect_all_track_hits
        self.pd_detector, self._detector = ecf.load_detector(Path(detector_config))

    @staticmethod
    def calc_eta(r: np.ndarray, z: np.ndarray) -> np.ndarray:
        """Compute pseudorapidity (spatial)."""
        theta = np.arctan2(r, z)
        return -np.log(np.tan(theta / 2.0))

    @abstractmethod
    def read_event(self, event_id: int) -> pd.DataFrame:
        """Read a single event from the dataset"""

    @abstractmethod
    def process_event(self, event_id: int):
        pass

    def append_features(
        self,
        hits: pd.DataFrame,
    ) -> pd.DataFrame:
        """Add additional features to the hits dataframe and return it."""

        hits["r"] = np.sqrt(hits.x**2 + hits.y**2)
        hits["phi"] = np.arctan2(hits.y, hits.x)
        hits["eta_rz"] = self.calc_eta(hits.r, hits.z)
        hits["u"] = hits["x"] / (hits["x"] ** 2 + hits["y"] ** 2)
        hits["v"] = hits["y"] / (hits["x"] ** 2 + hits["y"] ** 2)
        return hits

    def append_cell_features(
        self, hits: pd.DataFrame, cells: pd.DataFrame
    ) -> pd.DataFrame:
        """This method works for TrackML and CMS_MC but not MD"""
        if isinstance(self, (TrackMLPointCloudBuilder, CMSPointCloudBuilder)):
            # Implementation for TrackML and CMS_MC
            pass
        else:
            err_message = (
                f"This method is not implemented for {self.__class__.__name__}"
            )
            raise NotImplementedError(err_message)

        # CMS data has a faster path since cluster info is already in hits
        if self.data_type == "CMS_MC":
            # For CMS, we already have cluster_size_col/row and charge_frac in hits
            # Plus detector properties (pitch, thickness, rotations) merged in
            return ecf.augment_hit_features_cms(hits, detector_df=self.pd_detector)

        # TrackML path - use cells to compute charge_frac
        cells_agg = cells.groupby(["hit_id"]).agg(
            charge_sum=pd.NamedAgg(column="value", aggfunc="sum"),
            channel_counts=pd.NamedAgg(column="value", aggfunc="size"),
        )
        cells_agg["charge_frac"] = cells_agg.charge_sum / cells_agg.channel_counts
        hits = pd.merge(hits, cells_agg, on="hit_id", how="left")

        return ecf.augment_hit_features(hits, cells, detector_proc=self._detector)

    def get_truth_edge_index(
        self,
        hits: pd.DataFrame,
        pdg_id_to_exclude: np.ndarray = []
    ) -> np.ndarray:
        """Connect all hits belonging to a given particle.

        WARNING: This creates a complete graph for each particle (all pairs of hits).
        For particles with many hits, this creates O(n^2) edges and can be very slow.

        Args:
            hits: DataFrame containing hits with particle_id and pt columns
            pdg_id_to_exclude: Array of particle IDs to exclude from edges

        Returns:
            Edge index array of shape (2, num_edges) with indices referring to original df
        """
        # Filter hits: exclude noise (particle_id == 0), apply pt threshold, and exclude specified pdg_ids
        exclude_mask = (
            ~hits.particle_id.isin(pdg_id_to_exclude)
            if len(pdg_id_to_exclude) > 0
            else pd.Series(True, index=hits.index)
        )
        selections = (
            (hits.particle_id != 0)
            & (hits.pt > self.pt_threshold_for_truth_edges)
            & exclude_mask
        )
        filtered_hits = hits[selections]

        edges = []
        for pid, group in filtered_hits.groupby('particle_id'):
            if len(group) < 2:
                continue

            if self.connect_all_track_hits:
                # Connect all hits within each track - indices refer to original df
                indices = group.index.values  # Original df indices
                # For large numbers of hits per particle, this is O(n^2)
                edges.extend(itertools.combinations(indices, 2))
            else:
                # Connect subsequent hits when ordered in r,z - indices refer to input hits df
                # Sort by r, then z to get ordered sequence
                group_sorted = group.sort_values(['r', 'z'])
                indices = group_sorted.index.values  # Original df indices
                # Connect subsequent hits in the ordered sequence (vectorized)
                n = len(indices)
                if n > 1:
                    edges.extend(zip(indices[:-1], indices[1:]))

        return np.array(edges).T if edges else np.zeros((2, 0), dtype=np.int64)

    def save_output_file(self, name: str, hits: pd.DataFrame):
        # Check for NaN and inf values in all critical columns before creating PyG data
        # Determine layer field
        layer_field = "layer" if "layer" in hits.columns else "layer_id"

        # Define all critical columns that will be used in PyG data
        critical_columns = [
            layer_field,
            "particle_id",
            "pt",
            "reconstructable",
            "sector",
            "eta_pt",
            "n_hits",
            "n_layers_hit",
        ]

        # Check feature columns for NaN
        nan_cols = []
        for col in self.feature_names:
            if col in hits.columns and hits[col].isna().any():
                nan_count = hits[col].isna().sum()
                nan_cols.append(f"{col} ({nan_count} NaNs)")

        # Check critical columns for NaN
        for col in critical_columns:
            if col in hits.columns and hits[col].isna().any():
                nan_count = hits[col].isna().sum()
                nan_cols.append(f"{col} ({nan_count} NaNs)")

        # Check feature columns for inf
        inf_cols = []
        for col in self.feature_names:
            if col in hits.columns:
                # Check for inf values (only for numeric columns)
                if np.issubdtype(hits[col].dtype, np.number):
                    inf_mask = np.isinf(hits[col])
                    if inf_mask.any():
                        inf_count = inf_mask.sum()
                        inf_cols.append(f"{col} ({inf_count} infs)")

        # Check critical columns for inf
        for col in critical_columns:
            if col in hits.columns:
                # Check for inf values (only for numeric columns)
                if np.issubdtype(hits[col].dtype, np.number):
                    inf_mask = np.isinf(hits[col])
                    if inf_mask.any():
                        inf_count = inf_mask.sum()
                        inf_cols.append(f"{col} ({inf_count} infs)")

        # Report errors if any NaN or inf values found
        if nan_cols or inf_cols:
            self.logger.error("FATAL ERROR: Found NaN/inf values in output data")
            if nan_cols:
                self.logger.error("Columns with NaNs: %s", ", ".join(nan_cols))
            if inf_cols:
                self.logger.error("Columns with infs: %s", ", ".join(inf_cols))

            # Show sample rows with NaNs or infs
            all_check_cols = list(self.feature_names) + critical_columns
            existing_cols = [c for c in all_check_cols if c in hits.columns]

            # Create mask for rows with NaN or inf
            bad_mask = hits[existing_cols].isna().any(axis=1)
            for col in existing_cols:
                if np.issubdtype(hits[col].dtype, np.number):
                    bad_mask |= np.isinf(hits[col])

            if bad_mask.any():
                self.logger.error("Sample rows with NaN/inf:\n%s", hits[bad_mask].head(10))

            error_parts = []
            if nan_cols:
                error_parts.append(f"NaNs in: {', '.join(nan_cols)}")
            if inf_cols:
                error_parts.append(f"infs in: {', '.join(inf_cols)}")

            msg = (
                f"Cannot save data with NaN/inf values. Found {'; '.join(error_parts)}. "
                "This is a critical error - all output data must be finite and complete."
            )
            raise ValueError(msg)

        pyg_data = self.to_pyg_data(hits)
        outfile = self.outdir / name
        if self.write_output:
            torch.save(pyg_data, outfile)
        self.logger.debug("wrote %s", str(outfile))

        if self.return_data:
            return pyg_data
        for var in list(locals().keys()):  # Use list() to avoid RuntimeError
            del locals()[var]  # Deleting variable from local scope

        return None

    def to_pyg_data(self, hits: pd.DataFrame) -> Data:
        """Build the output data structure"""
        layer_field = "layer" if "layer" in hits.columns else "layer_id"

        return Data(
            x=torch.tensor(
                hits[self.feature_names].to_numpy() / self.feature_scale,
                dtype=torch.float32,
            ),
            edge_index=self._get_edge_index(hits, [211, -211]),
            y=torch.zeros(0).float(),
            layer=torch.tensor(hits[layer_field].values).long(),
            particle_id=torch.tensor(hits["particle_id"].values).long(),
            pt=torch.tensor(hits["pt"].values).float(),
            reconstructable=torch.tensor(hits["reconstructable"].values).long(),
            sector=torch.tensor(hits["sector"].values).long(),
            eta=torch.tensor(hits["eta_pt"].values).float(),
            n_hits=torch.tensor(hits["n_hits"].values).long(),
            n_layers_hit=torch.tensor(hits["n_layers_hit"].values).long(),
        )

    def process(self, start: int | None = None, stop: int | None = None):
        """Process input files from self.input_files and write output files to
        self.output_files

        Args:
            start: index of first file to process
            stop: index of last file to process (or None). Can be higher than total
                number of files.
        Returns:
        """
        if start is None:
            start = 0
        if stop is None:
            stop = len(self.prefixes)
        for event_num in range(start, stop):
            self.process_event(event_num)

    def collect_measurements(self, hits: pd.DataFrame, event_id: int):
        n_particles = len(np.unique(hits.particle_id.to_numpy()))
        n_hits = len(hits)
        n_noise = len(hits[hits.particle_id == 0])

        self.stats[event_id] = {
            "n_hits": n_hits,
            "n_particles": n_particles,
            "n_noise": n_noise,
        }

        self.logger.debug("Output statistics: %s", self.stats[event_id])

    def _get_edge_index(self, hits: pd.DataFrame, pdg_id_to_exclude: np.ndarray = []) -> torch.Tensor:
        if self.add_true_edges:
            edges = torch.tensor(
                self.get_truth_edge_index(
                    hits,
                    pdg_id_to_exclude
                )
            ).long()
        else:
            edges = torch.zeros((2, 0)).long()
        return edges

    @staticmethod
    def append_n_layers_hit(hits: pd.DataFrame):
        pid_layer_count = (
            hits.groupby("particle_id")
            .agg(n_hits=("particle_id", "size"), n_layers_hit=("layer_id", "nunique"))
            .reset_index()
        )

        return hits.merge(pid_layer_count, on="particle_id", how="left")


class TrackMLPointCloudBuilder(BasePointCloudBuilder):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        suffix = "-hits.csv.gz"
        for p in self.infiles:
            if p.name.endswith(suffix):
                prefix = p.name.replace(suffix, "")
                evtid = int(prefix[-9:])
                for s in range(self.n_sectors):
                    key = f"data{evtid}_s{s}.pt"
                    self.exists[key] = key in self.outfiles
                self.prefixes.append(prefix)

    @staticmethod
    def load_trackml_event(
        base_path: Path, event: str = "event000000001", suffix: str = ".csv.gz"
    ):
        def load(name):
            return pd.read_csv(
                base_path / (f"{event}-{name}{suffix}"), header=0, index_col=False
            )

        cells = load("cells")
        hits = load("hits")
        truth = load("truth")
        particles = load("particles")

        return hits, particles, truth, cells

    def read_event(
        self, event_id: int, ignore_loading_errors: bool = False
    ) -> pd.DataFrame:
        """Read a single event from the dataset.

        Args:
            event_id: The ID of the event to read

        Returns:
            DataFrame containing the hits data
        """
        prefix = self.prefixes[event_id]
        try:
            hits, particles, truth, cells = self.load_trackml_event(self.indir, prefix)
        except Exception:
            if ignore_loading_errors:
                self.logger.error("Error loading event %d", prefix)
                self.logger.error(traceback.format_exc())
            raise

        hits = self.restrict_to_subdetectors(hits)
        hits = hits.dropna(subset="layer")

        cells = cells[cells.hit_id.isin(hits.hit_id)].copy()
        # handle noise
        truth_noise = truth[["hit_id", "particle_id"]][truth.particle_id == 0]
        truth_noise["pt"] = 0
        truth_noise["eta_pt"] = 0  # Set eta_pt to 0 for noise particles
        particles["pt"] = np.sqrt(particles.px**2 + particles.py**2)
        particles["eta_pt"] = self.calc_eta(particles.pt, particles.pz)

        # Fix NaN and inf values in eta_pt (can occur for pt=0 or pz=0)
        if particles["eta_pt"].isna().any() or np.isinf(particles["eta_pt"]).any():
            particles["eta_pt"] = particles["eta_pt"].replace([np.inf, -np.inf], np.nan).fillna(0)

        truth = truth[["hit_id", "particle_id"]].merge(
            particles[["particle_id", "pt", "eta_pt", "q", "vx", "vy"]],
            on="particle_id",
        )

        # optionally add noise
        if not self.remove_noise:
            truth = pd.concat([truth, truth_noise])

        hits = self.append_cell_features(hits, cells)
        hits = self.append_features(hits)

        hits = hits.merge(truth[["hit_id", "particle_id", "pt", "eta_pt"]], on="hit_id")

        # append volume labels as one-hot features to X
        volume_labels = ["V7", "V8", "V9", "V12", "V13", "V14", "V16", "V17", "V18"]
        for v in volume_labels:
            hits[v] = (hits.volume_id == int(v[1:])).astype(int)

        return hits

    def restrict_to_subdetectors(self, hits: pd.DataFrame) -> pd.DataFrame:
        """Rename (volume, layer) pairs with an integer label. If only pixel det, subset data"""
        pixel_barrel = [(8, 2), (8, 4), (8, 6), (8, 8)]
        pixel_LEC = [(7, 14), (7, 12), (7, 10), (7, 8), (7, 6), (7, 4), (7, 2)]
        pixel_REC = [(9, 2), (9, 4), (9, 6), (9, 8), (9, 10), (9, 12), (9, 14)]

        if self.pixel_only:
            allowed_layers = pixel_barrel + pixel_REC + pixel_LEC
            allowed_layers_set = set(allowed_layers)
        else:
            allowed_layers_set = set(
                zip(hits["volume_id"].values, hits["layer_id"].values)
            )

        # Find unique & sorted layers (only those that exist in data)
        existing_layers = set(zip(hits["volume_id"], hits["layer_id"]))
        available_layers = sorted(existing_layers & allowed_layers_set)

        # Make a mapping: (volume_id, layer_id) -> layer index
        layer_map = {(vol, lay): idx for idx, (vol, lay) in enumerate(available_layers)}
        # Create a new column of tuples (volume_id, layer_id)
        layer_keys = list(zip(hits["volume_id"].values, hits["layer_id"].values))

        # Map those to new layer indices using vectorized approach
        hits["layer"] = pd.Series(layer_keys).map(layer_map)

        # Drop hits that weren't in available layers (i.e. got NaN)
        hits = hits.dropna(subset=["layer"]).copy()
        hits["layer"] = hits["layer"].astype(int)

        return hits

    def sector_hits(
        self,
        hits: pd.DataFrame,
        sector_id: int,
    ) -> pd.DataFrame:
        """Break an event into (optionally) extended sectors."""

        # build sectors in each 2*np.pi/self.n_sectors window
        theta = np.pi / self.n_sectors
        slope = np.arctan(theta)
        hits["ur"] = hits["u"] * np.cos(2 * sector_id * theta) - hits["v"] * np.sin(
            2 * sector_id * theta
        )
        hits["vr"] = hits["u"] * np.sin(2 * sector_id * theta) + hits["v"] * np.cos(
            2 * sector_id * theta
        )
        sector = hits[
            ((hits.vr > -slope * hits.ur) & (hits.vr < slope * hits.ur) & (hits.ur > 0))
        ]

        particle_id_counts = hits[["particle_id", "n_layers_hit"]]
        # assign when the majority of the particle's hits are in a sector
        particle_id_sectors = collections.defaultdict(lambda: -1)
        for pid in np.unique(sector.particle_id.to_numpy()):
            if pid == 0:
                continue
            hits_in_sector = len(sector[sector.particle_id == pid])
            hits_for_pid = particle_id_counts[particle_id_counts["particle_id"] == pid]
            if (hits_in_sector / len(hits_for_pid)) >= 0.5:
                particle_id_sectors[pid] = sector_id

        lower_bound = -self.sector_ds * slope * hits.ur - self.sector_di
        upper_bound = self.sector_ds * slope * hits.ur + self.sector_di
        extended_sector = hits[
            ((hits.vr > lower_bound) & (hits.vr < upper_bound) & (hits.ur > 0))
        ]

        extended_sector["sector"] = extended_sector["particle_id"].map(
            particle_id_sectors
        )

        measurements = {}
        if self.measurement_mode:
            measurements["n_hits"] = len(sector)
            measurements["n_hits_ext"] = len(extended_sector)
            if len(sector) > 0:
                measurements["n_hits_ratio"] = len(extended_sector) / len(sector)
            else:
                measurements["n_hits_ratio"] = 0

            measurements["n_unique_pids"] = len(
                np.unique(extended_sector.particle_id.to_numpy())
            )

            majority_contained = []
            for pid in np.unique(extended_sector.particle_id.to_numpy()):
                if pid == 0:
                    continue
                group = hits[hits.particle_id == pid]
                in_sector = (
                    (group.vr < slope * group.ur)
                    & (group.vr > -slope * group.ur)
                    & (group.pt >= self.thld)
                )
                n_total = len(
                    particle_id_counts[particle_id_counts["particle_id"] == pid]
                )

                if sum(in_sector) / n_total < 0.5:
                    continue

                in_ext_sector = (
                    (group.vr < (self.sector_ds * slope * group.ur + self.sector_di))
                    & (group.vr > (-self.sector_ds * slope * group.ur - self.sector_di))
                    & (group.pt > self.thld)
                )
                majority_contained.append(sum(in_ext_sector) == n_total)

            def zero_div(x, y):
                return x / y if y != 0 else 0

            efficiency = zero_div(sum(majority_contained), len(majority_contained))
            measurements["majority_contained"] = efficiency
            self.measurements.append(measurements)

        return extended_sector

    def get_measurements(self) -> dict[str, float]:
        measurements = pd.DataFrame(self.measurements)
        means = measurements.mean()
        stds = measurements.std()
        output = {}
        for var in means.index:
            output[var] = means[var]
            output[var + "_err"] = stds[var]
        return output

    def process_event(self, event_id: int, ignore_loading_errors=False):
        f = self.prefixes[event_id]
        evtid = int(f[-9:])
        hits = self.read_event(event_id, ignore_loading_errors)
        hits = self.append_n_layers_hit(hits)
        hits["reconstructable"] = (hits["n_layers_hit"] >= 3) & (
            hits["particle_id"] > 0
        )

        if self.n_sectors > 1:
            return self._process_sectors(hits, evtid)

        name = f"data{evtid}_s0.pt"
        if self.exists[name] and not self.redo:
            self.logger.debug("skipping %s", name)
            return None
        hits["sector"] = 0
        return self.save_output_file(name, hits)

    def _process_sectors(self, hits: pd.DataFrame, evtid: int):
        sector_list = []
        n_sector_hits = 0
        n_sector_particles = 0

        for s in range(self.n_sectors):
            name = f"data{evtid}_s{s}.pt"
            if self.exists[name] and not self.redo:
                self.logger.debug("skipping %s", name)
                continue

            sector = self.sector_hits(hits, s)
            sector_list.append(sector)
            n_sector_hits += len(sector)
            n_sector_particles += len(np.unique(sector.particle_id.to_numpy()))
            self.save_output_file(name, sector)

        self.stats[evtid] = {
            "n_sector_hits": n_sector_hits,
            "n_sector_particles": n_sector_particles,
        }

        if self.measurement_mode:
            measurements = pd.DataFrame(self.measurements)
            means = measurements.mean()
            stds = measurements.std()
            for var in stds.index:
                _ = f"{var}: {means[var]:.4f}+/-{stds[var]:.4f}"
                self.logger.debug(_)

        return sector_list


class CMSPointCloudBuilder(BasePointCloudBuilder):
    def __init__(self: str, apply_quality_cuts: bool = True, **kwargs):
        # Set CMS-specific features including covariance matrix if not provided
        if "feature_names" not in kwargs:
            kwargs["feature_names"] = CMS_FEATURES
        if "feature_scale" not in kwargs:
            kwargs["feature_scale"] = _CMS_FEATURE_SCALE
        super().__init__(**kwargs)
        self.ntuple = None
        self.apply_quality_cuts = apply_quality_cuts

    def process_event(self, evt_num):
        hits, cells = self.read_event(evt_num)

        # Apply quality cuts if requested
        if self.apply_quality_cuts:
            hits = hits[
                (
                    ((hits["cluster_size_col"] < 4) & (hits["det"] == "strip"))
                    | ((hits["charge_frac"] > 0.5) & (hits["det"] == "pixel"))
                )
            ]

        if self.pixel_only:
            hits = hits[hits["det"] == "pixel"]

        # fake particles are -1 here, was 0 in trackml
        # here, background hits don't have a pid, so assign one by grouping on pt
        # hits = self.assign_background_track_ids(hits)

        hits = self.append_cell_features(hits, cells)
        hits = self.append_features(hits)
        hits = self.append_n_layers_hit(hits)

        hits["reconstructable"] = hits["n_layers_hit"] >= 3
        
        # Use sectorization if n_sectors > 1
        if self.n_sectors > 1:
            return self._process_sectors(hits, evt_num)
        
        # No sectorization - single sector
        hits["sector"] = 0
        out_file_name = f"data_{evt_num}_s0.pt"
        return self.save_output_file(out_file_name, hits)
    
    def sector_hits(
        self,
        hits: pd.DataFrame,
        sector_id: int,
    ) -> pd.DataFrame:
        """Break a CMS event into (optionally) extended sectors.
        
        Similar to TrackML sectorization, divides the detector in phi using u/v coordinates.
        """
        
        # build sectors in each 2*np.pi/self.n_sectors window
        theta = np.pi / self.n_sectors
        slope = np.arctan(theta)
        
        # Rotate hits into sector coordinate system
        hits["ur"] = hits["u"] * np.cos(2 * sector_id * theta) - hits["v"] * np.sin(
            2 * sector_id * theta
        )
        hits["vr"] = hits["u"] * np.sin(2 * sector_id * theta) + hits["v"] * np.cos(
            2 * sector_id * theta
        )
        
        # Select hits within the sector wedge
        sector = hits[
            ((hits.vr > -slope * hits.ur) & (hits.vr < slope * hits.ur) & (hits.ur > 0))
        ]
        
        # Count hits per particle for sector assignment
        particle_id_counts = hits[["particle_id", "n_layers_hit"]]
        
        # Assign particles to sectors when majority of hits are in that sector
        particle_id_sectors = collections.defaultdict(lambda: -1)
        for pid in np.unique(sector.particle_id.to_numpy()):
            if pid == 0 or pid == -1:  # Skip noise (CMS uses -1 for fake)
                continue
            hits_in_sector = len(sector[sector.particle_id == pid])
            hits_for_pid = particle_id_counts[particle_id_counts["particle_id"] == pid]
            if len(hits_for_pid) > 0 and (hits_in_sector / len(hits_for_pid)) >= 0.5:
                particle_id_sectors[pid] = sector_id
        
        # Create extended sector with boundary margins
        lower_bound = -self.sector_ds * slope * hits.ur - self.sector_di
        upper_bound = self.sector_ds * slope * hits.ur + self.sector_di
        extended_sector = hits[
            ((hits.vr > lower_bound) & (hits.vr < upper_bound) & (hits.ur > 0))
        ]
        
        # Assign sector labels to hits based on particle assignment
        extended_sector["sector"] = extended_sector["particle_id"].map(
            particle_id_sectors
        )
        
        # Collect measurements if in measurement mode
        if self.measurement_mode:
            measurements = {
                "n_hits": len(sector),
                "n_hits_ext": len(extended_sector),
                "n_hits_ratio": len(extended_sector) / len(sector) if len(sector) > 0 else 0,
            }
            self.measurements.append(measurements)
        
        return extended_sector
    
    def _process_sectors(self, hits: pd.DataFrame, evtid: int):
        """Process all sectors for a CMS event."""
        sector_list = []
        n_sector_hits = 0
        n_sector_particles = 0
        
        for s in range(self.n_sectors):
            name = f"data_{evtid}_s{s}.pt"
            
            # Check if file exists (not in self.exists dict for CMS)
            output_path = self.outdir / name
            if output_path.exists() and not self.redo:
                self.logger.debug("skipping %s", name)
                continue
            
            sector = self.sector_hits(hits, s)
            sector_list.append(sector)
            n_sector_hits += len(sector)
            # Count unique non-noise particles
            unique_particles = np.unique(sector.particle_id.to_numpy())
            n_sector_particles += len([p for p in unique_particles if p > 0])
            self.save_output_file(name, sector)
        
        self.stats[evtid] = {
            "n_sector_hits": n_sector_hits,
            "n_sector_particles": n_sector_particles,
        }
        
        if self.measurement_mode:
            measurements = pd.DataFrame(self.measurements)
            means = measurements.mean()
            stds = measurements.std()
            for var in stds.index:
                log_msg = f"{var}: {means[var]:.4f}+/-{stds[var]:.4f}"
                self.logger.debug(log_msg)
        
        return sector_list

    def read_event(self, evt_num):
        # the event numbering in each file starts from zero
        file_evt_num = evt_num - int(evt_num / 500) * 500
        if evt_num % 500 == 0 or self.ntuple is None:
            self.ntuple = self.load_new_cms_mc_file(evt_num)
            subdir = Path(f"part_{int(evt_num/1000)}")
            self.outdir = self.initial_outdir / subdir
        self.outdir.mkdir(parents=True, exist_ok=True)

        # Use the new data structure with trackingNtuple/tree;2
        tree = self.ntuple["trackingNtuple/tree"]

        # Read the event data using the new structure
        hits_df = self.build_hit_truth_dataframe_from_tree(tree, file_evt_num)
        return hits_df, []

    def load_new_cms_mc_file(self, evt_num):
        """Load CMS MC file based on event number.

        Files are named like cms_mc_0_500.root, cms_mc_500_1000.root, etc.
        Each file contains 500 events.
        """
        # Calculate file start (rounded down to nearest 500)
        file_start = (evt_num // 500) * 500
        file_end = file_start + 500
        file_name = f"cms_mc_{file_start}_{file_end}.root"
        self.logger.debug("Loading CMS MC file: %s", file_name)
        return uproot.open(self.indir / file_name)

    def build_hit_truth_dataframe_from_tree(self, tree, evt=0):
        """Build hit truth dataframe from the new ROOT file structure"""

        # Load all event data at once
        event_data = self._load_event_data(tree, evt)

        # Process hits for both detector types
        hits_dfs = []

        # Process pixel hits
        pix_df = self._process_pixel_hits(event_data)
        if len(pix_df) > 0:
            hits_dfs.append(pix_df)

        # Process strip hits
        strip_df = self._process_strip_hits(event_data)
        if len(strip_df) > 0:
            hits_dfs.append(strip_df)

        # Concatenate DataFrames (much faster than converting to/from dicts)
        hits_df = pd.concat(hits_dfs, ignore_index=True) if hits_dfs else pd.DataFrame()

        # Add computed features
        hits_df = self._add_computed_features(hits_df)

        # Map column names for compatibility
        hits_df = self._map_column_names(hits_df)
        len_original_hits = len(hits_df)
        # Merge detector properties directly into hits (for CMS with large module IDs)
        detector = self.pd_detector.copy()
        # For CMS, merge to get volume_id and detector properties
        # In ROOT file: module_id = pix_detId/ph2_detId (corresponds to raw_id in detector)
        #               layer_id = pix_layer/ph2_layer
        # In detector CSV: module_id comes from raw_id (already renamed in load_detector)
        # We merge on BOTH module_id (detId) and layer_id
        detector_cols = [
            "module_id",
            "layer_id",
            "volume_id",
            "pitch_u",
            "pitch_v",
            "module_t",
            "rot_xu",
            "rot_xv",
            "rot_xw",
            "rot_yu",
            "rot_yv",
            "rot_yw",
            "rot_zu",
            "rot_zv",
            "rot_zw",
        ]
        # Only include columns that exist in detector
        detector_cols = [c for c in detector_cols if c in detector.columns]

        # Check if (module_id, layer_id) pairs in hits exist in detector
        hits_keys = set(zip(hits_df["module_id"], hits_df["layer_id"]))
        detector_keys = set(zip(detector["module_id"], detector["layer_id"]))
        missing_keys = hits_keys - detector_keys
        if missing_keys:
            self.logger.warning(
                "Found %d (module_id, layer_id) pairs in hits not in detector",
                len(missing_keys),
            )
            self.logger.warning("Sample missing pairs: %s", list(missing_keys)[:10])

        # Optimize merge by setting multi-index on detector - much faster than merge on columns
        detector_indexed = detector[detector_cols].set_index(["module_id", "layer_id"])
        hits_df = hits_df.join(
            detector_indexed, on=["module_id", "layer_id"], how="left"
        )
        assert (
            len(hits_df) == len_original_hits
        ), "Number of hits changed after merging with detector"

        hits_df["eta_pt"] = self.calc_eta(hits_df.pt, hits_df.pz)

        # Fix NaN and inf values in eta_pt - replace with 0
        if hits_df["eta_pt"].isna().any() or np.isinf(hits_df["eta_pt"]).any():
            n_nan_eta = hits_df["eta_pt"].isna().sum()
            n_inf_eta = np.isinf(hits_df["eta_pt"]).sum()
            # Replace both NaN and inf with 0
            hits_df["eta_pt"] = hits_df["eta_pt"].replace([np.inf, -np.inf], np.nan).fillna(0)
            self.logger.info(
                "Replaced %d NaN and %d inf values in eta_pt with 0",
                n_nan_eta,
                n_inf_eta,
            )

        # Check for NaN values in important columns and raise error for debugging
        important_cols = ["leta", "lphi", "lx", "ly", "lz", "geta", "gphi"]
        existing_important_cols = [c for c in important_cols if c in hits_df.columns]
        if existing_important_cols:
            nan_mask = hits_df[existing_important_cols].isna().any(axis=1)
            if nan_mask.any():
                n_nan = nan_mask.sum()
                self.logger.error(
                    "Found %d/%d hits with NaN angle features", n_nan, len(hits_df)
                )
                # Show available ID columns for debugging
                id_cols = [
                    c
                    for c in [
                        "module_id",
                        "layer_id",
                        "volume_id",
                        "subdet",
                        "local_module",
                    ]
                    if c in hits_df.columns
                ]
                self.logger.error(
                    "Sample NaN hits:\n%s",
                    hits_df[nan_mask][id_cols + existing_important_cols[:3]].head(),
                )

                # Check which detector properties are missing
                detector_props = ["pitch_u", "pitch_v", "module_t", "rot_xu"]
                existing_props = [c for c in detector_props if c in hits_df.columns]
                if existing_props:
                    self.logger.error(
                        "Detector properties in NaN hits:\n%s",
                        hits_df[nan_mask][existing_props].head(),
                    )

                msg = f"Found {n_nan} hits with NaN angle features. Need to debug why detector merge failed."
                raise ValueError(msg)

        return hits_df

    def _load_event_data(self, tree, evt):
        """Load all event data from tree using fast awkward array operations"""
        import numpy as np

        # Define all columns we need (including covariance matrix)
        used_cols = [
            "sim_px",
            "sim_py",
            "sim_pz",
            "sim_q",
            "sim_pdgId",
            "simhit_simTrkIdx",
            "simhit_hitType",
            "trk_pt",
            "trk_eta",
            "trk_phi",
            "trk_nChi2",
            "trk_ndof",
            "trk_simTrkIdx",
            # Pixel columns
            "pix_x",
            "pix_y",
            "pix_z",
            "pix_trkIdx",
            "pix_simHitIdx",
            "pix_chargeFraction",
            "pix_clustSizeCol",
            "pix_clustSizeRow",
            "pix_xx",
            "pix_xy",
            "pix_yy",
            "pix_yz",
            "pix_zz",
            "pix_zx",
            "pix_subdet",
            "pix_layer",
            "pix_module",
            "pix_detId",
            # Strip columns
            "ph2_x",
            "ph2_y",
            "ph2_z",
            "ph2_trkIdx",
            "ph2_simHitIdx",
            "ph2_xx",
            "ph2_xy",
            "ph2_yy",
            "ph2_yz",
            "ph2_zz",
            "ph2_zx",
            "ph2_clustSize",
            "ph2_subdet",
            "ph2_layer",
            "ph2_module",
            "ph2_detId",
        ]

        # OPTIMIZED: Load with TrivialExecutor for faster single-event loading
        t = tree.arrays(
            used_cols,
            library="ak",
            entry_start=evt,
            entry_stop=evt + 1,
            decompression_executor=uproot.source.futures.TrivialExecutor(),
            interpretation_executor=uproot.source.futures.TrivialExecutor(),
        )

        # Extract event data (index 0 since we loaded only 1 event)
        # Convert to numpy arrays for faster processing
        return {
            # Sim tracks
            "sim_px": np.array(t.sim_px[0]),
            "sim_py": np.array(t.sim_py[0]),
            "sim_pz": np.array(t.sim_pz[0]),
            "sim_q": np.array(t.sim_q[0]),
            "sim_pdgId": np.array(t.sim_pdgId[0]),
            # Sim hits
            "simhit_simTrkIdx": np.array(t.simhit_simTrkIdx[0]),
            "simhit_hitType": np.array(
                ak.fill_none(
                    ak.flatten(ak.pad_none(t.simhit_hitType[0], 1, clip=True)), 0
                )
            ),
            # Reco tracks
            "trk_pt": np.array(t.trk_pt[0]),
            "trk_eta": np.array(t.trk_eta[0]),
            "trk_phi": np.array(t.trk_phi[0]),
            "trk_chi2": np.array(t.trk_nChi2[0]),
            "trk_ndof": np.array(t.trk_ndof[0]),
            "trk_simTrkIdx": np.array(
                ak.fill_none(
                    ak.flatten(ak.pad_none(t.trk_simTrkIdx[0], 1, clip=True)), -1
                )
            ),
            # Pixel data
            "pix_x": np.array(t.pix_x[0]),
            "pix_y": np.array(t.pix_y[0]),
            "pix_z": np.array(t.pix_z[0]),
            "pix_trkIdx": t.pix_trkIdx[0],  # Keep jagged
            "pix_simHitIdx": t.pix_simHitIdx[0],  # Keep jagged
            "pix_chargeFrac": np.array(
                ak.fill_none(
                    ak.flatten(ak.pad_none(t.pix_chargeFraction[0], 1, clip=True)), 0
                )
            ),
            "pix_sizeCol": np.array(t.pix_clustSizeCol[0]),
            "pix_sizeRow": np.array(t.pix_clustSizeRow[0]),
            # Covariance matrix
            "pix_xx": np.array(t.pix_xx[0]),
            "pix_xy": np.array(t.pix_xy[0]),
            "pix_yy": np.array(t.pix_yy[0]),
            "pix_yz": np.array(t.pix_yz[0]),
            "pix_zz": np.array(t.pix_zz[0]),
            "pix_zx": np.array(t.pix_zx[0]),
            # IDs
            "pix_subdet": np.array(t.pix_subdet[0]),
            "pix_layer": np.array(t.pix_layer[0]),
            "pix_module": np.array(t.pix_module[0]),
            "pix_detId": np.array(t.pix_detId[0]),
            # Strip data
            "ph2_x": np.array(t.ph2_x[0]),
            "ph2_y": np.array(t.ph2_y[0]),
            "ph2_z": np.array(t.ph2_z[0]),
            "ph2_trkIdx": t.ph2_trkIdx[0],  # Keep jagged
            "ph2_simHitIdx": t.ph2_simHitIdx[0],  # Keep jagged
            # Covariance matrix
            "ph2_xx": np.array(t.ph2_xx[0]),
            "ph2_xy": np.array(t.ph2_xy[0]),
            "ph2_yy": np.array(t.ph2_yy[0]),
            "ph2_yz": np.array(t.ph2_yz[0]),
            "ph2_zz": np.array(t.ph2_zz[0]),
            "ph2_zx": np.array(t.ph2_zx[0]),
            "ph2_clustSize": np.array(t.ph2_clustSize[0]),
            # IDs
            "ph2_subdet": np.array(t.ph2_subdet[0]),
            "ph2_layer": np.array(t.ph2_layer[0]),
            "ph2_module": np.array(t.ph2_module[0]),
            "ph2_detId": np.array(t.ph2_detId[0]),
        }

    def _process_pixel_hits(self, data):
        """Process pixel hits - one row per reco hit (not per sim hit)"""
        import numpy as np
        import pandas as pd

        n_hits = len(data["pix_x"])
        if n_hits == 0:
            return pd.DataFrame()

        # Extract first sim hit and track index for each reco hit (vectorized)
        # Pad jagged arrays to ensure at least 1 element, take first, fill None with -1
        first_simhit = np.array(
            ak.fill_none(ak.pad_none(data["pix_simHitIdx"], 1, clip=True)[:, 0], -1),
            dtype=np.int32,
        )
        first_trkidx = np.array(
            ak.fill_none(ak.pad_none(data["pix_trkIdx"], 1, clip=True)[:, 0], -1),
            dtype=np.int32,
        )

        # CRITICAL: Get sim particle ID from SIMHIT ONLY, NOT from reconstructed tracks
        # This ensures particle_id is pure simulation truth, independent of reconstruction
        simtrk_idx = np.where(
            first_simhit >= 0, data["simhit_simTrkIdx"][np.maximum(first_simhit, 0)], -1
        )
        # Only keep valid if sim hit was valid
        simtrk_idx = np.where(first_simhit >= 0, simtrk_idx, -1)

        # Build DataFrame - one row per reco hit
        pix_df = pd.DataFrame(
            {
                "det": "pixel",
                "hit_idx": np.arange(n_hits),
                "trk_idx": first_trkidx,
                "x": data["pix_x"],
                "y": data["pix_y"],
                "z": data["pix_z"],
                "frac": data["pix_chargeFrac"],
                "cluster_size_col": data["pix_sizeCol"],
                "cluster_size_row": data["pix_sizeRow"],
                # Covariance matrix
                "xx": data["pix_xx"],
                "xy": data["pix_xy"],
                "yy": data["pix_yy"],
                "yz": data["pix_yz"],
                "zz": data["pix_zz"],
                "zx": data["pix_zx"],
                # IDs
                # Note: detId corresponds to raw_id in detector CSV (renamed to module_id)
                # We merge on detId (as module_id) and layer_id
                "module_id": data["pix_detId"].astype(np.int64),
                "layer_id": data["pix_layer"],
                "subdet": data["pix_subdet"],
                "local_module": data["pix_module"],
            }
        )

        # Add sim truth (with safe indexing)
        pix_df["simtrk_idx"] = simtrk_idx
        safe_simhit = np.maximum(first_simhit, 0)
        safe_simtrk = np.maximum(simtrk_idx, 0)

        pix_df["simhit_hitType"] = np.where(
            first_simhit >= 0, data["simhit_hitType"][safe_simhit], 0
        )
        pix_df["sim_px"] = np.where(simtrk_idx >= 0, data["sim_px"][safe_simtrk], 0.0)
        pix_df["sim_py"] = np.where(simtrk_idx >= 0, data["sim_py"][safe_simtrk], 0.0)
        pix_df["sim_pz"] = np.where(simtrk_idx >= 0, data["sim_pz"][safe_simtrk], 0.0)
        pix_df["sim_q"] = np.where(simtrk_idx >= 0, data["sim_q"][safe_simtrk], 0)
        pix_df["sim_pdgId"] = np.where(
            simtrk_idx >= 0, data["sim_pdgId"][safe_simtrk], 0
        )

        # Add reco track info (separate from truth particle_id above)
        safe_trkidx = np.maximum(first_trkidx, 0)
        pix_df["trk_pt"] = np.where(
            first_trkidx >= 0, data["trk_pt"][safe_trkidx], np.nan
        )
        pix_df["trk_eta"] = np.where(
            first_trkidx >= 0, data["trk_eta"][safe_trkidx], np.nan
        )
        pix_df["trk_phi"] = np.where(
            first_trkidx >= 0, data["trk_phi"][safe_trkidx], np.nan
        )
        pix_df["trk_chi2"] = np.where(
            first_trkidx >= 0, data["trk_chi2"][safe_trkidx], np.nan
        )
        pix_df["trk_ndof"] = np.where(
            first_trkidx >= 0, data["trk_ndof"][safe_trkidx], np.nan
        )
        # track_sim_particle_idx: which sim particle the RECO TRACK matched to (for validation only)
        # This is DIFFERENT from particle_id (which comes from simhit above)
        pix_df["track_sim_particle_idx"] = np.where(
            first_trkidx >= 0, data["trk_simTrkIdx"][safe_trkidx], -1
        )

        return pix_df

    def _process_strip_hits(self, data):
        """Process strip hits - one row per reco hit (not per sim hit)"""
        import numpy as np
        import pandas as pd

        n_hits = len(data["ph2_x"])
        if n_hits == 0:
            return pd.DataFrame()

        # Extract first sim hit and track index for each reco hit (vectorized)
        # Pad jagged arrays to ensure at least 1 element, take first, fill None with -1
        first_simhit = np.array(
            ak.fill_none(ak.pad_none(data["ph2_simHitIdx"], 1, clip=True)[:, 0], -1),
            dtype=np.int32,
        )
        first_trkidx = np.array(
            ak.fill_none(ak.pad_none(data["ph2_trkIdx"], 1, clip=True)[:, 0], -1),
            dtype=np.int32,
        )

        # CRITICAL: Get sim particle ID from SIMHIT ONLY, NOT from reconstructed tracks
        # This ensures particle_id is pure simulation truth, independent of reconstruction
        simtrk_idx = np.where(
            first_simhit >= 0, data["simhit_simTrkIdx"][np.maximum(first_simhit, 0)], -1
        )
        # Only keep valid if sim hit was valid
        simtrk_idx = np.where(first_simhit >= 0, simtrk_idx, -1)

        # Build DataFrame - one row per reco hit (adjust hit_idx to start after pixel hits)
        n_pix = len(data.get("pix_x", []))
        ph2_df = pd.DataFrame(
            {
                "det": "strip",
                "hit_idx": np.arange(n_pix, n_pix + n_hits),
                "trk_idx": first_trkidx,
                "x": data["ph2_x"],
                "y": data["ph2_y"],
                "z": data["ph2_z"],
                "frac": 1.0,  # no charge fraction for strips
                "cluster_size_col": data["ph2_clustSize"],
                "cluster_size_row": data["ph2_clustSize"],
                # Covariance matrix
                "xx": data["ph2_xx"],
                "xy": data["ph2_xy"],
                "yy": data["ph2_yy"],
                "yz": data["ph2_yz"],
                "zz": data["ph2_zz"],
                "zx": data["ph2_zx"],
                # IDs
                # Note: detId corresponds to raw_id in detector CSV (renamed to module_id)
                # We merge on detId (as module_id) and layer_id
                "module_id": data["ph2_detId"].astype(np.int64),
                "layer_id": data["ph2_layer"],
                "subdet": data["ph2_subdet"],
                "local_module": data["ph2_module"],
            }
        )

        # Add sim truth (with safe indexing)
        ph2_df["simtrk_idx"] = simtrk_idx
        safe_simhit = np.maximum(first_simhit, 0)
        safe_simtrk = np.maximum(simtrk_idx, 0)

        ph2_df["simhit_hitType"] = np.where(
            first_simhit >= 0, data["simhit_hitType"][safe_simhit], 0
        )
        ph2_df["sim_px"] = np.where(simtrk_idx >= 0, data["sim_px"][safe_simtrk], 0.0)
        ph2_df["sim_py"] = np.where(simtrk_idx >= 0, data["sim_py"][safe_simtrk], 0.0)
        ph2_df["sim_pz"] = np.where(simtrk_idx >= 0, data["sim_pz"][safe_simtrk], 0.0)
        ph2_df["sim_q"] = np.where(simtrk_idx >= 0, data["sim_q"][safe_simtrk], 0)
        ph2_df["sim_pdgId"] = np.where(
            simtrk_idx >= 0, data["sim_pdgId"][safe_simtrk], 0
        )

        # Add reco track info (separate from truth particle_id above)
        safe_trkidx = np.maximum(first_trkidx, 0)
        ph2_df["trk_pt"] = np.where(
            first_trkidx >= 0, data["trk_pt"][safe_trkidx], np.nan
        )
        ph2_df["trk_eta"] = np.where(
            first_trkidx >= 0, data["trk_eta"][safe_trkidx], np.nan
        )
        ph2_df["trk_phi"] = np.where(
            first_trkidx >= 0, data["trk_phi"][safe_trkidx], np.nan
        )
        ph2_df["trk_chi2"] = np.where(
            first_trkidx >= 0, data["trk_chi2"][safe_trkidx], np.nan
        )
        ph2_df["trk_ndof"] = np.where(
            first_trkidx >= 0, data["trk_ndof"][safe_trkidx], np.nan
        )
        # track_sim_particle_idx: which sim particle the RECO TRACK matched to (for validation only)
        # This is DIFFERENT from particle_id (which comes from simhit above)
        ph2_df["track_sim_particle_idx"] = np.where(
            first_trkidx >= 0, data["trk_simTrkIdx"][safe_trkidx], -1
        )

        return ph2_df

    def _add_computed_features(self, df):
        """Add computed features to hits dataframe"""
        import numpy as np

        df["r"] = np.sqrt(df["x"] ** 2 + df["y"] ** 2 + df["z"] ** 2)
        df["sim_pt"] = np.sqrt(df["sim_px"] ** 2 + df["sim_py"] ** 2)
        # Additional useful features
        df["has_track"] = df["trk_idx"] >= 0
        df["uncertainty"] = np.sqrt(df["xx"] + df["yy"] + df["zz"])

        return df

    def _map_column_names(self, df):
        """Map column names for compatibility"""
        # IMPORTANT: particle_id comes from simtrk_idx, which is derived from SIMHIT ONLY
        # It is completely independent of reconstructed tracks
        # track_sim_particle_idx (kept separate) is for validation/comparison only
        return df.rename(
            {
                "hit_idx": "hit_id",
                "sim_pt": "pt",
                "sim_px": "px",
                "sim_py": "py",
                "sim_pz": "pz",
                "sim_q": "q",
                "sim_pdgId": "pdgId",
                "simtrk_idx": "particle_id",  # TRUTH from simhit, NOT from reco tracks
                "trk_pt": "reco_pt",
                "trk_eta": "reco_eta",
                "trk_phi": "reco_phi",
                "trk_chi2": "reco_chi2",
                "trk_ndof": "reco_ndof",
                "frac": "charge_frac",
                "simhit_hitType": "hit_type",
            },
            axis=1,
        )


class MDPointCloudBuilder(BasePointCloudBuilder):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.ntuple = None
        self.feature_names = MD_FEATURES
        self.feature_scale = tuple(1 for _ in MD_FEATURES)

    def load_new_md_file(self, evt_num):
        """Load MD file based on event number.

        Files are named like LSTNtuple_0_500.root, LSTNtuple_500_1000.root, etc.
        Each file contains 500 events.
        """
        # Calculate file start (rounded down to nearest 500)
        file_start = (evt_num // 500) * 500
        file_end = file_start + 500
        file_name = f"LSTNtuple_{file_start}_{file_end}.root"
        self.logger.debug("Loading MD file: %s", file_name)
        return uproot.open(self.indir / file_name)

    def read_event(self, event_id: int) -> pd.DataFrame:
        """Build MD dataframe with truth info from LSTs.

        One row per MD, with sim particle info from true (non-fake) LSTs.
        Prioritizes true LSTs over fake LSTs when an MD belongs to multiple LSTs.
        """
        import time

        start_total = time.time()

        # Calculate event number within the file (0-499)
        file_evt_num = event_id - int(event_id / 500) * 500

        # Load new file if needed
        if event_id % 500 == 0 or self.ntuple is None:
            start = time.time()
            self.ntuple = self.load_new_md_file(event_id)
            subdir = Path(f"part_{int(event_id/1000)}")
            self.outdir = self.initial_outdir / subdir
            self.logger.info(
                "[Event %d] File loading: %.3fs", event_id, time.time() - start
            )
        self.outdir.mkdir(parents=True, exist_ok=True)

        # Get the tree from the ntuple
        tree = self.ntuple["tree"]

        # Load data with optimized settings
        start = time.time()
        event_data = tree.arrays(
            MD_COLS + LS_COLS,
            library="ak",
            entry_start=file_evt_num,
            entry_stop=file_evt_num + 1,
            decompression_executor=uproot.source.futures.TrivialExecutor(),
            interpretation_executor=uproot.source.futures.TrivialExecutor(),
        )
        self.logger.info(
            "[Event %d] Tree arrays loading: %.3fs", event_id, time.time() - start
        )

        # Convert to pandas DataFrames
        start = time.time()
        md_data = {col: np.array(event_data[col][0]) for col in MD_COLS}
        md = pd.DataFrame(md_data)

        # Fix NaN and inf values in MD_pt - replace with 0
        if 'MD_pt' in md.columns:
            n_nan_pt = md['MD_pt'].isna().sum()
            n_inf_pt = np.isinf(md['MD_pt']).sum()

            if n_nan_pt > 0 or n_inf_pt > 0:
                # Replace both NaN and inf with 0
                md['MD_pt'] = md['MD_pt'].replace([np.inf, -np.inf], np.nan).fillna(0)
                self.logger.info(
                    "[Event %d] Replaced %d NaN and %d inf values in MD_pt with 0",
                    event_id,
                    n_nan_pt,
                    n_inf_pt,
                )

        # Filter out invalid MDs where MD0 and MD1 are the same
        # This happens when the same hit is used twice, causing NaNs downstream
        n_before = len(md)
        valid_mask = ~(
            (md["MD_0_x"] == md["MD_1_x"])
            & (md["MD_0_y"] == md["MD_1_y"])
            & (md["MD_0_z"] == md["MD_1_z"])
        )
        md = md[valid_mask].copy()
        md["md_idx"] = np.arange(len(md))
        n_filtered = n_before - len(md)
        if n_filtered > 0:
            self.logger.info(
                "[Event %d] Filtered out %d invalid MDs where MD0 == MD1",
                event_id,
                n_filtered,
            )

        ls_data = {col: np.array(event_data[col][0]) for col in LS_COLS}
        ls = pd.DataFrame(ls_data)
        self.logger.info(
            "[Event %d] DataFrame conversion: %.3fs (MD: %d, LS: %d)",
            event_id,
            time.time() - start,
            len(md),
            len(ls),
        )

        # Create MD-LS mapping prioritizing true LSTs
        start = time.time()
        # Get LS info for md0 associations
        ls_md0_map = ls[
            ["LS_MD_idx0", "LS_sim_pt", "LS_sim_eta", "LS_sim_phi", "LS_isFake"]
        ].copy()
        ls_md0_map = ls_md0_map.rename(columns={"LS_MD_idx0": "md_idx"})

        # Get LS info for md1 associations
        ls_md1_map = ls[
            ["LS_MD_idx1", "LS_sim_pt", "LS_sim_eta", "LS_sim_phi", "LS_isFake"]
        ].copy()
        ls_md1_map = ls_md1_map.rename(columns={"LS_MD_idx1": "md_idx"})

        # Combine both mappings
        ls_md_map = pd.concat([ls_md0_map, ls_md1_map], ignore_index=True)

        # Sort by LS_isFake so that TRUE (0) comes before FAKE (1)
        ls_md_map_sorted = ls_md_map.sort_values(["md_idx", "LS_isFake"])

        # Group by md_idx and take first (prioritizes true LSTs)
        md_truth = ls_md_map_sorted.groupby("md_idx").first().reset_index()

        # Merge with MD data
        md_final = md.merge(md_truth, on="md_idx", how="left")
        self.logger.info(
            "[Event %d] MD-LS mapping: %.3fs", event_id, time.time() - start
        )

        # Add derived column: has_truth flag
        start = time.time()
        md_final["has_truth"] = md_final["LS_sim_pt"].notna() & (
            md_final["LS_sim_pt"] != -999
        )

        # Fill NaN values for MDs without LST associations
        md_final["LS_sim_pt"] = md_final["LS_sim_pt"].fillna(0)
        md_final["LS_sim_eta"] = md_final["LS_sim_eta"].fillna(0)
        md_final["LS_sim_phi"] = md_final["LS_sim_phi"].fillna(0)
        md_final["LS_isFake"] = md_final["LS_isFake"].fillna(-1).astype(int)

        # Create particle_id from a combination that uniquely identifies tracks
        # Use LS_sim_pt, LS_sim_eta, LS_sim_phi to create unique IDs for true particles
        # Particles with same (pt, eta, phi) are considered the same particle
        # Background/fake particles get -1
        md_final["particle_id"] = -1
        true_mask = md_final["has_truth"] & (md_final["LS_isFake"] == 0)
        if true_mask.any():
            # Group by (pt, eta, phi) and assign unique IDs
            true_particles = md_final[true_mask][
                ["LS_sim_pt", "LS_sim_eta", "LS_sim_phi"]
            ].drop_duplicates()
            true_particles["particle_id"] = np.arange(1, len(true_particles) + 1)
            md_final = md_final.merge(
                true_particles,
                on=["LS_sim_pt", "LS_sim_eta", "LS_sim_phi"],
                how="left",
                suffixes=("", "_new"),
            )
            md_final["particle_id"] = (
                md_final["particle_id_new"].fillna(md_final["particle_id"]).astype(int)
            )
            md_final = md_final.drop(columns=["particle_id_new"])
        self.logger.info(
            "[Event %d] Particle ID assignment: %.3fs (%d true particles)",
            event_id,
            time.time() - start,
            (md_final["particle_id"] > 0).sum(),
        )

        # Rename columns for compatibility with existing pipeline
        start = time.time()
        hits = md_final.rename(
            {
                "MD_layer": "layer_id",
                "LS_sim_pt": "pt",
                "LS_sim_eta": "eta_pt",
            },
            axis=1,
        )

        # Add required columns
        hits = self.append_n_layers_hit(hits)
        hits["sector"] = 0
        hits["reconstructable"] = (hits["particle_id"] > 0) & (
            hits["n_layers_hit"] >= 2
        )
        self.logger.info(
            "[Event %d] Final processing: %.3fs", event_id, time.time() - start
        )

        total_time = time.time() - start_total
        self.logger.info(
            "[Event %d] TOTAL TIME: %.3fs | %d MDs, %d with truth, %d from true LSTs, %d reconstructable",
            event_id,
            total_time,
            len(hits),
            hits["has_truth"].sum(),
            (hits["LS_isFake"] == 0).sum(),
            (hits["particle_id"] > 0).sum(),
        )

        return hits

    def process_event(self, event_id: int):
        """Process a single MD event.

        The outdir is automatically set in read_event() based on event_id.
        NaN validation is handled by save_output_file() in the base class.
        """
        hits = self.read_event(event_id)

        if len(hits) == 0:
            self.logger.error("Event %d: No hits found", event_id)
            return None

        out_file_name = f"lst_data_{event_id}_s0.pt"
        # NaN checking happens automatically in save_output_file
        return self.save_output_file(out_file_name, hits)
