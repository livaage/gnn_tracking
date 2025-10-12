import pickle
from pathlib import Path

import numpy as np
import pandas as pd
from pandas import DataFrame as DF
from pandas import Series as S

from gnn_tracking.utils.log import get_logger

"""These functions have been adapted from ExaTrkx's preprocessing.
The source can be found at
https://github.com/HSF-reco-and-software-triggers/Tracking-ML-Exa.TrkX/
in the file
Pipelines/TrackML_Example/LightningModules/Processing/utils/detector_utils.py
"""

cf_logger = get_logger("CF")


def load_detector(detector_path: Path) -> tuple[pd.DataFrame, dict]:
    """Adapted/copied from ExaTrkX's preprocessing. See docstring above.

    WARNING: This might create a race condition with creating the preprocessed file.
    """
    detector_orig = pd.read_csv(detector_path)

    # Handle CMS detector files where module_id is called raw_id
    has_raw_id = "raw_id" in detector_orig.columns
    if has_raw_id:
        detector_orig = detector_orig.drop(columns=["module_id"])
        # For CMS, raw_id is the unique module identifier - rename it to module_id
        detector_orig = detector_orig.rename(columns={"raw_id": "module_id"})

    # Note: For CMS we skip the array preprocessing since module_id values are too large
    # Instead, we merge detector properties directly into hits
    # Use different cache file to avoid loading old array-based pickle
    cache_suffix = "_noarrays" if has_raw_id else ""
    detector_preproc = detector_path.parent / (
        detector_path.stem + cache_suffix + ".pickle"
    )

    # For CMS, always rebuild (don't try to load cache) to avoid loading broken arrays
    load_cache = not has_raw_id

    if load_cache:
        try:
            cf_logger.info("Loading detector...")
            with detector_preproc.open("rb") as f:
                detector = pickle.load(f)
            cf_logger.info("Detector loaded.")
        except FileNotFoundError:
            load_cache = False

    if not load_cache:
        cf_logger.info("Building detector...")
        # Skip preprocessing for CMS (has_raw_id), use direct merges instead
        if has_raw_id:
            cf_logger.info("CMS detector detected - skipping array preprocessing")
            detector = {}  # Empty dict, won't be used
        else:
            detector = preprocess_detector(detector_orig)
        try:
            with detector_preproc.open("xb") as f:
                pickle.dump(detector, f)
        except FileExistsError:
            cf_logger.warning(
                "Output file created in the meantime. This is because this "
                "function is not thread-safe. Shouldn't be a problem though."
            )
        else:
            cf_logger.info("Detector preprocessed and saved.")
    return detector_orig, detector


def preprocess_detector(detector: DF) -> dict:
    """Adapted/copied from ExaTrkX's preprocessing. See docstring above."""
    thicknesses = DetectorThicknesses(detector).get_thicknesses()
    rotations = DetectorRotations(detector).get_rotations()
    pixel_size = DetectorPixelSize(detector).get_pixel_size()
    return {
        "thicknesses": thicknesses,
        "rotations": rotations,
        "pixel_size": pixel_size,
    }


def determine_array_size(detector: DF) -> tuple[float, float, float]:
    """Adapted/copied from ExaTrkX's preprocessing. See docstring above."""
    max_v, max_l, max_m = (0, 0, 0)
    unique_vols = detector.volume_id.unique()
    max_v = max(unique_vols) + 1
    for v in unique_vols:
        vol = detector.loc[detector["volume_id"] == v]
        unique_layers = vol.layer_id.unique()
        max_l = max(max_l, max(unique_layers) + 1)
        for l in unique_layers:
            lay = vol.loc[vol["layer_id"] == l]
            unique_modules = lay.module_id.unique()
            max_m = max(max_m, max(unique_modules) + 1)
    return max_v, max_l, max_m


class DetectorRotations:
    """Adapted/copied from ExaTrkX's preprocessing. See docstring above."""

    def __init__(self, detector: DF):
        self.detector = detector
        self.max_v, self.max_l, self.max_m = determine_array_size(detector)

    def get_rotations(self):
        cf_logger.debug("Extracting rotations...")
        self._init_rotation_array()
        self._extract_all_rotations()
        cf_logger.debug("Done.")
        return self.rot

    def _init_rotation_array(self):
        self.rot = np.zeros((self.max_v, self.max_l, self.max_m, 3, 3))

    def _extract_all_rotations(self):
        for _, r in self.detector.iterrows():
            v, l, m = tuple(map(int, (r.volume_id, r.layer_id, r.module_id)))
            rot = self._extract_rotation_matrix(r)
            self.rot[v, l, m] = rot

    def _extract_rotation_matrix(self, mod):
        """
        Extract the rotation matrix from module dataframe
        """
        return np.matrix(
            [
                [mod.rot_xu.item(), mod.rot_xv.item(), mod.rot_xw.item()],
                [mod.rot_yu.item(), mod.rot_yv.item(), mod.rot_yw.item()],
                [mod.rot_zu.item(), mod.rot_zv.item(), mod.rot_zw.item()],
            ]
        )


class DetectorThicknesses:
    """Adapted/copied from ExaTrkX's preprocessing. See docstring above."""

    def __init__(self, detector: DF):
        self.detector = detector
        self.max_v, self.max_l, self.max_m = determine_array_size(detector)

    def get_thicknesses(self):
        cf_logger.debug("Extracting thicknesses...")
        self._init_thickness_array()
        self._extract_all_thicknesses()
        cf_logger.debug("Done.")
        return self.all_t

    def _init_thickness_array(self):
        self.all_t = np.zeros((self.max_v, self.max_l, self.max_m))

    def _extract_all_thicknesses(self):
        for _, r in self.detector.iterrows():
            v, l, m = tuple(map(int, (r.volume_id, r.layer_id, r.module_id)))
            self.all_t[v, l, m] = r.module_t


class DetectorPixelSize:
    """Adapted from ExaTrkX's preprocessing. See docstring above."""

    def __init__(self, detector: DF):
        self.detector = detector
        self.max_v, self.max_l, self.max_m = determine_array_size(detector)

    def get_pixel_size(self) -> np.ndarray:
        cf_logger.debug("Extracting thicknesses...")
        self._init_size_array()
        self._extract_all_size()
        return self.all_s

    def _init_size_array(self):
        self.all_s = np.zeros((self.max_v, self.max_l, self.max_m, 2))

    def _extract_all_size(self):
        for _, r in self.detector.iterrows():
            v, l, m = tuple(map(int, (r.volume_id, r.layer_id, r.module_id)))
            self.all_s[v, l, m, 0] = r.pitch_u
            self.all_s[v, l, m, 1] = r.pitch_v


def cartesian_to_spherical(x, y, z):
    """Adapted/copied from ExaTrkX's preprocessing. See docstring above."""

    r3 = np.sqrt(x**2 + y**2 + z**2)
    phi = np.arctan2(y, x)
    # Clip z/r3 to [-1, 1] to avoid numerical issues with arccos
    theta = np.arccos(np.clip(z / r3, -1, 1))
    return r3, theta, phi


def theta_to_eta(theta):
    """Adapted/copied from ExaTrkX's preprocessing. See docstring above."""

    # Avoid log(0) by clamping theta away from 0 and pi
    # theta = 0 means pointing along +z axis, theta = pi means -z axis
    epsilon = 1e-7
    theta = np.clip(theta, epsilon, np.pi - epsilon)
    return -np.log(np.tan(0.5 * theta))


def get_all_local_angles(hits: DF, cells: DF, detector: dict) -> tuple[S, S, S]:
    """Adapted/copied from ExaTrkX's preprocessing. See docstring above."""

    direction_count_u = cells.groupby(["hit_id"]).ch0.agg(["min", "max"])
    direction_count_v = cells.groupby(["hit_id"]).ch1.agg(["min", "max"])
    nb_u = direction_count_u["max"] - direction_count_u["min"] + 1
    nb_v = direction_count_v["max"] - direction_count_v["min"] + 1

    vols = hits["volume_id"].to_numpy()
    layers = hits["layer_id"].to_numpy()
    modules = hits["module_id"].to_numpy()

    pitch = detector["pixel_size"]
    thickness = detector["thicknesses"]

    pitch_cells = pitch[vols, layers, modules]
    thickness_cells = thickness[vols, layers, modules]

    l_u = nb_u * pitch_cells[:, 0]
    l_v = nb_v * pitch_cells[:, 1]
    l_w = 2 * thickness_cells
    return l_u, l_v, l_w


def get_all_rotated(hits: DF, detector: dict, l_u: S, l_v: S, l_w: S):
    """Adapted/copied from ExaTrkX's preprocessing. See docstring above."""

    vols = hits["volume_id"].to_numpy()
    layers = hits["layer_id"].to_numpy()
    modules = hits["module_id"].to_numpy()
    rotations = detector["rotations"]
    rotations_hits = rotations[vols, layers, modules]
    u = l_u.to_numpy().reshape(-1, 1)
    v = l_v.to_numpy().reshape(-1, 1)
    w = l_w.reshape(-1, 1)
    dirs = np.concatenate((u, v, w), axis=1)

    dirs = np.expand_dims(dirs, axis=2)
    return np.matmul(rotations_hits, dirs).squeeze(2)


def extract_dir_new(hits: DF, cells: DF, detector: dict) -> DF:
    """Adapted/copied from ExaTrkX's preprocessing. See docstring above."""
    l_u, l_v, l_w = get_all_local_angles(hits, cells, detector)
    g_matrix_all = get_all_rotated(hits, detector, l_u, l_v, l_w)
    hit_ids, cell_counts, cell_vals = (
        hits["hit_id"].to_numpy(),
        hits["cell_count"].to_numpy(),
        hits["cell_val"].to_numpy(),
    )
    l_u, l_v = l_u.to_numpy(), l_v.to_numpy()
    _, g_theta, g_phi = np.vstack(cartesian_to_spherical(*list(g_matrix_all.T)))
    _, l_theta, l_phi = cartesian_to_spherical(l_u, l_v, l_w)
    l_eta = theta_to_eta(l_theta)
    g_eta = theta_to_eta(g_theta)

    angles = np.vstack(
        [hit_ids, cell_counts, cell_vals, l_eta, l_phi, l_u, l_v, l_w, g_eta, g_phi]
    ).T
    return pd.DataFrame(
        angles,
        columns=[
            "hit_id",
            "cell_count",
            "cell_val",
            "leta",
            "lphi",
            "lx",
            "ly",
            "lz",
            "geta",
            "gphi",
        ],
    )


def augment_hit_features(hits: DF, cells: DF, detector_proc: dict):
    """Adapted/copied from ExaTrkX's preprocessing. See docstring above."""
    hits["cell_count"] = (
        cells.groupby(["hit_id"]).value.count().to_numpy().astype(np.float32)
    )
    hits["cell_val"] = (
        cells.groupby(["hit_id"]).value.sum().to_numpy().astype(np.float32)
    )
    angles = extract_dir_new(hits, cells, detector_proc)
    # Drop duplicate columns before merging to avoid suffixes
    hits = pd.merge(
        hits.drop(columns=["cell_count", "cell_val"]), angles, on="hit_id", how="left"
    )
    assert "cell_count" in hits.columns, hits.columns
    return hits


def get_all_local_angles_cms(
    hits: DF, _detector_df: DF | None = None
) -> tuple[pd.Series, pd.Series, pd.Series]:
    """Fast version for CMS data using cluster sizes directly.

    Instead of computing nb_u and nb_v from cells, we use cluster_size_col and cluster_size_row.
    For CMS, we use the detector DataFrame directly instead of arrays since module_id
    is a large hash that can't be used for array indexing.

    Args:
        hits: DataFrame with detector properties already merged
        _detector_df: Not used, kept for API compatibility
    """
    # Check if detector properties are present
    required_cols = ["pitch_u", "pitch_v", "module_t"]
    missing_cols = [c for c in required_cols if c not in hits.columns]
    if missing_cols:
        msg = f"Missing detector columns in hits: {missing_cols}. Need to merge detector first!"
        raise ValueError(msg)

    # For CMS, nb_u and nb_v are directly the cluster sizes
    nb_u = hits["cluster_size_col"]
    nb_v = hits["cluster_size_row"]
    if np.isnan(nb_u).any() or np.isnan(nb_v).any():
        msg = "NaN values in nb_u or nb_v"
        raise ValueError(msg)
    # Use pitch_u, pitch_v, and module_t from the hits (already merged from detector)
    l_u = nb_u * hits["pitch_u"]
    l_v = nb_v * hits["pitch_v"]
    l_w = 2 * hits["module_t"]
    return l_u, l_v, l_w


def get_all_rotated_cms(hits: DF, l_u: S, l_v: S, l_w: S):
    """CMS version that uses rotation matrix columns from hits DataFrame."""
    # Check if rotation matrix columns are present
    rot_cols = [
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
    missing_rot_cols = [c for c in rot_cols if c not in hits.columns]
    if missing_rot_cols:
        msg = f"Missing rotation columns in hits: {missing_rot_cols}. Need to merge detector first!"
        raise ValueError(msg)

    # Rotation matrix is already in hits as rot_xu, rot_xv, ... rot_zw
    # Build rotation matrices for each hit - VECTORIZED!
    n_hits = len(hits)
    rotations_hits = np.zeros((n_hits, 3, 3))
    rotations_hits[:, 0, 0] = hits["rot_xu"].to_numpy()
    rotations_hits[:, 0, 1] = hits["rot_xv"].to_numpy()
    rotations_hits[:, 0, 2] = hits["rot_xw"].to_numpy()
    rotations_hits[:, 1, 0] = hits["rot_yu"].to_numpy()
    rotations_hits[:, 1, 1] = hits["rot_yv"].to_numpy()
    rotations_hits[:, 1, 2] = hits["rot_yw"].to_numpy()
    rotations_hits[:, 2, 0] = hits["rot_zu"].to_numpy()
    rotations_hits[:, 2, 1] = hits["rot_zv"].to_numpy()
    rotations_hits[:, 2, 2] = hits["rot_zw"].to_numpy()

    u = l_u.to_numpy().reshape(-1, 1)
    v = l_v.to_numpy().reshape(-1, 1)
    w = l_w.to_numpy().reshape(-1, 1)

    dirs = np.concatenate((u, v, w), axis=1)
    dirs = np.expand_dims(dirs, axis=2)
    return np.matmul(rotations_hits, dirs).squeeze(2)


def extract_dir_new_cms(hits: DF, detector_df: DF) -> DF:
    """Fast version for CMS data that doesn't need cells DataFrame."""
    l_u, l_v, l_w = get_all_local_angles_cms(hits, detector_df)
    g_matrix_all = get_all_rotated_cms(hits, l_u, l_v, l_w)
    hit_ids, cell_counts, cell_vals = (
        hits["hit_id"].to_numpy(),
        hits["cell_count"].to_numpy(),
        hits["cell_val"].to_numpy(),
    )

    l_u, l_v = l_u.to_numpy(), l_v.to_numpy()

    _, g_theta, g_phi = np.vstack(cartesian_to_spherical(*list(g_matrix_all.T)))
    _, l_theta, l_phi = cartesian_to_spherical(l_u, l_v, l_w)
    l_eta = theta_to_eta(l_theta)
    g_eta = theta_to_eta(g_theta)

    angles = np.vstack(
        [hit_ids, cell_counts, cell_vals, l_eta, l_phi, l_u, l_v, l_w, g_eta, g_phi]
    ).T
    if np.isnan(angles).any():
        msg = "NaN values in angles"
        raise ValueError(msg)
    return pd.DataFrame(
        angles,
        columns=[
            "hit_id",
            "cell_count",
            "cell_val",
            "leta",
            "lphi",
            "lx",
            "ly",
            "lz",
            "geta",
            "gphi",
        ],
    )


def augment_hit_features_cms(hits: DF, detector_df: DF):
    """Fast version for CMS data that already has cluster size information.

    For CMS data, we compute:
    - cell_count from cluster_size_col * cluster_size_row
    - cell_val from charge_frac (already in hits)
    - angles directly from cluster sizes and detector properties (no arrays needed!)

    Args:
        hits: DataFrame with detector properties already merged (pitch_u, pitch_v, module_t, rot_*)
        detector_df: Not used, kept for API compatibility
    """
    # For CMS, cell_count is simply the cluster size
    hits["cell_count"] = (hits["cluster_size_col"] * hits["cluster_size_row"]).astype(
        np.float32
    )

    # cell_val is the charge_frac (already in hits)
    hits["cell_val"] = hits["charge_frac"].astype(np.float32)

    # Compute angles directly using cluster sizes and detector properties from hits
    angles = extract_dir_new_cms(hits, detector_df)

    # Drop duplicate columns before merging to avoid suffixes
    hits = pd.merge(
        hits.drop(columns=["cell_count", "cell_val"]), angles, on="hit_id", how="left"
    )
    assert "cell_count" in hits.columns, hits.columns
    return hits
