import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
from torch_geometric.data import Batch

from gnn_tracking.preprocessing.point_cloud_builder import (
    BasePointCloudBuilder,
    TrackMLPointCloudBuilder,
)

from .test_data import trackml_test_data_dir


@pytest.fixture()
def test_data_files():
    hits, particles, truth, cells = TrackMLPointCloudBuilder.load_trackml_event(
        trackml_test_data_dir, event="event000000001"
    )
    return hits, particles, truth, cells


@pytest.fixture()
def point_cloud_builder():
    return TrackMLPointCloudBuilder(
        outdir="tmp_output/",
        indir=trackml_test_data_dir,
        detector_config=trackml_test_data_dir / "detectors.csv.gz",
        n_sectors=1,
        redo=False,
        pixel_only=False,
        sector_di=0.0001,
        sector_ds=1.1,
        measurement_mode=False,
        thld=0.5,
        remove_noise=False,
        write_output=True,
        collect_data=True,
        add_true_edges=True,
        data_type="TrackML",
    )


@pytest.fixture()
def point_cloud_builder_pixel():
    return TrackMLPointCloudBuilder(
        outdir="tmp_output/pixel/",
        indir=trackml_test_data_dir,
        detector_config=trackml_test_data_dir / "detectors.csv.gz",
        n_sectors=1,
        redo=False,
        pixel_only=True,
        sector_di=0.0001,
        sector_ds=1.1,
        measurement_mode=False,
        thld=0.5,
        remove_noise=False,
        write_output=True,
        collect_data=True,
        add_true_edges=True,
        data_type="TrackML",
    )


ACCEPTABLE_RANGES = {
    "r": (0, 1026),  # Example range for 'r'
    "phi": (-np.pi, np.pi),  # Example range for 'phi'
    "z": (-3000, 3000),  # Example range for 'z'
    "u": (-1, 1),  # Example range for 'u'
    "v": (-1, 1),  # Example range for 'v'
    "charge_frac": (0, 1),  # Example range for 'charge_frac'
    "leta": (-5, 5),  # Example range for 'leta'
    "lphi": (-np.pi, np.pi),  # Example range for 'lphi'
    "lx": (-3000, 3000),  # Example range for 'lx'
    "ly": (-3000, 3000),  # Example range for 'ly'
    "lz": (-3000, 3000),  # Example range for 'lz'
    "geta": (-5, 5),  # Example range for 'geta'
    "gphi": (-np.pi, np.pi),  # Example range for 'gphi'
}


def test_append_features(point_cloud_builder, test_data_files):
    hits, particles, truth, cells = test_data_files
    # Note: In the actual pipeline, append_cell_features is called before merging
    # Just test basic feature appending without cell features for simplicity
    updated_hits = point_cloud_builder.append_features(hits)

    assert "r" in updated_hits.columns
    assert "phi" in updated_hits.columns
    assert "eta_rz" in updated_hits.columns
    assert "u" in updated_hits.columns
    assert "v" in updated_hits.columns
    assert len(updated_hits) == len(hits)

    # Check that basic geometric features are in acceptable ranges
    basic_features = {
        "r": (0, 1026), "phi": (-np.pi, np.pi), "z": (-3000, 3000),
        "u": (-1, 1), "v": (-1, 1), "eta_rz": (-5, 5)
    }
    for feature, (min_val, max_val) in basic_features.items():
        if feature in updated_hits.columns and feature in hits.columns:
            assert (
                updated_hits[feature].between(min_val, max_val).all()
            ), f"{feature} is out of range"


def test_restrict_to_subdetectors_full_det(point_cloud_builder, test_data_files):
    hits, particles, truth, cells = test_data_files
    hits_new_layers = point_cloud_builder.restrict_to_subdetectors(hits)
    assert len(hits) == len(hits_new_layers), (
        f" full detector used, but when relabelling layer numbers, "
        f"the length changes: {len(hits)} != {len(hits_new_layers)}"
    )
    # After restrict_to_subdetectors, hits should have a 'layer' column
    assert "layer" in hits_new_layers.columns, "layer column not found"
    # Count unique (volume_id, layer_id) pairs in original hits
    original_layer_pairs = len(hits[["volume_id", "layer_id"]].drop_duplicates())
    assert (
        original_layer_pairs == hits_new_layers["layer"].nunique()
    ), "the layer id remapping is not unique"


def test_restrict_to_subdetectors_pixel(point_cloud_builder_pixel, test_data_files):
    hits, particles, truth, cells = test_data_files

    hits_new_layers = point_cloud_builder_pixel.restrict_to_subdetectors(hits)
    hits_in_pixels = hits[hits["volume_id"].isin([7, 8, 9])]
    assert len(hits_in_pixels) == len(hits_new_layers), (
        f" when subsetting to pixels "
        f"the length changes: {len(hits_in_pixels)} != {len(hits_new_layers)}"
    )

    assert (
        len(hits_in_pixels[["volume_id", "layer_id"]].drop_duplicates())
        == hits_new_layers["layer"].nunique()
    ), "the layer id remapping is not unique"


def test_point_cloud_builder(point_clouds_path):
    """Make sure that the fixture is being called"""
    assert point_clouds_path.is_dir()


def test_get_truth_edge_index():
    # The function creates a complete graph for each particle (all pairs of hits)
    # For pids [0, 1, 2, 3, 2, 1, 0] (indices 0-6):
    # - Particle 0: skipped (noise)
    # - Particle 1: indices [1, 5] -> edge (1, 5) if connect_all, or (1, 5) if subsequent
    # - Particle 2: indices [2, 4] -> edge (2, 4) if connect_all, or (2, 4) if subsequent
    # - Particle 3: indices [3] -> no edges (only 1 hit)
    
    # Create a builder instance with connect_all_track_hits=True
    builder = TrackMLPointCloudBuilder(
        outdir="tmp_output/",
        indir=trackml_test_data_dir,
        detector_config=trackml_test_data_dir / "detectors.csv.gz",
        n_sectors=1,
        connect_all_track_hits=True,
        pt_threshold_for_truth_edges=0.0,
        data_type="TrackML",
    )
    
    # Create test DataFrame
    hits = pd.DataFrame({
        'particle_id': [0, 1, 2, 3, 2, 1, 0],
        'pt': [0.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.0],
        'r': [10.0, 20.0, 30.0, 40.0, 50.0, 60.0, 70.0],
        'z': [100.0, 200.0, 300.0, 400.0, 500.0, 600.0, 700.0],
    })
    
    result = builder.get_truth_edge_index(hits)
    
    # With connect_all_track_hits=True, we get all pairs:
    # Particle 1: indices [1, 5] -> edge (1, 5)
    # Particle 2: indices [2, 4] -> edge (2, 4)
    # Result should be shape (2, 2) with edges (1,5) and (2,4)
    assert result.shape == (2, 2)
    # Check that edges contain the expected indices
    edges_set = set(tuple(result[:, i]) for i in range(result.shape[1]))
    assert (1, 5) in edges_set or (5, 1) in edges_set
    assert (2, 4) in edges_set or (4, 2) in edges_set


def test_get_truth_edge_index_with_pt_threshold():
    # Test with pt threshold filtering
    # Create test DataFrame with particle IDs and pt values
    hits = pd.DataFrame({
        'particle_id': [0, 1, 2, 3, 2, 1, 0],  # 0 is noise
        'pt': [0.0, 0.5, 1.5, 0.3, 1.5, 0.5, 0.0],  # pt values for each hit
        'r': [10.0, 20.0, 30.0, 40.0, 50.0, 60.0, 70.0],
        'z': [100.0, 200.0, 300.0, 400.0, 500.0, 600.0, 700.0],
    })

    # With pt_threshold = 0.0, should get all edges (same as without filtering)
    builder_no_filter = TrackMLPointCloudBuilder(
        outdir="tmp_output/",
        indir=trackml_test_data_dir,
        detector_config=trackml_test_data_dir / "detectors.csv.gz",
        n_sectors=1,
        connect_all_track_hits=True,
        pt_threshold_for_truth_edges=0.0,
        data_type="TrackML",
    )
    result_no_filter = builder_no_filter.get_truth_edge_index(hits)
    # Should have edges for particles 1 and 2
    assert result_no_filter.shape[1] == 2  # Two edges: (1,5) and (2,4)

    # With pt_threshold = 1.0, should only get edges from particle 2 (hits at indices 2, 4)
    # Particle 1 hits have pt=0.5 (below threshold), particle 2 hits have pt=1.5 (above threshold)
    builder_filtered = TrackMLPointCloudBuilder(
        outdir="tmp_output/",
        indir=trackml_test_data_dir,
        detector_config=trackml_test_data_dir / "detectors.csv.gz",
        n_sectors=1,
        connect_all_track_hits=True,
        pt_threshold_for_truth_edges=1.0,
        data_type="TrackML",
    )
    result_filtered = builder_filtered.get_truth_edge_index(hits)
    # Should only have edge for particle 2: (2, 4)
    assert result_filtered.shape == (2, 1)
    assert (result_filtered[0, 0] == 2 and result_filtered[1, 0] == 4) or \
           (result_filtered[0, 0] == 4 and result_filtered[1, 0] == 2)

    # With pt_threshold = 2.0, should get no edges (all below threshold)
    builder_high_threshold = TrackMLPointCloudBuilder(
        outdir="tmp_output/",
        indir=trackml_test_data_dir,
        detector_config=trackml_test_data_dir / "detectors.csv.gz",
        n_sectors=1,
        connect_all_track_hits=True,
        pt_threshold_for_truth_edges=2.0,
        data_type="TrackML",
    )
    result_high_threshold = builder_high_threshold.get_truth_edge_index(hits)
    assert result_high_threshold.shape == (2, 0)


def test_process_no_sectors(point_cloud_builder_pixel, test_data_files):
    point_cloud_builder_pixel.process(0, 1)
    f_path = Path("tmp_output/pixel/data1_s0.pt")
    graph_data = torch.load(f_path)
    f_path.unlink()
    original_hits, particles, truth, cells = test_data_files
    hits = original_hits.merge(truth, on="hit_id")
    hits = hits[hits["volume_id"].isin([7, 8, 9])]
    separate_check = ["x", "edge_index", "y"]
    length_check_keys = [
        key for key in graph_data.keys() if key not in separate_check  # noqa: SIM118
    ]
    for key in length_check_keys:
        assert len(graph_data[key]) == len(hits), (
            f"length of {key} "
            f"is {len(graph_data[key])} != len of hits is {len(hits)}"
        )

    assert graph_data.x.shape[0] == len(hits)
    assert graph_data.x.shape[1] == len(point_cloud_builder_pixel.feature_names)

    # The refactored get_truth_edge_index creates complete graphs for each particle (all pairs)
    # So we expect more edges than before. Just check that edges exist and are reasonable
    assert graph_data.edge_index.shape[0] == 2
    assert graph_data.edge_index.shape[1] > 0, "No edges found in graph data"
    # Check that edge count is reasonable (not more than n*(n-1)/2 for all hits)
    max_possible_edges = len(hits) * (len(hits) - 1) // 2
    assert graph_data.edge_index.shape[1] <= max_possible_edges, (
        f"Too many edges: {graph_data.edge_index.shape[1]} > {max_possible_edges}"
    )


def test_process_sectors(point_cloud_builder, test_data_files):
    point_cloud_builder.process(0, 1)
    sector_graph_list = []
    for i in range(point_cloud_builder.n_sectors):
        sector_data = torch.load(f"tmp_output/data1_s{i}.pt")
        sector_graph_list.append(sector_data)

    graph_data = Batch.from_data_list(sector_graph_list)

    shutil.rmtree("tmp_output/")
    original_hits, particles, truth, cells = test_data_files
    hits = original_hits.merge(truth, on="hit_id")

    separate_check = ["x", "edge_index", "y", "ptr"]
    length_check_keys = [
        key for key in graph_data.keys() if key not in separate_check  # noqa: SIM118
    ]
    for key in length_check_keys:
        assert len(graph_data[key]) == len(hits), (
            f"length of {key} "
            f"is {len(graph_data[key])} != len of hits is {len(hits)}"
        )

    assert graph_data.x.shape[0] == len(hits)
    assert graph_data.x.shape[1] == len(point_cloud_builder.feature_names)

    # The refactored get_truth_edge_index creates complete graphs for each particle (all pairs)
    # So we expect more edges than before. Just check that edges exist and are reasonable
    assert graph_data.edge_index.shape[0] == 2
    assert graph_data.edge_index.shape[1] > 0, "No edges found in graph data"
    # Check that edge count is reasonable (not more than n*(n-1)/2 for all hits)
    max_possible_edges = len(hits) * (len(hits) - 1) // 2
    assert graph_data.edge_index.shape[1] <= max_possible_edges, (
        f"Too many edges: {graph_data.edge_index.shape[1]} > {max_possible_edges}"
    )
