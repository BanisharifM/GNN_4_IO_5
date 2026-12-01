"""Reject a feature archive that does not match the selected graph."""

import numpy as np
import pytest
import torch

from src.data.dataset import IOPerformanceGraphDataset


def test_npz_feature_rows_must_match_graph_nodes(tmp_path) -> None:
    graph_path = tmp_path / "graph.pt"
    feature_path = tmp_path / "features.npz"
    torch.save(
        {
            "edge_index": torch.tensor([[0, 1], [1, 0]]),
            "edge_weight": torch.ones(2),
            "num_nodes": 2,
        },
        graph_path,
    )
    np.savez(feature_path, features=np.ones((1, 3)), target=np.ones(1))

    with pytest.raises(ValueError, match="Feature rows 1 != num_nodes 2"):
        IOPerformanceGraphDataset(
            root=str(tmp_path / "cache"),
            similarity_pt_path=str(graph_path),
            similarity_npz_path=str(feature_path),
            features_csv_path=str(tmp_path / "unused.csv"),
        )


def test_matching_npz_features_load(tmp_path) -> None:
    graph_path = tmp_path / "graph.pt"
    feature_path = tmp_path / "features.npz"
    torch.save(
        {
            "edge_index": torch.tensor([[0, 1], [1, 0]]),
            "edge_weight": torch.ones(2),
            "num_nodes": 2,
        },
        graph_path,
    )
    np.savez(feature_path, features=np.ones((2, 3)), target=np.array([1.0, 2.0]))

    dataset = IOPerformanceGraphDataset(
        root=str(tmp_path / "cache"),
        similarity_pt_path=str(graph_path),
        similarity_npz_path=str(feature_path),
        features_csv_path=str(tmp_path / "unused.csv"),
    )

    assert dataset[0].x.shape == (2, 3)
    assert dataset[0].y.shape == (2, 1)


def test_force_reload_reprocesses_changed_features(tmp_path) -> None:
    graph_path = tmp_path / "graph.pt"
    feature_path = tmp_path / "features.npz"
    torch.save(
        {
            "edge_index": torch.tensor([[0, 1], [1, 0]]),
            "edge_weight": torch.ones(2),
            "num_nodes": 2,
        },
        graph_path,
    )
    np.savez(feature_path, features=np.ones((2, 3)), target=np.array([1.0, 2.0]))
    kwargs = {
        "root": str(tmp_path / "cache"),
        "similarity_pt_path": str(graph_path),
        "similarity_npz_path": str(feature_path),
        "features_csv_path": str(tmp_path / "unused.csv"),
    }
    first = IOPerformanceGraphDataset(**kwargs)
    assert first[0].y[:, 0].tolist() == [1.0, 2.0]

    np.savez(feature_path, features=np.ones((2, 3)), target=np.array([3.0, 4.0]))
    cached = IOPerformanceGraphDataset(**kwargs)
    refreshed = IOPerformanceGraphDataset(**kwargs, force_reload=True)

    assert cached[0].y[:, 0].tolist() == [1.0, 2.0]
    assert refreshed[0].y[:, 0].tolist() == [3.0, 4.0]
