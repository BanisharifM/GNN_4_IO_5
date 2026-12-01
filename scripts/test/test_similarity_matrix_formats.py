"""Read every similarity archive layout produced by this project."""

import numpy as np
import pytest
from scipy import sparse

from io_bottleneck_analyzer.core.data_loader import DataLoader


def test_scipy_sparse_archive(tmp_path) -> None:
    source = sparse.csr_matrix(([0.4, 0.7], ([0, 2], [1, 0])), shape=(3, 3))
    archive = tmp_path / "scipy.npz"
    sparse.save_npz(archive, source)

    loaded = DataLoader().load_similarity_matrix(str(archive))

    assert loaded.shape == (3, 3)
    np.testing.assert_array_equal(loaded.toarray(), source.toarray())


def test_older_edges_archive(tmp_path) -> None:
    archive = tmp_path / "older.npz"
    np.savez_compressed(
        archive,
        edges=np.array([[0, 1], [2, 0]]),
        weights=np.array([0.4, 0.7]),
        features=np.ones((3, 2)),
    )

    loaded = DataLoader().load_similarity_matrix(str(archive))

    assert loaded.shape == (3, 3)
    assert loaded[0, 1] == pytest.approx(0.4)
    assert loaded[2, 0] == pytest.approx(0.7)


def test_cluster_edge_index_archive(tmp_path) -> None:
    archive = tmp_path / "cluster.npz"
    np.savez_compressed(
        archive,
        edge_index=np.array([[0, 2], [1, 0]]),
        edge_weight=np.array([0.4, 0.7]),
        num_nodes=3,
        features=np.ones((3, 2)),
    )

    loaded = DataLoader().load_similarity_matrix(str(archive))

    assert loaded.shape == (3, 3)
    assert loaded.nnz == 2
    assert loaded[0, 1] == pytest.approx(0.4)
    assert loaded[2, 0] == pytest.approx(0.7)


def test_declared_node_count_conflict_is_rejected(tmp_path) -> None:
    archive = tmp_path / "bad.npz"
    np.savez_compressed(
        archive,
        edge_index=np.array([[0], [1]]),
        edge_weight=np.array([0.4]),
        num_nodes=2,
        features=np.ones((3, 2)),
    )

    with pytest.raises(ValueError, match="num_nodes differs from feature rows"):
        DataLoader().load_similarity_matrix(str(archive))
