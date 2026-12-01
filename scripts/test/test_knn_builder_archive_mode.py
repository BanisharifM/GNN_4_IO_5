"""Check both neighbor queries used to build saved graph archives."""

import numpy as np
from sklearn.neighbors import NearestNeighbors

from cluster2026.scripts.build_knn_balltree import (
    query_archived_neighbors,
    query_nonself_neighbors,
)


def test_archived_query_replays_skip_first_with_distance_ties() -> None:
    features = np.array([[0.0], [0.0], [0.0], [0.0], [1.0]])
    neighbors = NearestNeighbors(n_neighbors=3, algorithm="ball_tree").fit(features)

    archived_distances, archived_indices = query_archived_neighbors(
        neighbors, features, 2,
    )
    direct_distances, direct_indices = neighbors.kneighbors(features, n_neighbors=3)
    nonself_distances, nonself_indices = query_nonself_neighbors(neighbors, 5, 2)

    np.testing.assert_array_equal(archived_distances, direct_distances[:, 1:])
    np.testing.assert_array_equal(archived_indices, direct_indices[:, 1:])
    assert np.any(archived_indices == np.arange(5)[:, None])
    assert not np.any(nonself_indices == np.arange(5)[:, None])
    assert nonself_distances.shape == archived_distances.shape == (5, 2)
