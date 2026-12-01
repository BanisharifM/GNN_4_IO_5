"""
Build k-NN graphs from AIIO-preprocessed Darshan CSVs using sklearn BallTree.
Edge weight = 1 / (distance + epsilon), per the paper's claim.

Builds ONE BallTree index, queries at k_max once, then derives all smaller k
graphs by truncation. This avoids re-querying the index for each k.

Output layout (per --output-dir):
    features.npz                       (shared across all k; N x F + target)
    k<N>/similarity_graph.pt           (edge_index, edge_weight, num_nodes)
    k<N>/similarity_graph.npz          (same content + features + target)

Both formats are accepted by src/data/dataset.py:IOPerformanceGraphDataset.
"""

import argparse
import logging
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

logger = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--features-csv', required=True,
                   help='Path to AIIO normalized CSV (45 features + tag).')
    p.add_argument('--output-dir', required=True,
                   help='Output directory; subdirs k<N>/ created per k value.')
    p.add_argument('--k-list', type=int, nargs='+', default=[20, 30, 50, 100],
                   help='List of k values for k-NN graph construction.')
    p.add_argument('--leaf-size', type=int, default=40,
                   help='BallTree leaf_size (sklearn default 40).')
    p.add_argument('--n-jobs', type=int, default=-1,
                   help='Parallel jobs for kneighbors query.')
    p.add_argument('--epsilon', type=float, default=1e-6,
                   help='Small constant added to distance for inverse-distance weighting.')
    p.add_argument('--standardize', action=argparse.BooleanOptionalAction,
                   default=True,
                   help='Apply zero-mean unit-variance standardization before distance.')
    p.add_argument('--neighbor-query', choices=('nonself', 'archived-skip-first'),
                   default='nonself',
                   help='Use the archived skip-first query only to reproduce old graphs.')
    return p.parse_args()


def query_nonself_neighbors(
    nn: NearestNeighbors, n: int, k: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Query fitted samples while excluding each sample's own index."""
    distances, indices = nn.kneighbors(X=None, n_neighbors=k)
    if distances.shape != (n, k) or indices.shape != (n, k):
        raise ValueError('unexpected k-NN query shape')
    if np.any(indices == np.arange(n)[:, None]):
        raise ValueError('k-NN query returned a self-neighbor')
    return distances, indices


def query_archived_neighbors(
    nn: NearestNeighbors, features: np.ndarray, k: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Reproduce the historical k+1 query followed by a first-row drop.

    Ties can leave self edges in the archived result. This mode exists only
    for exact replay of saved graphs; use nonself for new experiments.
    """
    distances, indices = nn.kneighbors(features, n_neighbors=k + 1)
    return distances[:, 1:], indices[:, 1:]


def main() -> None:
    args = parse_args()
    logging.basicConfig(level=logging.INFO, format='%(message)s')
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)

    logger.info('[build_knn] loading %s', args.features_csv)
    t0 = time.time()
    df = pd.read_csv(args.features_csv, dtype=np.float64)
    logger.info('  shape=%s, first cols=%s, last cols=%s',
                df.shape, list(df.columns[:3]), list(df.columns[-2:]))

    if 'tag' not in df.columns:
        raise ValueError("Expected 'tag' column in CSV.")
    feat_cols = [c for c in df.columns if c != 'tag']
    if len(feat_cols) != 45:
        logger.warning('  %d feature cols (expected 45)', len(feat_cols))

    X = df[feat_cols].values.astype(np.float64)
    y = df['tag'].values.astype(np.float64)
    n = X.shape[0]
    k_max = max(args.k_list)
    if k_max >= n or min(args.k_list) < 1:
        raise ValueError('k values must be positive and smaller than the row count')
    logger.info('  N=%d, features=%d, y=[%.4f, %.4f]',
                n, X.shape[1], y.min(), y.max())
    logger.info('  load took %.1fs', time.time() - t0)

    # Standardize features (matches paper Section 4.2)
    if args.standardize:
        logger.info('[build_knn] standardizing features (zero mean, unit variance)')
        t1 = time.time()
        scaler = StandardScaler()
        X_dist = scaler.fit_transform(X).astype(np.float64)
        logger.info('  X_dist mean=%.6f, std=%.6f, took %.1fs',
                    X_dist.mean(), X_dist.std(), time.time() - t1)
    else:
        X_dist = X

    # Build a single BallTree index, query once at k_max
    logger.info('[build_knn] building BallTree (k_max=%d, leaf_size=%d)',
                k_max, args.leaf_size)
    t2 = time.time()
    nn = NearestNeighbors(
        n_neighbors=k_max,
        algorithm='ball_tree',
        leaf_size=args.leaf_size,
        n_jobs=args.n_jobs,
        metric='euclidean',
    )
    nn.fit(X_dist)
    logger.info('  fit took %.1fs', time.time() - t2)

    logger.info('[build_knn] querying k_max=%d neighbors', k_max)
    t3 = time.time()
    if args.neighbor_query == 'archived-skip-first':
        distances, indices = query_archived_neighbors(nn, X_dist, k_max)
    else:
        distances, indices = query_nonself_neighbors(nn, n, k_max)
    logger.info('  query took %.1fs, distances shape=%s',
                time.time() - t3, distances.shape)

    # Save shared features.npz (used by dataset loader if it falls back from CSV)
    feat_npz_path = out / 'features.npz'
    logger.info('[build_knn] saving features to %s', feat_npz_path)
    np.savez_compressed(
        feat_npz_path,
        features=X.astype(np.float32),
        features_standardized=X_dist.astype(np.float32),
        target=y.astype(np.float32),
        feature_names=np.array(feat_cols),
    )
    logger.info('  features.npz size: %.1f MB', feat_npz_path.stat().st_size / 1e6)

    # For each k, slice the top-k neighbors and save graph files
    for k in sorted(args.k_list):
        kdir = out / f'k{k}'
        kdir.mkdir(exist_ok=True)

        d_k = distances[:, :k]
        i_k = indices[:, :k]

        sources = np.repeat(np.arange(n, dtype=np.int64), k)
        targets = i_k.flatten().astype(np.int64)
        edge_index = np.stack([sources, targets], axis=0)                 # [2, N*k]
        edge_weight = (1.0 / (d_k.flatten() + args.epsilon)).astype(np.float32)

        logger.info('[build_knn] k=%3d: edges=%10d, d=[%.4f,%.4f], w=[%.3e,%.3e]',
                    k, edge_index.shape[1], d_k.min(), d_k.max(),
                    edge_weight.min(), edge_weight.max())

        # degree_counts is constant k for k-NN, but we save it for compatibility
        # with the existing pipeline that reads this field.
        degree_counts = np.full(n, k, dtype=np.int64)
        timestamp = datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')

        # Save .pt (PyG-compatible). Keys mirror compute_similarity_1M.py output.
        pt_path = kdir / 'similarity_graph.pt'
        torch.save({
            'edge_index': torch.from_numpy(edge_index),
            'edge_weight': torch.from_numpy(edge_weight),
            'num_nodes': int(n),
            'degree_counts': torch.from_numpy(degree_counts),
            'timestamp': timestamp,
            'k': int(k),
            'method': 'ball_tree_knn',
            'epsilon': float(args.epsilon),
            'standardized': bool(args.standardize),
            'neighbor_query': args.neighbor_query,
        }, pt_path)

        # Save .npz with the same graph content + features + target
        npz_path = kdir / 'similarity_graph.npz'
        np.savez_compressed(
            npz_path,
            edge_index=edge_index,
            edge_weight=edge_weight,
            num_nodes=np.int64(n),
            features=X.astype(np.float32),
            target=y.astype(np.float32),
        )

        logger.info('  saved %s (%.1f MB) + %s (%.1f MB)',
                    pt_path.name, pt_path.stat().st_size / 1e6,
                    npz_path.name, npz_path.stat().st_size / 1e6)

    total = time.time() - t0
    logger.info('[build_knn] done in %.1fs (%.1f min)', total, total / 60)


if __name__ == '__main__':
    main()
