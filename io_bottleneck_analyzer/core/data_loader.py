"""
Data loader for training features and similarity matrices
"""
import logging
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp

logger = logging.getLogger(__name__)


class DataLoader:
    """Handles loading of training data and similarity matrices"""
    
    def __init__(self):
        """Initialize data loader"""
        self.training_features = None
        self.similarity_matrix = None
        self.feature_names = None
    
    def load_training_features(self, features_path: str) -> np.ndarray:
        """
        Load training features from CSV
        
        Args:
            features_path: Path to features CSV file
            
        Returns:
            Numpy array of features
        """
        features_path = Path(features_path)
        if not features_path.exists():
            raise FileNotFoundError(f"Training features not found: {features_path}")
        
        logger.info(f"Loading training features from: {features_path}")
        df = pd.read_csv(features_path)
        
        # Store feature names
        self.feature_names = [col for col in df.columns if col != 'tag']
        
        # Remove tag column if present
        if 'tag' in df.columns:
            df = df.drop('tag', axis=1)
        
        self.training_features = df.values.astype(np.float32)
        logger.info(f"Loaded {len(self.training_features):,} training samples "
                   f"with {self.training_features.shape[1]} features")
        
        return self.training_features
    
    def load_similarity_matrix(self, matrix_path: str) -> sp.spmatrix:
        """
        Load similarity matrix from an npz file.

        Three on-disk formats are supported:

        1. scipy.sparse npz, written by `scipy.sparse.save_npz`. This is
           the canonical format and the historical default.
        2. The older GraphXIO archive with `edges` (E x 2) and `weights` (E,).
        3. The Cluster graph archive with `edge_index` (2 x E),
           `edge_weight` (E,), and `num_nodes`.

        Project archives are converted to CSR in memory. The on-disk file
        is not modified.

        Args:
            matrix_path: Path to similarity matrix npz file.

        Returns:
            Sparse similarity matrix.
        """
        matrix_path = Path(matrix_path)
        if not matrix_path.exists():
            raise FileNotFoundError(f"Similarity matrix not found: {matrix_path}")

        logger.info(f"Loading similarity matrix from: {matrix_path}")
        try:
            mat = sp.load_npz(matrix_path)
            logger.info(
                f"Loaded similarity matrix (scipy sparse) with shape: {mat.shape}, nnz={mat.nnz}"
            )
            self.similarity_matrix = mat
            return self.similarity_matrix
        except (ValueError, OSError) as scipy_err:
            with np.load(matrix_path, allow_pickle=False) as npz:
                keys = set(npz.files)
                if {'edges', 'weights'} <= keys:
                    edges = npz['edges']
                    weights = npz['weights']
                    if edges.ndim != 2 or edges.shape[1] != 2:
                        raise ValueError(f"expected edges with shape (E, 2): {edges.shape}")
                    row, col = edges[:, 0], edges[:, 1]
                elif {'edge_index', 'edge_weight'} <= keys:
                    edges = npz['edge_index']
                    weights = npz['edge_weight']
                    if edges.ndim != 2 or edges.shape[0] != 2:
                        raise ValueError(f"expected edge_index with shape (2, E): {edges.shape}")
                    row, col = edges[0], edges[1]
                else:
                    raise ValueError(
                        f"unsupported similarity archive {matrix_path}: "
                        f"Scipy error: {scipy_err}; available keys: {sorted(keys)}"
                    ) from scipy_err

                if not np.issubdtype(edges.dtype, np.integer):
                    raise ValueError("edge indices must be integers")
                if weights.ndim != 1 or weights.shape[0] != row.shape[0]:
                    raise ValueError("one edge weight is required per edge")
                if not np.issubdtype(weights.dtype, np.number) or not np.isfinite(weights).all():
                    raise ValueError("edge weights must be finite numbers")

                declared_nodes = int(npz['num_nodes']) if 'num_nodes' in keys else None
                feature_nodes = int(npz['features'].shape[0]) if 'features' in keys else None
                if (declared_nodes is not None and feature_nodes is not None
                        and declared_nodes != feature_nodes):
                    raise ValueError("num_nodes differs from feature rows")
                n = declared_nodes if declared_nodes is not None else feature_nodes
                if n is None:
                    if row.size == 0:
                        raise ValueError("empty edge archive needs num_nodes or features")
                    n = int(max(row.max(), col.max())) + 1
                if n <= 0 or (row.size and (min(row.min(), col.min()) < 0
                                                or max(row.max(), col.max()) >= n)):
                    raise ValueError("edge index outside declared node range")

            mat = sp.csr_matrix((weights, (row, col)), shape=(n, n))
            logger.info("Loaded project similarity archive as CSR: shape=%s, nnz=%d",
                        mat.shape, mat.nnz)
            self.similarity_matrix = mat
            return mat
    
    def load_test_sample(self, test_path: str) -> tuple[np.ndarray, float]:
        """
        Load test sample from CSV
        
        Args:
            test_path: Path to test sample CSV
            
        Returns:
            Tuple of (features, actual_tag)
        """
        test_path = Path(test_path)
        if not test_path.exists():
            raise FileNotFoundError(f"Test sample not found: {test_path}")
        
        logger.info(f"Loading test sample from: {test_path}")
        df = pd.read_csv(test_path)
        
        # Extract first row
        features = df.iloc[0, :-1].values.astype(np.float32)
        actual_tag = df.iloc[0, -1]
        
        logger.info(f"Loaded test sample with {len(features)} features")
        return features, actual_tag
    
    def validate_features(self, features: np.ndarray) -> bool:
        """
        Validate that features match expected format
        
        Args:
            features: Features array to validate
            
        Returns:
            True if valid
        """
        expected_features = 45  # Base POSIX features
        if features.shape[-1] not in [expected_features, expected_features + 4]:
            logger.warning(f"Unexpected feature count: {features.shape[-1]}")
            return False
        return True
