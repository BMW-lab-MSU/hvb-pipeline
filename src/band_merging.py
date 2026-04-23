"""
This module provides functionality for merging groups of hyperspectral bands
into virtual bands using a variety of unsupervised weighting schemes.

Supported merge methods:
    - 'entropy'            : Higher weight for bands with higher entropy.
    - 'inverse_redundancy' : Higher weight for bands that are less correlated
                             with the others in the group.
    - 'pca'                : Weights derived from the first principal component
                             of the group.
    - 'uniform'            : Equal weight for all bands in a group.
"""

import numpy as np
from scipy.stats import entropy
from sklearn.decomposition import PCA

class MergeBands:
    def __init__(self, data, groups, method=None):
        """
        Initialize the MergeBands object with data, group assignments, and selected merge method.

        Args:
            data: ndarray of shape (samples, bands)
            groups: dict {group_id: list of band indices}
            method: str, one of ['entropy', 'inverse_redundancy', 'pca', 'uniform']
        """
        self.data = data
        self.groups = groups
        self.method = method.lower() if method is not None else 'uniform'

        self.supported_methods = {
            'entropy': self._entropy_weights,
            'inverse_redundancy': self._inverse_redundancy_weights,
            'pca': self._pca_weights,
            'uniform': self._uniform_weights
        }

        if self.method not in self.supported_methods:
            raise ValueError(f"Unsupported merge method: '{self.method}'. "
                             f"Available methods: {list(self.supported_methods.keys())}")

    def merge(self, return_weights: bool = False, return_band_indices: bool = True):
        """
        Merge each group into a virtual band using the selected unsupervised method.

        Args:
            return_weights (bool): If True, also return weights used for each group.
            return_band_indices (bool): If True, store the band indices alongside weights.

        Returns:
            If return_weights is False:
                virtual_bands: ndarray of shape (samples, num_groups)
            If return_weights is True:
                virtual_bands: ndarray of shape (samples, num_groups)
                weights_by_group: dict[group_id] -> dict with:
                    - "bands": list of band indices (optional)
                    - "weights": ndarray of weights aligned with those band indices
        """
        virtual_bands = []
        weights_by_group = {}  # only used if return_weights=True

        for group_id, band_indices in self.groups.items():
            group_data = self.data[:, band_indices]

            # --- Safe guard for empty group ---
            if group_data.shape[1] == 0:
                # Just create a zero vector if group is empty
                virtual_bands.append(np.zeros(group_data.shape[0], dtype=np.float32))

                if return_weights:
                    weights_by_group[group_id] = {
                        **({"bands": list(band_indices)} if return_band_indices else {}),
                        "weights": np.array([], dtype=np.float32)
                    }
                continue

            weight_func = self.supported_methods[self.method]
            weights = weight_func(group_data)

            # --- Safe guard for empty weights ---
            if weights.size == 0:
                virtual_bands.append(np.zeros(group_data.shape[0], dtype=np.float32))
            else:
                # Ensure float32 to reduce memory pressure
                weights = np.asarray(weights, dtype=np.float32)
                virtual_band = group_data @ weights
                virtual_bands.append(np.asarray(virtual_band, dtype=np.float32))

            if return_weights:
                weights_by_group[group_id] = {
                    **({"bands": list(band_indices)} if return_band_indices else {}),
                    "weights": np.asarray(weights, dtype=np.float32) if weights.size else np.array([], dtype=np.float32)
                }

        virtual_bands = np.stack(virtual_bands, axis=1).astype(np.float32, copy=False)

        if return_weights:
            return virtual_bands, weights_by_group
        return virtual_bands

    # -----------------------------
    # Weighting Methods
    # -----------------------------
    def _entropy_weights(self, group_data, bins=64):
        """
        Compute band weights based on per-band entropy. Bands with higher
        entropy receive larger weights.

        Args:
            group_data (ndarray): Data for a single group with shape
                (num_samples, num_group_bands).
            bins (int): Number of histogram bins used to estimate entropy.

        Returns:
            ndarray: Normalized weights of shape (num_group_bands,).
        """
        if group_data.shape[1] == 1:
            return np.array([1.0], dtype=np.float32)
        ent = []
        for i in range(group_data.shape[1]):
            hist, _ = np.histogram(group_data[:, i], bins=bins, density=True)
            hist += 1e-10
            ent.append(entropy(hist))
        weights = np.array(ent, dtype=np.float32)
        s = np.sum(weights)
        return weights / s if s != 0 else np.ones_like(weights) / len(weights)

    def _inverse_redundancy_weights(self, group_data):
        """
        Compute band weights inversely proportional to redundancy, where
        redundancy is approximated via the absolute correlation matrix.

        Args:
            group_data (ndarray): Data for a single group with shape
                (num_samples, num_group_bands).

        Returns:
            ndarray: Normalized weights of shape (num_group_bands,).
        """
        if group_data.shape[1] == 0:
            return np.array([], dtype=np.float32)
        if group_data.shape[1] == 1:
            return np.array([1.0], dtype=np.float32)

        # Force float32 to avoid huge float64 allocations
        X = np.asarray(group_data, dtype=np.float32)

        # IMPORTANT: np.corrcoef returns float64 by default and can allocate big
        # matrices if dimensions are wrong. group_data should be (samples, group_size).
        # Corr should be (group_size, group_size).
        corr = np.corrcoef(X.T)
        corr = np.asarray(corr, dtype=np.float32)

        redundancy = np.sum(np.abs(corr), axis=1) - 1.0
        inv_redundancy = 1.0 / (redundancy + 1e-5)
        s = np.sum(inv_redundancy)
        return (inv_redundancy / s).astype(np.float32, copy=False) if s != 0 else np.ones_like(inv_redundancy) / len(inv_redundancy)

    def _pca_weights(self, group_data):
        """
        Compute band weights using the absolute loadings of the first
        principal component.

        Args:
            group_data (ndarray): Data for a single group with shape
                (num_samples, num_group_bands).

        Returns:
            ndarray: Normalized weights of shape (num_group_bands,).
        """
        if group_data.shape[1] == 0:
            return np.array([], dtype=np.float32)
        if group_data.shape[1] == 1:
            return np.array([1.0], dtype=np.float32)

        X = np.asarray(group_data, dtype=np.float32)
        pca = PCA(n_components=1)
        pca.fit(X)
        weights = np.abs(pca.components_[0]).astype(np.float32, copy=False)
        s = np.sum(weights)
        return weights / s if s != 0 else np.ones_like(weights) / len(weights)

    def _uniform_weights(self, group_data):
        """
        Assign equal weight to all bands in the group.

        Args:
            group_data (ndarray): Data for a single group with shape
                (num_samples, num_group_bands).

        Returns:
            ndarray: Normalized uniform weights of shape (num_group_bands,).
        """
        if group_data.shape[1] == 0:
            return np.array([], dtype=np.float32)
        n = group_data.shape[1]
        return (np.ones(n, dtype=np.float32) / n)
