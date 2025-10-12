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

    def merge(self):
        """
        Merge each group into a virtual band using the selected unsupervised method.

        Returns:
            virtual_bands: ndarray of shape (samples, num_groups)
        """
        virtual_bands = []

        for group_id, band_indices in self.groups.items():
            group_data = self.data[:, band_indices]

            # --- Safe guard for empty group ---
            if group_data.shape[1] == 0:
                # Just create a zero vector if group is empty
                virtual_bands.append(np.zeros(group_data.shape[0]))
                continue

            weight_func = self.supported_methods[self.method]
            weights = weight_func(group_data)

            # --- Safe guard for empty weights ---
            if weights.size == 0:
                virtual_bands.append(np.zeros(group_data.shape[0]))
            else:
                virtual_band = group_data @ weights
                virtual_bands.append(virtual_band)

        return np.stack(virtual_bands, axis=1)

    # -----------------------------
    # Weighting Methods
    # -----------------------------
    def _entropy_weights(self, group_data, bins=64):
        if group_data.shape[1] == 1:
            return np.array([1.0])
        ent = []
        for i in range(group_data.shape[1]):
            hist, _ = np.histogram(group_data[:, i], bins=bins, density=True)
            hist += 1e-10
            ent.append(entropy(hist))
        weights = np.array(ent)
        return weights / np.sum(weights)

    def _inverse_redundancy_weights(self, group_data):
        if group_data.shape[1] == 0:
            return np.array([])
        if group_data.shape[1] == 1:
            return np.array([1.0])
        corr = np.corrcoef(group_data.T)
        redundancy = np.sum(np.abs(corr), axis=1) - 1
        inv_redundancy = 1 / (redundancy + 1e-5)
        return inv_redundancy / np.sum(inv_redundancy)

    def _pca_weights(self, group_data):
        if group_data.shape[1] == 0:
            return np.array([])
        if group_data.shape[1] == 1:
            return np.array([1.0])
        pca = PCA(n_components=1)
        pca.fit(group_data)
        weights = np.abs(pca.components_[0])
        return weights / np.sum(weights)

    def _uniform_weights(self, group_data):
        if group_data.shape[1] == 0:
            return np.array([])
        n = group_data.shape[1]
        return np.ones(n) / n
