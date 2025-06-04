"""
This module provides the framework for clustering hyperspectral bands.
The clustering algorithm is selected by the user when initializing the class.

Supported clustering methods:
    K-Means
    Spectral-Based
    Agglomerative Clustering
    Composite Score

Data should be preprocessed through the HyperspectralData class (see hyperspectral_data.py),
and must be 2D (samples × bands), with each band flattened into a column.
"""

import numpy as np
from sklearn.cluster import KMeans, SpectralClustering, AgglomerativeClustering
from sklearn.metrics import mutual_info_score

class GroupBands:
    def __init__(self, data, clustering_method: str = 'composite', n_clusters: int = 10, random_state = 11, weights = None):
        """
        Parameters:
            data (np.ndarray): shape = (num_samples, num_bands)
            clustering_method (str): clustering algorithm to use
            n_clusters (int): number of clusters for applicable algorithms (e.g., KMeans)
        """
        self.data = data
        self.n_clusters = n_clusters
        self.random_state = random_state
        self.clustering_method = clustering_method.lower()
        self.weights = weights or (1.0, 1.0, 1.0, 1.0)  # default weights

        self.supported_methods = {
            'kmeans' : self._kmeans,
            'spectral' : self._spectral,
            'agglomerative' : self._agglomerative,
            'composite' : self._composite_score
        }

        if self.clustering_method not in self.supported_methods:
            raise ValueError(f"Unsupported clustering method: '{clustering_method}'. "
                             f"Available methods: {list(self.supported_methods.keys())}")
        
        self.clustered_data = self.supported_methods[self.clustering_method]()

    def _kmeans(self):
        """
        Applies K-means clustering to the spectral bands using band-wise feature vectors.
        Returns:
            Dictionary with cluster labels and grouped band indices.
        """
        # Transpose so that each band is a feature vector: (bands, pixels)
        band_vectors = self.data.T  # shape: (num_bands, num_samples)
        
        # Run K-means
        kmeans = KMeans(n_clusters=self.n_clusters, random_state=self.random_state)
        labels = kmeans.fit_predict(band_vectors)

        # Group band indices by cluster
        clusters = {i: [] for i in range(self.n_clusters)}
        for band_index, cluster_id in enumerate(labels):
            clusters[cluster_id].append(band_index)

        return {"labels": labels, "groups": clusters}

    def _spectral(self):
        """
        Applies Spectral clustering to the spectral bands using band-wise feature vectors.
        Returns:
            Dictionary with cluster labels and grouped band indices.
        """
        # Transpose so that each band is a feature vector: (bands, pixels)
        band_vectors = self.data.T  # shape: (num_bands, num_samples)   

        # Run Spectral Clustering
        spectral = SpectralClustering(n_clusters=self.n_clusters, random_state=self.random_state, affinity='nearest_neighbors')
        labels = spectral.fit_predict(band_vectors)

        # Group band indices by cluster
        clusters = {i: [] for i in range(self.n_clusters)}
        for band_index, cluster_id in enumerate(labels):
            clusters[cluster_id].append(band_index)

        return {"labels": labels, "groups": clusters}

    def _agglomerative(self):
        """
        Applies Agglomerative hierarchical clustering to the spectral bands using band-wise 
        feature vectors.
        Returns:
            Dictionary with cluster labels and grouped band indices.
        """
        # Transpose so that each band is a feature vector: (bands, pixels)
        band_vectors = self.data.T  # shape: (num_bands, num_samples)   

        # Run Spectral Clustering
        agglomerative = AgglomerativeClustering(n_clusters=self.n_clusters)
        labels = agglomerative.fit_predict(band_vectors)

        # Group band indices by cluster
        clusters = {i: [] for i in range(self.n_clusters)}
        for band_index, cluster_id in enumerate(labels):
            clusters[cluster_id].append(band_index)
        return {"labels": labels, "groups": clusters}

    def _composite_score(self):  
        """
        Composite score-based clustering using MI, entropy, correlation, and spectral proximity.
        Returns:
             Dictionary of clusters.
        """
        alpha, beta, gamma, delta = self.weights
        data = self.data
        n_bands = data.shape[1]

        score_matrix = np.zeros((n_bands, n_bands))

        # Compute pairwise composite scores
        for i in range(n_bands):
            xi = data[:, i]
            for j in range(i + 1, n_bands):
                xj = data[:, j]
                mi = self.mutual_information(xi, xj)
                ent = (self.entropy(xi) + self.entropy(xj)) / 2
                corr = np.corrcoef(xi, xj)[0, 1]
                proximity = 1 / (abs(i - j) + 1e-6)

                score = (alpha * mi +
                        beta * ent +
                        gamma * (abs(corr)) +
                        delta * proximity)

                score_matrix[i, j] = score_matrix[j, i] = score

        # Simple clustering: connect bands with score > threshold
        threshold = np.percentile(score_matrix, 75)  # Top 10% of scores
        groups = []
        assigned = set()

        for i in range(n_bands):
            if i in assigned:
                continue
            group = [i]
            for j in range(n_bands):
                if score_matrix[i, j] > threshold and j not in assigned:
                    group.append(j)
                    assigned.add(j)
            assigned.add(i)
            groups.append(sorted(set(group)))

        return {"groups": {idx: g for idx, g in enumerate(groups)}}

    def _band_select(self):
        """
        Calculates XXX metric for seperating bands. The n_clusters top bands
        are chosen as the representative band. Bands near this are then grouped together.
        Returns:
            Dictionary with cluster labels and grouped band indices
        """
        
        # adjacent bands in the highest

    def get_groups(self):
        """
        Returns the clustering result (band groups).
        """
        return self.clustered_data["groups"]
    
    @staticmethod
    def entropy(x, bins=64):
        hist, _ = np.histogram(x, bins=bins, density=True)
        hist = hist[hist > 0]
        return -np.sum(hist * np.log(hist))

    @staticmethod
    def mutual_information(x, y, bins=32):
    # Compute 2D histogram
        c_xy, _, _ = np.histogram2d(x, y, bins=bins)
        c_xy = c_xy / np.sum(c_xy)  # Normalize to get joint probability

        # Compute marginal distributions
        px = np.sum(c_xy, axis=1)  # shape (bins,)
        py = np.sum(c_xy, axis=0)  # shape (bins,)

        # Compute outer product of marginals
        px_py = np.outer(px, py)

        # Avoid division by zero and log(0)
        mask = c_xy > 0
        return np.sum(c_xy[mask] * np.log(c_xy[mask] / px_py[mask]))    