"""
This module provides the framework for clustering hyperspectral bands.
The clustering algorithm is selected by the user when initializing the class.

Supported clustering methods:
    K-Means
    Spectral-Based
    Agglomerative Clustering
    Composite Score
    Expectation-Maximization
    E-FDPC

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
            'composite' : self._composite_score,
            'efdpc' : self._efdpc,
            'estmax' : self._estmax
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
        threshold = np.percentile(score_matrix, 90)  # Top 10% of scores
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

    def _efdpc(self):
        """
        Uses the E-FDPC algorithm for seperating and ranking bands. The n_clusters top bands
        are chosen as the representative band. Bands near this are then grouped together.
        Returns:
            Dictionary with cluster labels and grouped band indices
        """
        
        band_vectors = self.data  # shape: (num_samples, num_bands)   

        # Calculate Similiarity Matrix (S -> D)
        _, L = np.shape(band_vectors)
        S = np.zeros((L, L))
        for i in range(L):
            for j in range(L):
                diff = band_vectors[:, i] - band_vectors[:, j]  # compare columns
                S[i, j] = np.sum(diff ** 2)
        D = np.sqrt(S) / L

        # E-FDPC
        D_s = np.sort(D.flatten())[::-1]
        idx = int(np.floor(L * (L - 1) * 0.02))
        d_ini = D_s[idx]
        d_c = d_ini / np.exp(self.n_clusters / L)
        rho = np.zeros(L)
        for i in range(L):
            for j in range(L):
                if j == i:
                    continue
                rho[i] = rho[i] + np.exp(-((D[i,j]/d_c)**2))
        I = np.argsort(rho)[::-1]
        delta = np.zeros(L)
        delta[I[0]] = -1
        for i in range(1,L):
            delta[I[i]] = np.max(D[i,:])
            for j in range(0,i-1):
                if D[I[i],I[j]] < delta[I[i]]:
                    delta[I[i]] = D[I[i],I[j]]
        delta[I[0]] = np.max(delta)
        rho = (rho - np.min(rho)) / (np.max(rho) - np.min(rho))
        delta = (delta - np.min(delta)) / (np.max(delta) - np.min(delta))
        gamma = rho * (delta**delta)
        I = np.argsort(gamma)[::-1]
        top_bands = I[:self.n_clusters]

        return top_bands

    def _estmax(self):
        """
        Estimation-Maximation based clustering.
        Returns:
            Dictionary with cluster labels and grouped band indices
        """
        # Transpose so that each band is a feature vector: (bands, pixels)
        band_vectors = self.data.T  # shape: (num_bands, num_samples)   

        [d,N] = np.shape(band_vectors)
        M = self.n_clusters

        mu_m = 2

    def get_band_centers(self):
        """
        Returns the center of the bands.
        """
        return self.clustered_data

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