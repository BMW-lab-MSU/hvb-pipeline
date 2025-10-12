"""
This module provides the framework for the unsupervised of clustering hyperspectral bands.
The clustering algorithm is selected by the user when initializing the class.

Supported clustering methods:
    K-Means
    Spectral-Based
    Agglomerative Clustering
    Composite Score
    E-FDPC
    MRMR (Unsupervised)

Data should be preprocessed through the HyperspectralData class (see hyperspectral_data.py),
and must be 2D (samples × bands), with each band flattened into a column.
"""

import numpy as np
from sklearn.cluster import KMeans, SpectralClustering, AgglomerativeClustering
from sklearn.mixture import GaussianMixture
from joblib import Parallel, delayed


class GroupBands:
    def __init__(self, data, clustering_method: str = 'composite', n_clusters: int = 10,
                 random_state=42, weights=None, n_jobs: int = -1):
        """
        Initialize the GroupsBands object with data, clustering method, number of clusters,
        random state (if applicable), and weights (if applicable).

        Args:
            data (np.ndarray): shape = (num_samples, num_bands)
            clustering_method (str): clustering algorithm to use
            n_clusters (int): number of clusters for applicable algorithms (e.g., KMeans)
            random_state (int): random state of scikit learn algorithms (defaults to 42)
            weights (int list): weights for composite score algorith
            n_jobs (int): number of parallel jobs (-1 = use all available cores)
        """
        self.data = data
        self.n_clusters = n_clusters
        self.random_state = random_state
        self.clustering_method = clustering_method.lower()
        self.weights = weights or (1.0, 1.0)  # default weights
        self.n_jobs = n_jobs

        self.supported_methods = {
            'kmeans': self._kmeans,
            'spectral': self._spectral,
            'agglomerative': self._agglomerative,
            'composite': self._composite_score,
            'efdpc': self._efdpc,
            'umrmr': self._umrmr
        }

        if self.clustering_method not in self.supported_methods:
            raise ValueError(f"Unsupported clustering method: '{clustering_method}'. "
                             f"Available methods: {list(self.supported_methods.keys())}")

        self.clustered_data = self.supported_methods[self.clustering_method]()

    def _kmeans(self):
        """Applies K-means clustering to the spectral bands using band-wise feature vectors."""
        band_vectors = self.data.T
        kmeans = KMeans(n_clusters=self.n_clusters, random_state=self.random_state, n_init=10)
        labels = kmeans.fit_predict(band_vectors)
        clusters = {i: [] for i in range(self.n_clusters)}
        for band_index, cluster_id in enumerate(labels):
            clusters[cluster_id].append(band_index)
        return {"labels": labels, "groups": clusters}

    def _spectral(self):
        """Applies Spectral clustering to the spectral bands using band-wise feature vectors."""
        band_vectors = self.data.T
        spectral = SpectralClustering(n_clusters=self.n_clusters, random_state=self.random_state,
                                      affinity='nearest_neighbors', n_jobs=self.n_jobs)
        labels = spectral.fit_predict(band_vectors)
        clusters = {i: [] for i in range(self.n_clusters)}
        for band_index, cluster_id in enumerate(labels):
            clusters[cluster_id].append(band_index)
        return {"labels": labels, "groups": clusters}

    def _agglomerative(self):
        """Applies Agglomerative hierarchical clustering to the spectral bands."""
        band_vectors = self.data.T
        agglomerative = AgglomerativeClustering(n_clusters=self.n_clusters)
        labels = agglomerative.fit_predict(band_vectors)
        clusters = {i: [] for i in range(self.n_clusters)}
        for band_index, cluster_id in enumerate(labels):
            clusters[cluster_id].append(band_index)
        return {"labels": labels, "groups": clusters}

    def _composite_score(self):
        """
        Composite score-based clustering using MI and spectral proximity.
        Parallelized with joblib for MI computation.
        """
        lambda_, sigma = self.weights
        data = self.data
        n_bands = data.shape[1]

        # Parallel pairwise MI + proximity computation
        def compute_pair(i, j):
            mi = self.mutual_information(data[:, i], data[:, j])
            proximity = np.exp(-(i - j) ** 2 / (2 * sigma ** 2))
            return i, j, mi + lambda_ * proximity

        results = Parallel(n_jobs=self.n_jobs, backend="loky")(
            delayed(compute_pair)(i, j) for i in range(n_bands) for j in range(i + 1, n_bands)
        )

        score_matrix = np.zeros((n_bands, n_bands))
        for i, j, score in results:
            score_matrix[i, j] = score_matrix[j, i] = score

        # Thresholding and grouping (unchanged logic)
        threshold = np.percentile(score_matrix, 75)
        groups, assigned = [], set()
        for i in range(n_bands):
            if i in assigned:
                continue
            group = [i]
            for j in range(n_bands):
                if score_matrix[i, j] > threshold and j not in assigned:
                    group.append(j)
                    assigned.add(j)
            assigned.add(i)
            groups.append(sorted(group))

        # Merge or split groups if needed (unchanged)
        while len(groups) > self.n_clusters:
            groups.sort(key=len)
            g1, g2 = groups[0], groups[1]
            groups = groups[2:] + [sorted(g1 + g2)]
        while len(groups) < self.n_clusters:
            largest = max(groups, key=len)
            if len(largest) < 2:
                break
            mid = len(largest) // 2
            groups.remove(largest)
            groups.append(largest[:mid])
            groups.append(largest[mid:])

        return {"groups": {idx: g for idx, g in enumerate(groups)}}

    def _efdpc(self):
        """
        Uses the E-FDPC algorithm for separating and ranking bands.
        Parallelized similarity (D matrix) computation.
        """
        band_vectors = self.data  # shape: (num_samples, num_bands)
        _, L = band_vectors.shape

        # Parallel computation of pairwise squared distances
        def compute_row(i):
            diff = band_vectors[:, i][:, None] - band_vectors
            return np.sum(diff ** 2, axis=0)

        S = Parallel(n_jobs=self.n_jobs, backend="loky")(
            delayed(compute_row)(i) for i in range(L)
        )
        S = np.array(S)
        D = np.sqrt(S) / L

        # Density and distance to higher density
        D_s = np.sort(D.flatten())[::-1]
        idx = int(np.floor(L * (L - 1) * 0.02))
        d_ini = D_s[idx]
        d_c = d_ini / np.exp(self.n_clusters / L)

        rho = np.zeros(L)
        for i in range(L):
            for j in range(L):
                if j == i:
                    continue
                rho[i] += np.exp(-((D[i, j] / d_c) ** 2))

        I = np.argsort(rho)[::-1]
        delta = np.zeros(L)
        delta[I[0]] = -1
        for i in range(1, L):
            delta[I[i]] = np.max(D[I[i], :])
            for j in range(0, i - 1):
                if D[I[i], I[j]] < delta[I[i]]:
                    delta[I[i]] = D[I[i], I[j]]
        delta[I[0]] = np.max(delta)

        # Compute gamma and select top n_clusters bands
        rho = (rho - np.min(rho)) / (np.max(rho) - np.min(rho))
        delta = (delta - np.min(delta)) / (np.max(delta) - np.min(delta))
        gamma = rho * (delta ** delta)

        I = np.argsort(gamma)[::-1]
        top_bands = I[:self.n_clusters]

        # Group remaining bands by highest MI with top bands
        groups = {i: [int(band)] for i, band in enumerate(top_bands)}
        assigned = set(top_bands)

        for band in range(L):
            if band in assigned:
                continue
            # Compute MI with each top band
            mi_scores = [self.mutual_information(band_vectors[:, band], band_vectors[:, top_band])
                        for top_band in top_bands]
            best_top_idx = np.argmax(mi_scores)
            groups[best_top_idx].append(int(band))

        return {"groups": groups, "centers": top_bands}


    def _umrmr(self):
        """
        Unsupervised MRMR. Parallelized mutual information matrix computation.
        """
        band_vectors = self.data.T
        num_bands = band_vectors.shape[0]

        # Parallel MI matrix computation
        def compute_mi(i, j):
            return i, j, self.mutual_information(band_vectors[i], band_vectors[j])

        results = Parallel(n_jobs=self.n_jobs, backend="loky")(
            delayed(compute_mi)(i, j) for i in range(num_bands) for j in range(i + 1, num_bands)
        )

        mi_matrix = np.zeros((num_bands, num_bands))
        for i, j, mi in results:
            mi_matrix[i, j] = mi_matrix[j, i] = mi

        relevance = np.sum(mi_matrix, axis=1) / (num_bands - 1)

        # Greedy UmRMR selection (unchanged logic)
        selected, remaining = [], list(range(num_bands))
        for _ in range(self.n_clusters):
            best_band = max(remaining,
                            key=lambda i: relevance[i] - (np.mean([mi_matrix[i, j] for j in selected]) if selected else 0))
            selected.append(best_band)
            remaining.remove(best_band)

        # Grouping step (unchanged)
        groups = {i: [] for i in range(len(selected))}
        center_map = {center: i for i, center in enumerate(selected)}
        for i in range(num_bands):
            best_parent = max(selected, key=lambda j: mi_matrix[i, j])
            groups[center_map[best_parent]].append(i)

        labels = np.zeros(num_bands, dtype=int)
        for group_id, members in groups.items():
            for i in members:
                labels[i] = group_id

        return {"labels": labels, "groups": groups, "centers": selected}

    def get_band_centers(self):
        """Returns the center of the grouped bands for estmax and efdpc."""
        return self.clustered_data.get("centers", None)

    def get_groups(self):
        """Returns the clustering result (band groups)."""
        return self.clustered_data["groups"]

    @staticmethod
    def entropy(x, bins=64):
        hist, _ = np.histogram(x, bins=bins, density=True)
        hist = hist[hist > 0]
        return -np.sum(hist * np.log(hist))

    @staticmethod
    def mutual_information(x, y, bins=32):
        """Compute mutual information between two bands."""
        c_xy, _, _ = np.histogram2d(x, y, bins=bins)
        c_xy = c_xy / np.sum(c_xy)
        px, py = np.sum(c_xy, axis=1), np.sum(c_xy, axis=0)
        px_py = np.outer(px, py)
        mask = c_xy > 0
        return np.sum(c_xy[mask] * np.log(c_xy[mask] / px_py[mask]))
