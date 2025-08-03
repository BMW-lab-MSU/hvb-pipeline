"""
This module provides the framework for the unsupervised of clustering hyperspectral bands.
The clustering algorithm is selected by the user when initializing the class.

Supported clustering methods:
    K-Means
    Spectral-Based
    Agglomerative Clustering
    Composite Score
    Expectation-Maximization
    E-FDPC
    MRMR (Unsupervised)

Data should be preprocessed through the HyperspectralData class (see hyperspectral_data.py),
and must be 2D (samples × bands), with each band flattened into a column.
"""

import numpy as np
from sklearn.cluster import KMeans, SpectralClustering, AgglomerativeClustering
from sklearn.metrics import mutual_info_score
from sklearn.mixture import GaussianMixture

class GroupBands:
    def __init__(self, data, clustering_method: str = 'composite', n_clusters: int = 10, random_state = 42, weights = None):
        """
        Initialize the GroupsBands object with data, clustering method, number of clusters,
        random state (if applicable), and weights (if applicable).

        Args:
            data (np.ndarray): shape = (num_samples, num_bands)
            clustering_method (str): clustering algorithm to use
            n_clusters (int): number of clusters for applicable algorithms (e.g., KMeans)
            random_state (int): random state of scikit learn algorithms (defaults to 42)
            weights (int list): weights for composite score algorith
        """
        self.data = data
        self.n_clusters = n_clusters
        self.random_state = random_state
        self.clustering_method = clustering_method.lower()
        self.weights = weights or (1.0, 1.0)  # default weights

        self.supported_methods = {
            'kmeans' : self._kmeans,
            'spectral' : self._spectral,
            'agglomerative' : self._agglomerative,
            'composite' : self._composite_score,
            'efdpc' : self._efdpc,
            'estmax' : self._estmax,
            'umrmr' : self._umrmr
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
        Composite score-based clustering using MI and spectral proximity.
        Returns:
             Dictionary of clusters.
        """
        lambda_, sigma = self.weights
        data = self.data
        n_bands = data.shape[1]

        score_matrix = np.zeros((n_bands, n_bands))

        # Compute pairwise scores using only MI and proximity
        for i in range(n_bands):
            xi = data[:, i]
            for j in range(i + 1, n_bands):
                xj = data[:, j]
                mi = self.mutual_information(xi, xj)
                proximity = np.exp(-(i-j)**2 / (2 * sigma**2))  # Gaussian proximity kernel
                
                score = mi + lambda_ * proximity
                score_matrix[i, j] = score_matrix[j, i] = score

        # Adaptive thresholding (top 25% of scores)
        threshold = np.percentile(score_matrix, 75)
        
        # Greedy band grouping without external clustering
        groups = []
        assigned = set()

        for i in range(n_bands):
            if i in assigned:
                continue
            group = [i]
            # Find all bands strongly connected to i
            for j in range(n_bands):
                if score_matrix[i, j] > threshold and j not in assigned:
                    group.append(j)
                    assigned.add(j)
            assigned.add(i)
            groups.append(sorted(group))

        # Ensure we have exactly n_clusters groups by merging smallest groups if needed
        if len(groups) > self.n_clusters:
            # Merge smallest groups until we reach desired count
            while len(groups) > self.n_clusters:
                # Find two closest groups (minimum distance between any members)
                min_dist = float('inf')
                merge_pair = (0, 1)
                
                for i in range(len(groups)):
                    for j in range(i+1, len(groups)):
                        # Compute minimum distance between groups i and j
                        dist = min(abs(a-b) for a in groups[i] for b in groups[j])
                        if dist < min_dist:
                            min_dist = dist
                            merge_pair = (i, j)
                
                # Merge the closest groups
                i, j = merge_pair
                groups[i].extend(groups[j])
                groups.pop(j)
                
        elif len(groups) < self.n_clusters:
            # Split largest group if we have too few clusters
            while len(groups) < self.n_clusters:
                largest_group = max(groups, key=len)
                if len(largest_group) < 2:
                    break  # Can't split single-band groups
                
                # Split at largest spectral gap in the group
                sorted_bands = sorted(largest_group)
                gaps = [sorted_bands[i+1] - sorted_bands[i] for i in range(len(sorted_bands)-1)]
                split_point = gaps.index(max(gaps))
                
                new_group1 = sorted_bands[:split_point+1]
                new_group2 = sorted_bands[split_point+1:]
                
                groups.remove(largest_group)
                groups.append(new_group1)
                groups.append(new_group2)

        return {"groups": {idx: g for idx, g in enumerate(groups)}}

    def _efdpc(self):
        """
        Uses the E-FDPC algorithm for seperating and ranking bands. The n_clusters top bands
        are chosen as the representative band. Bands near this are then grouped together using mutual information.
        Returns:
            Dictionary with cluster labels, grouped band indices, and cluster centers.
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

        # Density and Distance to Higher Denisty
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

        # Compute gamma and select top n_clusters bands
        rho = (rho - np.min(rho)) / (np.max(rho) - np.min(rho))
        delta = (delta - np.min(delta)) / (np.max(delta) - np.min(delta))
        gamma = rho * (delta**delta)

        I = np.argsort(gamma)[::-1]
        top_bands = I[:self.n_clusters]

        # Group remaining bands by highest MI with top bands
        groups = {i: [int(band)] for i, band in enumerate(top_bands)}
        assigned = set(top_bands)

        for band in range(L):
            if band in assigned:
                continue
            # Compute MI with each top band
            mi_scores = [self.mutual_information(band_vectors[:, band], band_vectors[:, top_band]) for top_band in top_bands]
            best_top_idx = np.argmax(mi_scores)
            groups[best_top_idx].append(int(band))

        return {"groups": groups, "centers": top_bands}

    def _estmax(self):
        """
        Estimation-Maximation based clustering.
        Returns:
            Dictionary with cluster labels and grouped band indices
        """
        # Transpose so that each band is a feature vector: (bands, pixels)
        band_vectors = self.data.T  # shape: (num_bands, num_samples)

        # Fit Gaussian Mixture Model
        gmm = GaussianMixture(n_components=self.n_clusters, random_state=self.random_state)
        labels = gmm.fit_predict(band_vectors)

        # Group band indices by cluster
        clusters = {i: [] for i in range(self.n_clusters)}
        for band_index, cluster_id in enumerate(labels):
            clusters[cluster_id].append(band_index)

        return {"labels": labels, "groups": clusters}
                
    def _umrmr(self):
        """
        Uses an unsupervised MRMR for separating and ranking bands. The n_clusters top bands
        are chosen as the representative band. Bands near this are then grouped together using mutual information.
        Returns:
            Dictionary with cluster labels, grouped band indices, and cluster centers.
        """
        band_vectors = self.data.T  # shape: (num_samples, num_bands)
        num_bands = band_vectors.shape[0]
        selected = []
        remaining = list(range(num_bands))

        # Step 1: Precompute MI matrix
        mi_matrix = np.zeros((num_bands, num_bands))
        for i in range(num_bands):
            for j in range(i + 1, num_bands):
                mi = self.mutual_information(band_vectors[i], band_vectors[j])
                mi_matrix[i, j] = mi
                mi_matrix[j, i] = mi

        # Step 2: Compute relevance (avg MI with all other bands)
        relevance = np.sum(mi_matrix, axis=1) / (num_bands - 1)

        # Step 3: Greedy UmRMR selection
        for _ in range(self.n_clusters):
            best_score = -np.inf
            best_band = None

            for i in remaining:
                redundancy = 0 if not selected else np.mean([mi_matrix[i, j] for j in selected])
                score = relevance[i] - redundancy
                if score > best_score:
                    best_score = score
                    best_band = i

            selected.append(best_band)
            remaining.remove(best_band)

        # Step 4: Create group ID mapping from selected band indices
        groups = {i: [] for i in range(len(selected))}
        center_map = {center: i for i, center in enumerate(selected)}  # band index → group ID

        # Step 5: Group bands by closest selected band
        for i in range(num_bands):
            best_parent = max(selected, key=lambda j: mi_matrix[i, j])
            group_id = center_map[best_parent]
            groups[group_id].append(i)

        # Step 5.5: Ensure each center is explicitly included in its group
        for i, center in enumerate(selected):
            if center not in groups[i]:
                groups[i].append(center)

        # Step 6: Assign labels
        labels = np.zeros(num_bands, dtype=int)
        for group_id, members in groups.items():
            for i in members:
                labels[i] = group_id

        return {
            "labels": labels,
            "groups": groups,
            "centers": selected
        }

    def get_band_centers(self):
        """
        Returns the center of the grouped bands for estmax and efdpc.
        """
        return self.clustered_data["centers"]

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