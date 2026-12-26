"""The three classifiers. Each one is used through fit() and predict()."""
import numpy as np
from sklearn.cluster import DBSCAN, KMeans
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from . import config


def majority_vote(cluster_ids, y):
    """Map each cluster ID to the most frequent true label inside it (skips DBSCAN noise -1)."""
    cluster_to_label = {}
    for cluster_id in np.unique(cluster_ids):
        if cluster_id == -1:
            continue
        labels = y[cluster_ids == cluster_id]
        values, counts = np.unique(labels, return_counts=True)
        cluster_to_label[cluster_id] = values[np.argmax(counts)]
    return cluster_to_label


def make_softmax():
    return make_pipeline(StandardScaler(), LogisticRegression())


class ClusterClassifier:
    def __init__(self, n_components, algorithm, **params):
        self.n_components = n_components
        self.algorithm = algorithm
        self.params = params

        if algorithm == "kmeans":
            self.clusterer = KMeans(n_clusters=params["k"], n_init=10,
                                    random_state=config.RANDOM_SEED)
        elif algorithm == "dbscan":
            self.clusterer = DBSCAN(eps=params["eps"],
                                    min_samples=params["min_samples"])
        else:
            raise ValueError(f"Unknown clustering algorithm: {algorithm}")

    def fit(self, X, y):
        X = np.asarray(X)
        y = np.asarray(y)

        self.scaler = StandardScaler().fit(X)
        X_scaled = self.scaler.transform(X)
        self.pca = PCA(n_components=self.n_components,
                       random_state=config.RANDOM_SEED).fit(X_scaled)
        X_reduced = self.pca.transform(X_scaled)

        cluster_ids = self.clusterer.fit_predict(X_reduced)
        self.cluster_to_label_ = majority_vote(cluster_ids, y)

        if self.algorithm == "dbscan":
            core_indices = self.clusterer.core_sample_indices_
            self.core_points_ = X_reduced[core_indices]
            self.core_cluster_ids_ = cluster_ids[core_indices]

        return self

    def predict(self, X):
        X = np.asarray(X)
        X_reduced = self.pca.transform(self.scaler.transform(X))

        if self.algorithm == "kmeans":
            cluster_ids = self.clusterer.predict(X_reduced)  # nearest centroid
        else:
            if len(self.core_points_) == 0:
                raise ValueError("DBSCAN found no core training samples")
            # Euclidean distance from every sample to every core sample.
            distances = np.linalg.norm(
                self.core_points_[None, :, :] - X_reduced[:, None, :], axis=2)
            nearest = np.argmin(distances, axis=1)
            cluster_ids = self.core_cluster_ids_[nearest]

        return np.array([self.cluster_to_label_[cid] for cid in cluster_ids])


def make_kmeans(n_components, k):
    return ClusterClassifier(n_components, "kmeans", k=k)


def make_dbscan(n_components, eps, min_samples):
    return ClusterClassifier(n_components, "dbscan", eps=eps,
                             min_samples=min_samples)
