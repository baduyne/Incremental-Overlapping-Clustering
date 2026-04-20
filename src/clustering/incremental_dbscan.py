import numpy as np
import hdbscan
from typing import List, Any, Optional, Dict
from collections import defaultdict, Counter

from .base import ClusteringBase


class IncrementalHDBSCAN(ClusteringBase):
	def __init__(self, threshold: float = 0.2, p: int = 2, overlap_thresh: Optional[float] = None, eps: Optional[float] = None, **kwargs):
		_ = eps
		_ = kwargs
		# Keep compatibility with previous DBSCANIncremental signature.
		if overlap_thresh is not None:
			threshold = overlap_thresh
		self.threshold = threshold
		self.p = p

		# Global clusters and centroids.
		self.global_clusters: List[List[np.ndarray]] = []
		self.global_centroids: List[np.ndarray] = []

		# Keep all data to support downstream inspection.
		self.all_labels: List[Any] = []
		self.all_embeddings: List[np.ndarray] = []
		self.texts: List[str] = []

	def compute_khm_centroid(self, points: List[np.ndarray]) -> Optional[np.ndarray]:
		points_arr = np.array(points)
		if len(points_arr) == 0:
			return None

		centroid = np.mean(points_arr, axis=0)

		for _ in range(3):
			distances = np.linalg.norm(points_arr - centroid, axis=1) + 1e-8
			weights = 1.0 / (distances ** (self.p + 2))
			weights /= np.sum(weights)
			centroid = np.sum(points_arr * weights[:, None], axis=0)

		return centroid

	def local_cluster(self, X: np.ndarray) -> Dict[int, List[np.ndarray]]:
		if len(X) == 0:
			return {}

		min_cluster_size = min(5, len(X))
		clusterer = hdbscan.HDBSCAN(
			min_cluster_size=2,
			min_samples=1,
			metric='euclidean',
			prediction_data=True
		)
		clusterer.fit(X)

		labels = clusterer.labels_
		print("Hard labels:")
		print(clusterer.labels_)  # -1 là noise
		
		soft_clusters = hdbscan.all_points_membership_vectors(clusterer)

		if len(soft_clusters.shape) == 1:
			soft_clusters = soft_clusters.reshape(-1, 1)

		overlap_labels: List[List[int]] = []
		for i in range(len(X)):
			memberships = soft_clusters[i]
			clusters = [j for j, prob in enumerate(memberships) if prob > self.threshold]
			overlap_labels.append(clusters)

		for i, label in enumerate(labels):
			if label == -1:
				dists = np.linalg.norm(X[i] - X, axis=1)
				nearest_idx = int(np.argmin(dists))
				overlap_labels[i] = overlap_labels[nearest_idx]

		cluster_to_points = defaultdict(list)
		for i, clusters in enumerate(overlap_labels):
			for c in clusters:
				cluster_to_points[c].append(X[i])

		return dict(cluster_to_points)

	def merge_clusters(self, local_clusters: Dict[int, List[np.ndarray]]):
		updated_clusters = set()

		for _, points in local_clusters.items():
			local_centroid = self.compute_khm_centroid(points)
			if local_centroid is None:
				continue

			if len(self.global_centroids) == 0:
				self.global_clusters.append(points)
				self.global_centroids.append(local_centroid)
				continue

			dists = [np.linalg.norm(local_centroid - gc) for gc in self.global_centroids]
			best_idx = int(np.argmin(dists))

			if dists[best_idx] < 1.5:
				self.global_clusters[best_idx].extend(points)
				updated_centroid = self.compute_khm_centroid(self.global_clusters[best_idx])
				if updated_centroid is not None:
					self.global_centroids[best_idx] = updated_centroid
				updated_clusters.add(best_idx)
			else:
				self.global_clusters.append(points)
				self.global_centroids.append(local_centroid)

		return updated_clusters

	def add_batch(self, new_embeddings: List[Any], new_texts: Optional[List[str]] = None, from_folder: bool = False) -> Dict[int, List[np.ndarray]]:
		_ = from_folder
		if new_embeddings is None:
			return {}

		X = np.array(new_embeddings)
		if X.ndim == 1:
			X = X.reshape(1, -1)

		self.all_embeddings.extend(X)
		if new_texts:
			self.texts.extend(new_texts)

		local_clusters = self.local_cluster(X)
		updated = self.merge_clusters(local_clusters)
		print(f"Updated global clusters: {updated}")

		self.all_labels = self.get_labels()
		return local_clusters

	def get_labels(self) -> List[List[str]]:
		index_by_vector = {id(vec): idx for idx, vec in enumerate(self.all_embeddings)}
		labels = [[] for _ in range(len(self.all_embeddings))]

		for cluster_id, cluster_points in enumerate(self.global_clusters):
			for vec in cluster_points:
				idx = index_by_vector.get(id(vec))
				if idx is not None:
					labels[idx].append(str(cluster_id))

		return labels

	def get_clusters(self):
		cluster_map = {}
		for cluster_id, cluster_points in enumerate(self.global_clusters):
			indices = []
			for point in cluster_points:
				for i, emb in enumerate(self.all_embeddings):
					if np.array_equal(point, emb):
						indices.append(i)
						break
			cluster_map[cluster_id] = indices
		return cluster_map

	def summary(self):
		labels = self.get_labels()
		flat_labels = [lbl for lbls in labels for lbl in lbls]
		cnt = Counter(flat_labels)
		print(f"[Summary] Points={len(self.all_embeddings)} Clusters={len(self.global_clusters)}")
		for k, v in cnt.items():
			print(f"  Cluster {k}: {v} pts (overlap counted)")


