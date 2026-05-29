import numpy as np
import hdbscan
from typing import List, Any, Optional, Dict, Tuple
from collections import defaultdict, Counter

class IncrementalHDBSCAN:
	def __init__(self, threshold: float = 0.2, hdbscan_threshold: float = 0.3 , p: int = 2, overlap_thresh: Optional[float] = None, eps: Optional[float] = None, **kwargs):
		_ = eps
		_ = kwargs
		# Keep compatibility with previous DBSCANIncremental signature.
		if overlap_thresh is not None:
			threshold = overlap_thresh
		self.threshold = threshold
		self.hdbscan_threshold = hdbscan_threshold
		self.p = p
		self.is_initialized = False

		# Global clusters and centroids.
		self.global_clusters: List[List[Tuple[np.ndarray, float]]] = []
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
	
	def compute_weighted_centroid(self, points_with_weights):
		if not points_with_weights:
			return None

		points, weights = zip(*points_with_weights) 

		points = np.vstack(points)
		weights = np.array(weights)

		weight_sum = weights.sum()
		if weight_sum == 0:
			return points.mean(axis=0)

		return (points * weights[:, None]).sum(axis=0) / weight_sum


	def local_cluster(self, X: np.ndarray, start_idx: int):
		if len(X) == 0:
			return {}

		clusterer = hdbscan.HDBSCAN(
			min_cluster_size=2,
			min_samples=1,
			metric='euclidean',
			cluster_selection_epsilon=self.hdbscan_threshold,
			prediction_data=True
		)
		clusterer.fit(X)

		labels = clusterer.labels_
		print("Hard labels:")
		print(labels)

		soft_clusters = hdbscan.all_points_membership_vectors(clusterer)

		overlap_labels: List[List[int]] = []
		for i in range(len(X)):
			memberships = soft_clusters[i]
			clusters = [j for j, prob in enumerate(memberships) if prob > self.threshold]
			overlap_labels.append(clusters)

		# xử lý noise
		for i, label in enumerate(labels):
			if label == -1:
				dists = np.linalg.norm(X[i] - X, axis=1)
				nearest_idx = int(np.argmin(dists))
				overlap_labels[i] = overlap_labels[nearest_idx]

		print(f"Overlap labels: {overlap_labels}")

		cluster_to_points = defaultdict(list)

		for i, clusters in enumerate(overlap_labels):
			memberships = soft_clusters[i]

			for c in clusters:
				weight = memberships[c]

				#  FIX QUAN TRỌNG
				global_idx = start_idx + i
				cluster_to_points[c].append((global_idx, weight))

		print(f"Local clusters formed: {cluster_to_points.keys()}")

		return dict(cluster_to_points)


	def merge_clusters(self, local_clusters: Dict[int, List[Tuple[np.ndarray, float]]]):
		updated_clusters = set()
		for _, points_with_weights in local_clusters.items():
			local_centroid = self.compute_weighted_centroid(points_with_weights)
			print(f"Local centroid: {local_centroid}")
			if local_centroid is None:
				continue

			if len(self.global_centroids) == 0:
				self.global_clusters.append(points_with_weights.copy())
				self.global_centroids.append(local_centroid)
				continue

			dists = [np.linalg.norm(local_centroid - gc) for gc in self.global_centroids]
			best_idx = int(np.argmin(dists))

			if dists[best_idx] < 1.5:
				#  merge weighted points
				self.global_clusters[best_idx].extend(points_with_weights)

				updated_centroid = self.compute_weighted_centroid(
					self.global_clusters[best_idx]
				)
				if updated_centroid is not None:
					self.global_centroids[best_idx] = updated_centroid

				updated_clusters.add(best_idx)

			else:
				self.global_clusters.append(points_with_weights.copy())
				self.global_centroids.append(local_centroid)

		return updated_clusters


	def add_batch(self, new_embeddings: List[Any], new_texts: Optional[List[str]] = None, from_folder: bool = False):
		if new_embeddings is None:
			return {}

		X = np.array(new_embeddings)
		if X.ndim == 1:
			X = X.reshape(1, -1)

		self.all_embeddings.extend(X)
		if new_texts:
			self.texts.extend(new_texts)

		local_clusters = self.local_cluster(X, start_idx=len(self.all_embeddings) - len(X))

		if not self.is_initialized:
			print("Initializing global clusters (first batch)...")

			for _, points_with_weights in local_clusters.items():
				centroid = self.compute_weighted_centroid(points_with_weights)
				if centroid is not None:
					self.global_clusters.append(points_with_weights.copy())
					self.global_centroids.append(centroid)

			self.is_initialized = True
			updated = set(range(len(self.global_clusters)))

		else:
			updated = self.merge_clusters(local_clusters)

		print(f"Updated global clusters: {updated}")

		self.all_labels = self.get_labels()
		return local_clusters


	def get_labels(self) -> Dict[int, List[int]]:
		cluster_map = {}

		for cluster_id, cluster_points in enumerate(self.global_clusters):
			indices = [idx for idx, _ in cluster_points]
			cluster_map[cluster_id] = indices

		return cluster_map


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

	def get_global_clusters(self):
		return self.global_clusters
	
	def get_cluster_texts(self):
		clusters = self.get_clusters()
		out = {}
		for cid, idxs in clusters.items():
			out[cid] = [self.texts[i] for i in idxs if i < len(self.texts)]
		return out