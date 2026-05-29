import numpy as np
from typing import List, Dict, Any, Optional

logger_msg = "src.clustering.incremental_dbscan"


class IncrementalDBSCANWrapper:
    """
    Thin wrapper around the `incdbscan.IncrementalDBSCAN` class to provide
    an `add_batch(...)->local_clusters` and `get_labels()` API compatible
    with the project's other incremental clusterers.

    Behavior:
      - on first use, instantiates the underlying IncrementalDBSCAN
      - stores `all_embeddings` and optional `texts`
      - `add_batch` inserts new points and returns a mapping of local clusters
        to lists of `(global_index, weight)` where weight is 1.0 (incdbscan
        provides hard labels only)
      - `get_labels` returns a dict cluster_id -> list[global_index]
    """

    def __init__(self, eps: float = 0.5, min_pts: int = 5):
        self.eps = eps
        self.min_pts = min_pts

        try:
            from incdbscan import IncrementalDBSCAN as _IncDBSCAN

            self._IncDBSCAN = _IncDBSCAN
        except Exception:
            self._IncDBSCAN = None

        self.clusterer = None
        self.all_embeddings: List[np.ndarray] = []
        self.texts: List[str] = []
        self.all_labels: Optional[np.ndarray] = None

    def _ensure_clusterer(self):
        if self.clusterer is None:
            if self._IncDBSCAN is None:
                raise ImportError(
                    "incdbscan library not available. Install with `pip install incdbscan`."
                )
            self.clusterer = self._IncDBSCAN(eps=self.eps, min_pts=self.min_pts)

    def add_batch(self, new_embeddings: List[Any], new_texts: Optional[List[str]] = None, from_folder: bool = False):
        """Insert a batch of embeddings.

        Args:
            new_embeddings: sequence of vectors (list of lists or ndarray)
            new_texts: optional list of original texts corresponding to the embeddings

        Returns:
            local_clusters: Dict[int, List[Tuple[int, float]]] mapping local cluster id
            (as returned by incdbscan for the batch) to list of (global_index, weight).
        """
        if new_embeddings is None or len(new_embeddings) == 0:
            return {}

        X = np.array(new_embeddings)
        if X.ndim == 1:
            X = X.reshape(1, -1)

        start_idx = len(self.all_embeddings)

        # append embeddings and texts to global list
        for row in X:
            self.all_embeddings.append(np.array(row, dtype=float))

        if new_texts:
            self.texts.extend([str(t) for t in new_texts])

        # ensure underlying incdbscan object exists
        self._ensure_clusterer()

        # insert new points into incremental DBSCAN
        self.clusterer.insert(X)

        # obtain labels for all points known so far
        full_X = np.vstack(self.all_embeddings) if len(self.all_embeddings) > 0 else np.empty((0, X.shape[1]))
        labels = np.array(self.clusterer.get_cluster_labels(full_X))
        self.all_labels = labels

        # build mapping cluster_id -> indices
        cluster_map: Dict[int, List[int]] = {}
        for idx, lab in enumerate(labels):
            cluster_map.setdefault(int(lab), []).append(idx)

        # build local_clusters for the newly inserted points (weights = 1.0)
        local_clusters: Dict[int, List[tuple]] = {}
        for rel_i in range(len(X)):
            global_i = start_idx + rel_i
            lab = int(labels[global_i])
            local_clusters.setdefault(lab, []).append((global_i, 1.0))

        return local_clusters

    def get_labels(self) -> Dict[int, List[int]]:
        """Return a mapping cluster_id -> list of global indices."""
        if self.all_labels is None:
            return {}
        out: Dict[int, List[int]] = {}
        for idx, lab in enumerate(self.all_labels):
            out.setdefault(int(lab), []).append(idx)
        return out

    def get_cluster_texts(self) -> Dict[int, List[str]]:
        clusters = self.get_labels()
        out: Dict[int, List[str]] = {}
        for cid, idxs in clusters.items():
            out[cid] = [self.texts[i] for i in idxs if i < len(self.texts)]
        return out
