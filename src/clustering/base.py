
from abc import ABC, abstractmethod
from typing import List, Any

class ClusteringBase(ABC):

	@abstractmethod
	def add_batch(self, new_embeddings: List[Any], new_texts: List[str], from_folder: bool = False) -> Any:
		"""
		Add a batch of new embeddings and texts to the clustering.
		"""
		pass

	@abstractmethod
	def get_labels(self) -> List[Any]:
		"""
		Get the labels for the current data.
		"""
		pass

