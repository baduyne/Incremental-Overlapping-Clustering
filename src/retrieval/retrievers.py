
from abc import ABC, abstractmethod

from typing import Any, List, Tuple


class Retriever(ABC):

    @abstractmethod
    def ingest(self, chunks: List[str]) -> Any: ...

    @abstractmethod
    def search_docs(self, query: str, k: int = 5) -> List[str]: ...

    @abstractmethod
    def search_docs_with_score(self, query: str, k: int = 5) -> List[Tuple[str, float]]: ...

    @abstractmethod
    def create_retriever(self, **kwargs) -> Any: ...