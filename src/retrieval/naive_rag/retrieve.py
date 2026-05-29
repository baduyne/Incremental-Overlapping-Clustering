
import os
from typing import Annotated, List, Tuple

from langchain_chroma import Chroma
from langchain_openai import OpenAIEmbeddings
from pydantic.v1 import SecretStr

from src.retrieval.retrievers import Retriever
from sentence_transformers import SentenceTransformer

from src.retrieval.utils import STEmbeddingFunction
import logging

logging.basicConfig(level=logging.INFO)

class NaiveRAG(Retriever):
    def __init__(
        self, collection: str, embed_model: str, persist_dir: str = "./naive_rag_chroma_store", batch_size: int = 64, embedd_model_type: str = "ollama"
    ) -> None:
        self.collection = collection
        self.batch_size = batch_size
        self.persist_dir = persist_dir
        try: 
            if embedd_model_type == "st":
                self.model = SentenceTransformer(embed_model)
                self.embedding_fn = STEmbeddingFunction(self.model)
            else:
                api_key = os.getenv("OPENAI_API_KEY")
                self.embedding_fn = OpenAIEmbeddings(
                    base_url="https://openrouter.ai/api/v1/embeddings",
                    api_key=SecretStr(api_key) if api_key else None,
                    model=embed_model,
                )
        except Exception as e:
            logging.error(f"Error loading embedding model: {str(e)}")
            raise

        # create or load collection
        self.vector_store = Chroma(
            collection_name=self.collection, persist_directory=self.persist_dir, embedding_function=self.embedding_fn
        )


    # ---------- INTERNAL: INSERT ----------
    def _insert_batch(self, texts: List[str]):
        """
        Chroma trong LangChain tự embed bằng embedding_function.
        """
        self.vector_store.add_texts(texts)

    # ---------- INGEST INTO CHROMA ----------
    def ingest(self, chunks: List[str]):
        if not isinstance(chunks, list):
            raise TypeError("chunks must be List[str]")

        point_id = 0
        batch = []
        
        for chunk in chunks:
            batch.append(chunk)

            if len(batch) >= self.batch_size:
                self._insert_batch(batch)
                point_id += len(batch)
                batch = []

        # eventual batch
        if batch:
            self._insert_batch(batch)
            point_id += len(batch)

        return {"status": "success", "total_chunks": point_id}

    def search_docs(self, query: Annotated[str, "Query from user"], k: int = 3, kwargs=None) -> List[str]:
        if kwargs is None:
            kwargs = {}
        results = self.vector_store.similarity_search(query, k=k, **kwargs)
        return [doc.page_content for doc in results]

    def search_docs_with_score(
        self, query: Annotated[str, "Query from user"], k: int = 3, threshold: float = 0.1
    ) -> List[Tuple[str, float]]:
        results = self.vector_store.similarity_search_with_score(query, k=k)
        return [(doc.page_content, score) for doc, score in results if score <= threshold]

    # create retriever
    def create_retriever(
        self, search_type: Annotated[str, "search type, e.g. similarity, mmr"] = "similarity", **search_kwargs
    ):
        retriever = self.vector_store.as_retriever(
            search_type=search_type,
            search_kwargs=search_kwargs,
        )
        return retriever
