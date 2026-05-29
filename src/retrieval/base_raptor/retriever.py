import logging
import os
from typing import Annotated, Any, Dict, List, Tuple, Optional

import numpy as np
import pandas as pd
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from pydantic.v1 import SecretStr
from sentence_transformers import SentenceTransformer
from src.llm.client import get_openai_client


from src.retrieval.base_raptor.utils import (
    build_vectorstore,
    extract_text,
    perform_clustering,
    summarize_texts,
)
from src.retrieval.retrievers import Retriever
from src.retrieval.utils import STEmbeddingFunction


class RAPTORMethod(Retriever):
    def __init__(
        self,
        embed_model: str = "text-embedding-3-small",
        llm_model: Dict = {"model": "gpt-4o-mini"},
        max_levels: int = 3,
        embedd_model_type: str = "ollama",
        tracker = None,
    ):
        self.max_levels = max_levels
        self.tracker = tracker
        try:
            if embedd_model_type == "st":
                self.model = SentenceTransformer(embed_model, device="cpu")
                self.embedding_fn = STEmbeddingFunction(self.model)
            else:
                api_key = os.getenv("OPENAI_API_KEY")
                self.embedding_fn = OpenAIEmbeddings(
                    base_url="https://openrouter.ai/api/v1",
                    api_key=SecretStr(api_key) if api_key else None,
                    model=embed_model,
                )
        except Exception as e:
            logging.error(f"Error loading embedding model: {str(e)}")
            raise

        self.llm = get_openai_client(llm_model)
        self.texts: List[str] = []
        self.tree_results: Dict[int, pd.DataFrame] = {}
        self.vector_store = None

    def build_raptor_tree(self, texts: List[str]) -> Dict[int, pd.DataFrame]:
        """Build the RAPTOR tree structure with level metadata and parent-child relationships."""
        results = {}
        current_texts = [extract_text(text) for text in texts]
        current_metadata = [{"level": 0, "origin": "original", "parent_id": None} for _ in texts]

        if not current_texts:
            return results

        for level in range(1, self.max_levels + 1):
            logging.info(f"Processing level {level}")

            embeddings = self.embedding_fn.embed_documents(current_texts)
            n_clusters = max(1, min(10, len(current_texts) // 2))
            cluster_labels = perform_clustering(np.array(embeddings), n_clusters)

            df = pd.DataFrame(
                {
                    "text": current_texts,
                    "embedding": embeddings,
                    "cluster": cluster_labels,
                    "metadata": current_metadata,
                }
            )

            results[level - 1] = df

            summaries = []
            new_metadata = []
            for cluster in df["cluster"].unique():
                cluster_docs = df[df["cluster"] == cluster]
                cluster_texts = cluster_docs["text"].tolist()
                cluster_metadata = cluster_docs["metadata"].tolist()
                summary = extract_text(summarize_texts(cluster_texts, self.llm, self.tracker))
                summaries.append(summary)
                new_metadata.append(
                    {
                        "level": level,
                        "origin": f"summary_of_cluster_{cluster}_level_{level - 1}",
                        "child_ids": [meta.get("id") for meta in cluster_metadata],
                        "id": f"summary_{level}_{cluster}",
                    }
                )

            current_texts = summaries
            current_metadata = new_metadata

            if len(current_texts) <= 1:
                results[level] = pd.DataFrame(
                    {
                        "text": current_texts,
                        "embedding": self.embedding_fn.embed_documents(current_texts),
                        "cluster": [0],
                        "metadata": current_metadata,
                    }
                )
                logging.info(f"Stopping at level {level} as we have only one summary")
                break

        return results

    def ingest(self, chunks: List[str]):
        if not isinstance(chunks, list):
            raise TypeError("chunks must be List[str]")

        self.texts = [str(extract_text(chunk)) for chunk in chunks]
        self.tree_results = self.build_raptor_tree(self.texts)
        self.vector_store = build_vectorstore(self.tree_results, self.embedding_fn)

        return {
            "status": "success",
            "total_chunks": len(self.texts),
            "levels": len(self.tree_results),
        }

    def create_retriever(
        self, search_type: Annotated[str, "search type, e.g. similarity, mmr"] = "similarity", **search_kwargs
    ):
        if self.vector_store is None:
            raise ValueError("Vector store is empty. Call ingest() before searching.")

        retriever = self.vector_store.as_retriever(
            search_type=search_type,
            search_kwargs=search_kwargs,
        )
        return retriever

    def search_docs(self, query: str, k: int = 5) -> List[str]:
        retriever = self.create_retriever(k=k)
        docs = retriever.invoke(query)
        return [doc.page_content for doc in docs]

    def search_docs_with_score(self, query: str, k: int = 5) -> List[Tuple[str, float]]:
        if self.vector_store is None:
            raise ValueError("Vector store is empty. Call ingest() before searching.")

        results = self.vector_store.similarity_search_with_score(query, k=k)
        return [(doc.page_content, float(score)) for doc, score in results]

    def run(self, query: str, k: int = 3) -> Dict[str, Any]:
        """Compatibility helper for one-shot retrieval."""
        contexts = self.search_docs(query, k=k)
        return {"query": query, "contexts": contexts}
