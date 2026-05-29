import os
from typing import List, Union, Optional

import numpy as np
import pickle

import pandas
import pandas as pd
try:
    import faiss
except Exception:
    faiss = None
try:
    from langchain_core.documents import Document
except Exception:
    class Document:
        def __init__(self, page_content):
            self.page_content = page_content
from src.retrieval.retrievers import Retriever
from src.llm.client import get_openai_client
from .utils import STEmbeddingFunction, cosine_similarities, preprocessing, extract_sentences, get_summary
try:
    # prefer project-local wrapper if available
    from src.clustering.incremental_dbscan import IncrementalDBSCANWrapper as _IncDBSCANWrapper
except Exception:
    _IncDBSCANWrapper = None

try:
    from incdbscan import IncrementalDBSCAN as _IncDBSCAN
except Exception:
    _IncDBSCAN = None

# utilities for RAPTOR-style summaries/vectorstore
from src.retrieval.base_raptor.utils import extract_text, summarize_texts
from src.retrieval.incremental_raptor.utils import build_incremental_vectorstore


class IncrementalDBSCANRetrieval:
    """Incremental retrieval using IncrementalDBSCAN over embedding space.

    Behavior:
      - embeds texts, stores embeddings and metadata
      - maintains a faiss index for fast nearest neighbors
      - maintains an IncrementalDBSCAN instance over the embedding vectors
      - provides a fusion retrieval (BM25 + cosine) similar to RAPTOR
    """

    def __init__(
        self,
        collection: str,
        embed_model: dict = {"model": "sentence-transformers/all-MiniLM-L6-v2"},
        persist_dir: str = "./faiss_store",
        batch_size: int = 64,
        embed_model_type: str = "ollama",
        eps: float = 0.5,
        min_pts: int = 5,
    ):
        self.collection = collection
        self.batch_size = batch_size
        self.persist_dir = persist_dir
        self.eps = eps
        self.min_pts = min_pts

        os.makedirs(self.persist_dir, exist_ok=True)

        # embedding backend selection (aligns with existing project choices)
        if embed_model_type == "st":
            model_name = embed_model.get("model", "sentence-transformers/all-MiniLM-L6-v2")
            from sentence_transformers import SentenceTransformer
            model = SentenceTransformer(model_name, device="cpu")
            embedding_fn = STEmbeddingFunction(model) if STEmbeddingFunction is not None else None
        else:
            from langchain_openai import OpenAIEmbeddings

            embedding_fn = OpenAIEmbeddings(
                # OpenAIEmbeddings will append /embeddings itself.
                base_url="https://openrouter.ai/api/v1",
                api_key=os.getenv("OPENROUTER_API_KEY"),
                **embed_model,
            )

        self.embedding_fn = embedding_fn
        self.llm = get_openai_client({})

        # persistence paths
        self.index_path = os.path.join(self.persist_dir, f"{collection}_faiss.index")
        self.meta_path = os.path.join(self.persist_dir, f"{collection}_meta.pkl")
        self.emb_path = os.path.join(self.persist_dir, f"{collection}_embeddings.npy")

        # in-memory structures
        self.index = None
        self.metadatas = []
        self.embeddings_all = None

        # clustering object
        # prefer wrapper, fallback to incdbscan directly
        if _IncDBSCANWrapper is not None:
            self.clusterer = _IncDBSCANWrapper(eps=self.eps, min_pts=self.min_pts)
        elif _IncDBSCAN is not None:
            self.clusterer = _IncDBSCAN(eps=self.eps, min_pts=self.min_pts)
        else:
            self.clusterer = None

        # RAPTOR-style structures
        self.texts: List[str] = []
        self.embeddings: List[List[float]] = []
        self.child_df = pd.DataFrame(columns=["text", "cluster_id"])
        self.summary_df = pd.DataFrame(columns=["cluster_id", "summary"])
        self.cluster_members: Dict[int, set] = {}
        self.vector_store = None

        self._load()

    def _load(self):
        if os.path.exists(self.index_path):
            try:
                self.index = faiss.read_index(self.index_path)
            except Exception:
                self.index = None
        if os.path.exists(self.meta_path):
            with open(self.meta_path, "rb") as f:
                obj = pickle.load(f)
                self.metadatas = obj.get("metadatas", [])
        if os.path.exists(self.emb_path):
            try:
                self.embeddings_all = np.load(self.emb_path)
            except Exception:
                self.embeddings_all = None

    def _save(self):
        if self.index is not None:
            faiss.write_index(self.index, self.index_path)
        with open(self.meta_path, "wb") as f:
            pickle.dump({"metadatas": self.metadatas}, f)
        if self.embeddings_all is not None:
            np.save(self.emb_path, self.embeddings_all)

    def ingest(self, df: Union[List[str], "pandas.DataFrame", "pandas.Series"], columns: Union[List[str], str] = None):
        # Very similar ingestion flow: accept pre-tokenized list of texts
        if isinstance(df, list):
            texts = [str(t) for t in df if str(t).strip()]
        else:
            texts = preprocessing(df, columns, self.llm)

        if not texts:
            return {"status": "empty"}

        embeddings = np.array(self.embedding_fn.embed_documents(texts)).astype("float32")

        # append to global embeddings_all (for legacy fusion retrieval)
        if self.embeddings_all is None:
            self.embeddings_all = embeddings
        else:
            self.embeddings_all = np.vstack([self.embeddings_all, embeddings])

        # update faiss index (legacy)
        if self.index is None:
            dim = embeddings.shape[1]
            self.index = faiss.IndexFlatL2(dim)
        self.index.add(embeddings)

        # metadata
        start = len(self.metadatas)
        for i, t in enumerate(texts):
            self.metadatas.append({"text": t, "idx": start + i})

        # keep per-instance texts/embeddings for RAPTOR-style tree
        self.texts.extend(texts)
        self.embeddings.extend(embeddings.tolist())

        # update clusterer: use wrapper API if available, else fall back to insert
        local_clusters = {}
        try:
            if hasattr(self.clusterer, "add_batch"):
                local_clusters = self.clusterer.add_batch(embeddings.tolist(), texts)
            elif hasattr(self.clusterer, "insert"):
                # incdbscan original API
                self.clusterer.insert(embeddings)
                # reconstruct local_clusters as labels for the newly added points
                labels = self.clusterer.get_cluster_labels(np.vstack(self.embeddings))
                start_idx = len(self.embeddings) - len(embeddings)
                for rel_i in range(len(embeddings)):
                    global_i = start_idx + rel_i
                    lab = int(labels[global_i])
                    local_clusters.setdefault(lab, []).append((global_i, 1.0))
        except Exception:
            # non-fatal
            pass

        # obtain global clusters mapping
        global_clusters = {}
        try:
            if hasattr(self.clusterer, "get_labels"):
                global_clusters = self.clusterer.get_labels()
            elif hasattr(self.clusterer, "get_cluster_labels"):
                labs = self.clusterer.get_cluster_labels(np.vstack(self.embeddings))
                # convert to dict
                for i, lab in enumerate(labs):
                    global_clusters.setdefault(int(lab), []).append(i)
        except Exception:
            global_clusters = {}

        # ===== UPDATE CHILD DF =====
        rows = []
        for cid, indices in global_clusters.items():
            for idx in indices:
                if idx < len(self.texts):
                    rows.append({"text": self.texts[idx], "cluster_id": cid})

        self.child_df = pd.DataFrame(rows)

        # ===== UPDATE SUMMARY =====
        for cid, indices in global_clusters.items():
            indices_set = set(indices)

            if cid not in self.cluster_members:
                # new cluster
                self.cluster_members[cid] = indices_set
                self._update_summary(cid, list(indices_set))
            else:
                old = self.cluster_members[cid]
                new_points = indices_set - old
                if new_points:
                    self.cluster_members[cid] = indices_set
                    self._update_summary(cid, list(indices_set))

        # ===== BUILD VECTOR STORE (child + summary) =====
        try:
            self.vector_store = build_incremental_vectorstore(self.child_df, self.summary_df, self.embedding_fn)
        except Exception:
            self.vector_store = None

        if self.persist_dir:
            try:
                self.save(self.persist_dir)
            except Exception:
                pass

        return {"status": "success", "added": len(texts)}

    def _update_summary(self, cid: int, indices: List[int]):

        texts = [self.texts[i] for i in indices if i < len(self.texts)]
        if not texts:
            return

        summary = summarize_texts(texts, self.llm)
        summary = extract_text(summary)

        # remove old summary row for cid
        self.summary_df = self.summary_df[self.summary_df["cluster_id"] != cid]

        # append new
        self.summary_df = pd.concat([
            self.summary_df,
            pd.DataFrame([{"cluster_id": cid, "summary": summary}])
        ], ignore_index=True)

    def save(self, path: Optional[str] = None) -> str:
        if path:
            save_path = path
            os.makedirs(path, exist_ok=True)
        elif self.persist_dir:
            save_path = self.persist_dir
        else:
            raise ValueError("No persist_dir specified and no path provided")

        index_path = os.path.join(save_path, f"{self.collection}_faiss.index")
        meta_path = os.path.join(save_path, f"{self.collection}_meta.pkl")

        try:
            if self.index is not None:
                faiss.write_index(self.index, index_path)

            with open(meta_path, "wb") as f:
                pickle.dump({"metadatas": self.metadatas}, f)

            # save dataframes
            self.child_df.to_csv(os.path.join(save_path, f"{self.collection}_child_df.csv"), index=False)
            self.summary_df.to_csv(os.path.join(save_path, f"{self.collection}_summary_df.csv"), index=False)

            return save_path
        except Exception as e:
            raise

    def load(self, path: str) -> bool:
        try:
            index_path = os.path.join(path, f"{self.collection}_faiss.index")
            meta_path = os.path.join(path, f"{self.collection}_meta.pkl")

            if os.path.exists(index_path):
                self.index = faiss.read_index(index_path)

            if os.path.exists(meta_path):
                with open(meta_path, "rb") as f:
                    obj = pickle.load(f)
                    self.metadatas = obj.get("metadatas", [])

            child_csv = os.path.join(path, f"{self.collection}_child_df.csv")
            summary_csv = os.path.join(path, f"{self.collection}_summary_df.csv")
            if os.path.exists(child_csv):
                self.child_df = pd.read_csv(child_csv)
            if os.path.exists(summary_csv):
                self.summary_df = pd.read_csv(summary_csv)

            # rebuild vector store
            try:
                self.vector_store = build_incremental_vectorstore(self.child_df, self.summary_df, self.embedding_fn)
            except Exception:
                self.vector_store = None

            return True
        except Exception:
            return False

    def fusion_retrieval(self, query: str, k: int = 5, alpha: float = 0.5):
        from rank_bm25 import BM25Okapi

        if self.index is None or not self.metadatas:
            return []

        docs = [m.get("text", "") for m in self.metadatas]
        tokenized = [d.split() for d in docs]
        bm25 = BM25Okapi(tokenized)
        bm_scores = np.array(bm25.get_scores(query.split()))

        query_emb = np.array(self.embedding_fn.embed_query(query)).astype("float32")

        # use embeddings_all if available (avoids reconstruct)
        if self.embeddings_all is None:
            xb = np.vstack([self.index.reconstruct(i) for i in range(self.index.ntotal)])
        else:
            xb = self.embeddings_all

        xb_norm = xb / (np.linalg.norm(xb, axis=1, keepdims=True) + 1e-9)
        q_norm = query_emb / (np.linalg.norm(query_emb) + 1e-9)
        cos_sims = np.dot(xb_norm, q_norm)

        bm_scores = (bm_scores - bm_scores.min()) / (bm_scores.max() - bm_scores.min() + 1e-9)
        cos_sims = (cos_sims - cos_sims.min()) / (cos_sims.max() - cos_sims.min() + 1e-9)
        scores = alpha * cos_sims + (1 - alpha) * bm_scores
        idx = np.argsort(scores)[::-1][:k]
        return [docs[i] for i in idx]

    def search_docs(self, query: str, k: int = 5):
        return self.fusion_retrieval(query, k)

    def create_retriever(self):
        parent = self

        class DBSCANRetriever:
            def get_relevant_documents(self, query):
                texts = parent.fusion_retrieval(query)
                return [Document(page_content=t) for t in texts]

        return DBSCANRetriever()
