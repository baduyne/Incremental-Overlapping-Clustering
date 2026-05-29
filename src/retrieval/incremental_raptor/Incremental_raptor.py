import logging
import os
from typing import List, Dict, Any, Tuple, Optional

import numpy as np
import pandas as pd

from langchain_openai import OpenAIEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from pydantic.v1 import SecretStr
from sentence_transformers import SentenceTransformer

from src.llm.client import get_openai_client
from src.utils import STEmbeddingFunction
from src.retrieval.base_raptor.utils import extract_text, summarize_texts
from src.retrieval.incremental_raptor.utils import (
    build_incremental_vectorstore,
    save_index_and_meta,
    load_index_and_meta,
    fusion_retrieval,
)

from src.clustering.incremental_hdbscan import IncrementalHDBSCAN

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO)


class IncrementalRAPTOR:

    def __init__(
        self,
        embed_model="sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
        llm_model: Dict = {"model": {"model_name": "gpt-4o-mini"}},
        embedd_model_type: str = "ollama",
        persist_dir: Optional[str] = None,
        threshold=0.5,
        hdbscan_threshold=0.5
    ):
        logger.info("Initializing Incremental RAPTOR...")

        # ===== PERSISTENCE =====
        self.persist_dir = persist_dir
        self.index_path = None
        self.meta_path = None
        if persist_dir:
            os.makedirs(persist_dir, exist_ok=True)
            self.index_path = os.path.join(persist_dir, "index.faiss")
            self.meta_path = os.path.join(persist_dir, "metadata.pkl")

        # ===== EMBEDDING =====
        if embedd_model_type == "st":
            model = SentenceTransformer(embed_model)
            self.embedding_fn = STEmbeddingFunction(model)
        else:
            api_key = os.getenv("OPENAI_API_KEY")
            self.embedding_fn = OpenAIEmbeddings(
                base_url="https://openrouter.ai/api/v1",
                api_key=SecretStr(api_key) if api_key else None,
                model=embed_model,
            )

        # ===== LLM =====
        self.llm = get_openai_client(llm_model)

        # ===== STORAGE =====
        self.texts = []
        self.embeddings = []

        self.threshold = threshold
        self.hdbscan_threshold = hdbscan_threshold
        # ===== CLUSTER =====
        self.clusterer = IncrementalHDBSCAN(
            threshold=self.threshold,
            hdbscan_threshold=self.hdbscan_threshold
        )

        # ===== TREE =====
        self.child_df = pd.DataFrame(columns=["text", "cluster_id"])
        self.summary_df = pd.DataFrame(columns=["cluster_id", "summary"])

        # ===== VECTOR STORE =====
        self.vector_store = None

        # ===== TRACK =====
        self.cluster_members = {}
        
        # ===== OVERLAP TRACKING =====
        self.overlap_data = []  # Track chunks belonging to multiple clusters
        self.retrieval_logs = []  # Track retrieval operations

    # =========================
    # UPDATE SUMMARY
    # =========================
    def _update_summary(self, cid: int, indices: List[int]):

        logger.info(f"Updating summary cluster {cid}")

        texts = [self.texts[i] for i in indices]

        summary = summarize_texts(texts, self.llm)
        summary = extract_text(summary)

        self.summary_df = self.summary_df[
            self.summary_df["cluster_id"] != cid
        ]

        self.summary_df = pd.concat([
            self.summary_df,
            pd.DataFrame([{
                "cluster_id": cid,
                "summary": summary
            }])
        ], ignore_index=True)

    # =========================
    # DETECT OVERLAP
    # =========================
    def _detect_overlap(self, global_clusters: Dict[int, List[int]]):
        """
        Detect overlapping chunks - chunks that are close to multiple cluster boundaries
        or chunks that could be assigned to multiple clusters.
        
        For incremental clustering, we track:
        1. Chunks that are reassigned to different clusters across batches
        2. Chunks with high similarity to multiple cluster centroids
        
        Args:
            global_clusters: Dictionary mapping cluster_id to list of indices
        """
        # Build index of text -> clusters
        text_to_clusters = {}
        for cid, indices in global_clusters.items():
            for idx in indices:
                if idx not in text_to_clusters:
                    text_to_clusters[idx] = []
                text_to_clusters[idx].append(cid)
        
        # Track chunks that appear in multiple clusters (soft assignments)
        # This happens when embeddings are close to multiple cluster boundaries
        try:
            import numpy as np
            
            if hasattr(self.clusterer, 'soft_clusters') or len(self.embeddings) > 0:
                # Calculate distances from each embedding to all cluster centroids
                for idx in range(len(self.texts)):
                    if idx >= len(self.embeddings):
                        continue
                    
                    embedding = np.array(self.embeddings[idx]).reshape(1, -1)
                    assigned_clusters = text_to_clusters.get(idx, [])
                    
                    # Count soft assignments (chunks close to multiple clusters)
                    if len(assigned_clusters) > 1:
                        overlap_record = {
                            "text_index": idx,
                            "text": self.texts[idx],
                            "cluster_count": len(assigned_clusters),
                            "cluster_ids": assigned_clusters,
                            "timestamp": pd.Timestamp.now()
                        }
                        self.overlap_data.append(overlap_record)
                        logger.info(f"Overlap detected: text_index={idx} close to {len(assigned_clusters)} clusters: {assigned_clusters}")
        except Exception as e:
            logger.debug(f"Could not compute soft overlaps: {e}")
            pass

    def _detect_semantic_overlaps(self):
        """
        Detect semantic overlaps by finding chunks with high similarity to multiple clusters.
        This creates a meaningful overlap report for RAG systems.
        """
        if not self.child_df.empty and self.vector_store is not None:
            # Calculate cluster similarity for each document
            similarity_threshold = 0.85  # High similarity to cluster
            
            for idx, row in self.child_df.iterrows():
                text = row.get("text", "")
                assigned_cluster = row.get("cluster_id")
                
                if not text or pd.isna(assigned_cluster):
                    continue
                
                try:
                    # Search for similar documents (including from other clusters)
                    results = self.vector_store.similarity_search_with_score(text, k=10)
                    
                    similar_clusters = set()
                    for doc, score in results:
                        if score >= (1 - similarity_threshold):  # FAISS uses L2 distance
                            # Get cluster of this document
                            doc_cluster = self.child_df[self.child_df["text"] == doc.page_content]["cluster_id"].values
                            if len(doc_cluster) > 0:
                                similar_clusters.add(int(doc_cluster[0]))
                    
                    # If similar to multiple clusters, it's an overlap
                    if len(similar_clusters) > 1:
                        overlap_record = {
                            "text_index": idx,
                            "text": text,
                            "cluster_count": len(similar_clusters),
                            "cluster_ids": sorted(list(similar_clusters)),
                            "similarity_score": max([score for _, score in results]),
                            "timestamp": pd.Timestamp.now()
                        }
                        self.overlap_data.append(overlap_record)
                        logger.info(f"Semantic overlap: text_index={idx} similar to {len(similar_clusters)} clusters: {similar_clusters}")
                except Exception as e:
                    logger.debug(f"Could not compute semantic overlap for doc {idx}: {e}")
                    pass
    def ingest(self, chunks: List[str]):

        logger.info("===== NEW BATCH =====")

        texts = [extract_text(c) for c in chunks]
        embeddings = self.embedding_fn.embed_documents(texts)

        start_idx = len(self.texts)

        self.texts.extend(texts)
        self.embeddings.extend(embeddings)

        # ===== CLUSTER =====
        self.clusterer.add_batch(embeddings, texts)
        global_clusters = self.clusterer.get_labels()

        logger.info(f"Clusters: {len(global_clusters)}")

        # ===== UPDATE CHILD DF =====
        rows = []
        for cid, indices in global_clusters.items():
            for idx in indices:
                rows.append({
                    "text": self.texts[idx],
                    "cluster_id": cid
                })

        self.child_df = pd.DataFrame(rows)

        # ===== UPDATE SUMMARY =====
        updated_clusters = []
        new_clusters = []
        
        for cid, indices in global_clusters.items():

            indices_set = set(indices)

            if cid not in self.cluster_members:
                logger.info(f"🆕 New cluster {cid}")
                new_clusters.append(cid)
                self.cluster_members[cid] = indices_set
                self._update_summary(cid, list(indices_set))

            else:
                old = self.cluster_members[cid]
                new_points = indices_set - old

                if new_points:
                    logger.info(f"📝 Cluster {cid} UPDATED: +{len(new_points)} new chunks (total: {len(indices_set)})")
                    updated_clusters.append({
                        "cluster_id": cid,
                        "old_size": len(old),
                        "new_chunks": len(new_points),
                        "total_size": len(indices_set)
                    })
                    self.cluster_members[cid] = indices_set
                    self._update_summary(cid, list(indices_set))
        
        # Log summary of updates
        logger.info(f"\n📊 UPDATE SUMMARY:")
        logger.info(f"   New clusters: {new_clusters}")
        logger.info(f"   Updated clusters: {[c['cluster_id'] for c in updated_clusters]}")
        if updated_clusters:
            for update in updated_clusters:
                logger.info(f"      Cluster {update['cluster_id']}: {update['old_size']} → {update['total_size']} chunks (+{update['new_chunks']})")
        
        # Verify summary_df has all clusters
        logger.info(f"✓ Summary DF: {len(self.summary_df)} rows (clusters: {sorted(self.summary_df['cluster_id'].unique().tolist())})")

        # ===== BUILD VECTOR STORE =====
        self.vector_store = build_incremental_vectorstore(
            self.child_df,
            pd.DataFrame(self.summary_df),
            self.embedding_fn
        )
        
        # ===== DETECT SEMANTIC OVERLAPS =====
        self._detect_semantic_overlaps()

        if self.persist_dir:
            # Pass updated clusters to save for incremental updates
            all_updated = new_clusters + [c['cluster_id'] for c in updated_clusters]
            self.save(self.persist_dir, updated_clusters=all_updated if all_updated else None)

        return {
            "status": "success",
            "docs": len(self.texts),
            "clusters": len(global_clusters),
            "updated_clusters": [c['cluster_id'] for c in updated_clusters],
            "new_clusters": new_clusters
        }

    # =========================
    # RETRIEVER
    # =========================
    def create_retriever(self, search_type="similarity", **kwargs):

        if self.vector_store is None:

            if self.persist_dir:
                logger.info("Loading existing index from disk...")
                loaded = self.load(self.persist_dir)

                if not loaded:
                    raise ValueError("No saved index found. Please run ingest() first.")
            else:
                raise ValueError("persist_dir not set")

        logger.info(f"Creating retriever: {search_type}")

        assert self.vector_store is not None

        return self.vector_store.as_retriever(
            search_type=search_type,
            search_kwargs=kwargs
        )


    # =========================
    # SEARCH
    # =========================
    def search_docs(self, query: str, k: int = 5):

        retriever = self.create_retriever(k=k)

        docs = retriever.invoke(query)

        # Log retrieval
        retrieval_record = {
            "query": query,
            "k": k,
            "results_count": len(docs),
            "results": [doc.page_content[:100] for doc in docs],
            "timestamp": pd.Timestamp.now()
        }
        self.retrieval_logs.append(retrieval_record)
        logger.info(f"Search query: '{query}' | Results: {len(docs)}")
        for i, doc in enumerate(docs, 1):
            logger.info(f"  Result {i}: {doc.page_content[:80]}...")

        return [doc.page_content for doc in docs]

    def search_docs_with_score(self, query: str, k: int = 5):

        if self.vector_store is None:
            raise ValueError("No vector store available. Run ingest() or load() first.")

        results = self.vector_store.similarity_search_with_score(query, k=k)

        # Log retrieval with scores
        retrieval_record = {
            "query": query,
            "k": k,
            "search_type": "similarity_with_score",
            "results_count": len(results),
            "results": [{"text": doc.page_content[:100], "score": float(score)} for doc, score in results],
            "timestamp": pd.Timestamp.now()
        }
        self.retrieval_logs.append(retrieval_record)
        logger.info(f"Search query: '{query}' | Results: {len(results)}")
        for i, (doc, score) in enumerate(results, 1):
            logger.info(f"  Result {i} (score={score:.4f}): {doc.page_content[:80]}...")

        return [(doc.page_content, float(score)) for doc, score in results]

    def list_docs(self) -> List[Dict[str, Any]]:
        if self.child_df is None or self.child_df.empty:
            return []

        docs = []
        for idx, row in self.child_df.reset_index(drop=True).iterrows():
            docs.append({
                "id": idx,
                "text": row.get("text", ""),
                "cluster_id": row.get("cluster_id"),
            })
        return docs

    # =========================
    # HYBRID SEARCH (FUSION)
    # =========================
    def search_fusion(self, query: str, k: int = 5, alpha: float = 0.5) -> List[str]:
        """
        Hybrid retrieval combining BM25 + Cosine Similarity.
        
        Args:
            query: Search query
            k: Number of results to return
            alpha: Weight for cosine similarity (0.5 = equal weight)
        
        Returns:
            List of top-k document texts
        """
        if not self.embeddings:
            logger.warning("No embeddings available")
            return []
        
        import faiss
        
        embeddings = np.array(self.embeddings, dtype='float32')
        index = faiss.IndexFlatL2(embeddings.shape[1])
        index.add(embeddings)
        
        metadatas = [
            {
                "text": text,
                "cluster_id": self.child_df[self.child_df["text"] == text]["cluster_id"].values[0]
                if text in self.child_df["text"].values else None
            }
            for text in self.texts
        ]
        
        results = fusion_retrieval(
            query=query,
            embedding_fn=self.embedding_fn,
            index=index,
            metadatas=metadatas,
            k=k,
            alpha=alpha
        )
        
        return results

    # =========================
    # PERSISTENCE
    # =========================
    def save_overlap_report(self, path: Optional[str] = None) -> Optional[str]:
        """
        Save overlap report to CSV.
        
        Args:
            path: Save path (uses persist_dir if not specified)
        
        Returns:
            Path where overlap report was saved, or None if no overlaps
        """
        if path:
            save_path = path
            os.makedirs(path, exist_ok=True)
        elif self.persist_dir:
            save_path = self.persist_dir
        else:
            raise ValueError("No persist_dir specified and no path provided")
        
        try:
            if self.overlap_data:
                overlap_df = pd.DataFrame(self.overlap_data)
                overlap_path = os.path.join(save_path, "overlap_report.csv")
                overlap_df.to_csv(overlap_path, index=False)
                logger.info(f"Overlap report saved to {overlap_path}")
                logger.info(f"Total overlapping chunks: {len(overlap_df)}")
                return overlap_path
            else:
                logger.info("No overlap data to save")
                return None
        except Exception as e:
            logger.error(f"Error saving overlap report: {str(e)}")
            raise

    def save_retrieval_logs(self, path: Optional[str] = None) -> Optional[str]:
        """
        Save retrieval logs to CSV.
        
        Args:
            path: Save path (uses persist_dir if not specified)
        
        Returns:
            Path where retrieval logs were saved, or None if no logs
        """
        if path:
            save_path = path
            os.makedirs(path, exist_ok=True)
        elif self.persist_dir:
            save_path = self.persist_dir
        else:
            raise ValueError("No persist_dir specified and no path provided")
        
        try:
            if self.retrieval_logs:
                # Flatten the retrieval logs for CSV
                flattened_logs = []
                for log in self.retrieval_logs:
                    flattened_logs.append({
                        "query": log.get("query", ""),
                        "k": log.get("k", ""),
                        "search_type": log.get("search_type", "similarity"),
                        "results_count": log.get("results_count", 0),
                        "results_summary": str(log.get("results", [])),
                        "timestamp": log.get("timestamp", "")
                    })
                
                retrieval_df = pd.DataFrame(flattened_logs)
                retrieval_path = os.path.join(save_path, "retrieval_logs.csv")
                retrieval_df.to_csv(retrieval_path, index=False)
                logger.info(f"Retrieval logs saved to {retrieval_path}")
                logger.info(f"Total retrieval operations: {len(retrieval_df)}")
                return retrieval_path
            else:
                logger.info("No retrieval logs to save")
                return None
        except Exception as e:
            logger.error(f"Error saving retrieval logs: {str(e)}")
            raise

    def get_overlap_stats(self) -> Dict[str, Any]:
        """
        Get statistics about overlaps.
        
        Returns:
            Dictionary with overlap statistics
        """
        if not self.overlap_data:
            return {"total_overlaps": 0, "overlapping_chunks": []}
        
        overlap_df = pd.DataFrame(self.overlap_data)
        return {
            "total_overlaps": len(overlap_df),
            "max_clusters_per_chunk": overlap_df["cluster_count"].max(),
            "avg_clusters_per_chunk": overlap_df["cluster_count"].mean(),
            "overlapping_chunks": overlap_df.to_dict(orient="records")
        }

    def get_retrieval_stats(self) -> Dict[str, Any]:
        """
        Get statistics about retrievals.
        
        Returns:
            Dictionary with retrieval statistics
        """
        if not self.retrieval_logs:
            return {"total_retrievals": 0, "avg_results": 0}
        
        total_retrievals = len(self.retrieval_logs)
        total_results = sum(log.get("results_count", 0) for log in self.retrieval_logs)
        avg_results = total_results / total_retrievals if total_retrievals > 0 else 0
        
        return {
            "total_retrievals": total_retrievals,
            "total_results": total_results,
            "avg_results": avg_results,
            "retrievals": self.retrieval_logs
        }
    
    # =========================
    # SAVE & LOAD
    # =========================
    def save(self, path: Optional[str] = None, updated_clusters: Optional[List[int]] = None) -> str:
        """
        Save the state to disk incrementally.
        
        Args:
            path: Save path (uses persist_dir if not specified)
            updated_clusters: List of cluster IDs that were updated (for incremental saves)
        
        Returns:
            Path where state was saved
        """
        if path:
            save_path = path
            os.makedirs(path, exist_ok=True)
        elif self.persist_dir:
            save_path = self.persist_dir
        else:
            raise ValueError("No persist_dir specified and no path provided")
        
        index_path = os.path.join(save_path, "index.faiss")
        meta_path = os.path.join(save_path, "metadata.pkl")
        
        try:
            import faiss
            embeddings = np.array(self.embeddings, dtype='float32')
            index = faiss.IndexFlatL2(embeddings.shape[1])
            index.add(embeddings)
            
            metadatas = [
                {
                    "text": text,
                    "cluster_id": self.child_df[self.child_df["text"] == text]["cluster_id"].values[0]
                    if text in self.child_df["text"].values else None
                }
                for text in self.texts
            ]
            
            save_index_and_meta(index, metadatas, index_path, meta_path)
            
            # Save/Update DataFrames incrementally
            self._save_child_df_incremental(save_path, updated_clusters)
            self._save_summary_df_incremental(save_path, updated_clusters)
            
            # Save overlap report and retrieval logs
            self.save_overlap_report(save_path)
            self.save_retrieval_logs(save_path)
            
            logger.info(f"Successfully saved to {save_path}")
            return save_path
        
        except Exception as e:
            logger.error(f"Error saving: {str(e)}")
            raise

    def _save_child_df_incremental(self, save_path: str, updated_clusters: Optional[List[int]] = None):
        """
        Save child_df incrementally - only update rows for changed clusters.
        
        Args:
            save_path: Directory to save
            updated_clusters: List of cluster IDs that changed (if None, full rewrite)
        """
        child_df_path = os.path.join(save_path, "child_df.csv")
        
        if updated_clusters is None:
            # First save or full rewrite
            self.child_df.to_csv(child_df_path, index=False)
            logger.info(f"✓ child_df.csv created: {len(self.child_df)} rows")
        else:
            # Incremental update
            if os.path.exists(child_df_path):
                # Load existing
                existing_df = pd.read_csv(child_df_path)
                # Remove rows of updated clusters
                existing_df = existing_df[~existing_df["cluster_id"].isin(updated_clusters)]
                # Add new rows from updated clusters
                new_rows = self.child_df[self.child_df["cluster_id"].isin(updated_clusters)]
                # Combine and save
                updated_df = pd.concat([existing_df, new_rows], ignore_index=True)
                updated_df.to_csv(child_df_path, index=False)
                logger.info(f"✓ child_df.csv UPDATED: {len(updated_df)} rows (clusters {updated_clusters} refreshed)")
            else:
                # File doesn't exist yet, create it
                self.child_df.to_csv(child_df_path, index=False)
                logger.info(f"✓ child_df.csv created: {len(self.child_df)} rows")

    def _save_summary_df_incremental(self, save_path: str, updated_clusters: Optional[List[int]] = None):
        """
        Save summary_df incrementally - only update rows for changed clusters.
        
        Args:
            save_path: Directory to save
            updated_clusters: List of cluster IDs that changed (if None, full rewrite)
        """
        summary_df_path = os.path.join(save_path, "summary_df.csv")
        
        if updated_clusters is None:
            # First save or full rewrite
            self.summary_df.to_csv(summary_df_path, index=False)
            logger.info(f"✓ summary_df.csv created: {len(self.summary_df)} rows")
        else:
            # Incremental update
            if os.path.exists(summary_df_path):
                # Load existing
                existing_df = pd.read_csv(summary_df_path)
                # Remove rows of updated clusters
                existing_df = existing_df[~existing_df["cluster_id"].isin(updated_clusters)]
                # Add new rows from updated clusters
                new_rows = self.summary_df[self.summary_df["cluster_id"].isin(updated_clusters)]
                # Combine and save
                updated_df = pd.concat([existing_df, new_rows], ignore_index=True)
                updated_df.to_csv(summary_df_path, index=False)
                logger.info(f"✓ summary_df.csv UPDATED: {len(updated_df)} rows (clusters {updated_clusters} refreshed)")
            else:
                # File doesn't exist yet, create it
                self.summary_df.to_csv(summary_df_path, index=False)
                logger.info(f"✓ summary_df.csv created: {len(self.summary_df)} rows")

    def load(self, path: str) -> bool:
        """
        Load state from disk.
        
        Args:
            path: Load path
        
        Returns:
            True if successful
        """
        try:
            index_path = os.path.join(path, "index.faiss")
            meta_path = os.path.join(path, "metadata.pkl")
            
            index, metadatas = load_index_and_meta(index_path, meta_path)
            
            if index is None:
                logger.warning(f"No saved state found at {path}")
                return False
            
            # Restore texts and embeddings from metadata
            self.texts = [m.get("text", "") for m in metadatas]
            self.embeddings = [index.reconstruct(i).tolist() for i in range(index.ntotal)]
            
            # Load DataFrames
            child_csv = os.path.join(path, "child_df.csv")
            summary_csv = os.path.join(path, "summary_df.csv")
            
            if os.path.exists(child_csv):
                self.child_df = pd.read_csv(child_csv)
            if os.path.exists(summary_csv):
                self.summary_df = pd.read_csv(summary_csv)
            
            # Rebuild vector store
            self.vector_store = build_incremental_vectorstore(
                self.child_df,
                pd.DataFrame(self.summary_df),
                self.embedding_fn
            )
            
            logger.info(f"Successfully loaded from {path}")
            return True
        
        except Exception as e:
            logger.error(f"Error loading: {str(e)}")
            return False
