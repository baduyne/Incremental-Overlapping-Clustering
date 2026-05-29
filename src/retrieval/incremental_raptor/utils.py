"""
Utilities for IncrementalRAPTOR:
- Text processing (extract_sentences, preprocessing, get_summary)
- FAISS storage (load/save index)
- Fusion retrieval (BM25 + Cosine)
"""

import os
import pickle
from typing import List, Dict, Optional, Any, Tuple, Union

import numpy as np
import pandas as pd
import faiss
from rank_bm25 import BM25Okapi

import logging
from langchain_community.vectorstores.faiss import FAISS
from langchain_core.documents import Document

logger = logging.getLogger(__name__)


# ========== TEXT PROCESSING ==========

async def extract_sentences(text: str, llm, extract_content_prompt) -> List[str]:
    """
    Extract sentences from text using LLM with structured output.
    
    Args:
        text: Input text to extract sentences from
        llm: LLM client with structured output capability
        extract_content_prompt: Prompt template for extraction
    
    Returns:
        List of extracted sentences
    """
    from src.schemas.extract_content import ExtractContent
    
    extract_llm = llm.with_structured_output(ExtractContent)
    result = await extract_llm.ainvoke(
        extract_content_prompt.format(content=text)
    )
    logger.info(f"Extracted {len(result.sentences)} sentences")
    return result.sentences


async def get_summary(sentences: List[str], llm, extract_content_prompt) -> str:
    """
    Generate summary for a cluster of sentences using LLM.
    
    Args:
        sentences: List of sentences to summarize
        llm: LLM client with structured output capability
        extract_content_prompt: Prompt template for summarization
    
    Returns:
        Summary text
    """
    from src.schemas.cluster_summary import ClusterSummary
    
    llm_summary = llm.with_structured_output(ClusterSummary)
    result = await llm_summary.ainvoke(
        extract_content_prompt.format(content=" ".join(sentences))
    )
    return result.summary


async def preprocessing(
    df: Union[pd.DataFrame, pd.Series],
    columns: Union[List[str], str],
    llm,
    extract_content_prompt,
) -> List[str]:
    """
    Preprocess data: extract texts and sentences from dataframe.
    
    Args:
        df: Input dataframe or series
        columns: Column name(s) to extract from
        llm: LLM client for sentence extraction
        extract_content_prompt: Prompt template
    
    Returns:
        List of extracted sentences
    """
    if isinstance(columns, str):
        columns = [columns]

    if isinstance(df, pd.Series):
        df = df.to_frame()

    texts = []
    for _, row in df.iterrows():
        combined = " ".join(str(row[c]) for c in columns)
        texts.extend(await extract_sentences(combined, llm, extract_content_prompt))

    logger.info(f"Preprocessing: extracted {len(texts)} texts from {len(df)} rows")
    return texts


# ========== FAISS INDEX MANAGEMENT ==========

def load_index_and_meta(index_path: str, meta_path: str) -> Tuple[Optional[faiss.Index], List[Dict]]:
    """
    Load FAISS index and metadata from disk.
    
    Args:
        index_path: Path to FAISS index file
        meta_path: Path to metadata pickle file
    
    Returns:
        Tuple of (FAISS index, list of metadata dicts)
        Returns (None, []) if files don't exist
    """
    if os.path.exists(index_path) and os.path.exists(meta_path):
        try:
            index = faiss.read_index(index_path)
            with open(meta_path, "rb") as f:
                metadatas = pickle.load(f)
            logger.info(f"Loaded FAISS index with {index.ntotal} docs")
            return index, metadatas
        except Exception as e:
            logger.error(f"Error loading index: {str(e)}")
            return None, []
    
    logger.info(f"No existing index found at {index_path}")
    return None, []


def save_index_and_meta(
    index: Optional[faiss.Index],
    metadatas: List[Dict],
    index_path: str,
    meta_path: str,
) -> None:
    """
    Save FAISS index and metadata to disk.
    
    Args:
        index: FAISS index to save
        metadatas: List of metadata dicts
        index_path: Path to save index file
        meta_path: Path to save metadata file
    """
    try:
        if index is not None:
            faiss.write_index(index, index_path)
            logger.info(f"Saved FAISS index with {index.ntotal} docs to {index_path}")
        
        with open(meta_path, "wb") as f:
            pickle.dump(metadatas, f)
        logger.info(f"Saved metadata to {meta_path}")
    except Exception as e:
        logger.error(f"Error saving index: {str(e)}")
        raise


def create_faiss_index(embeddings: np.ndarray) -> faiss.Index:
    """
    Create FAISS IndexFlatL2 from embeddings.
    
    Args:
        embeddings: numpy array of shape (n_docs, embedding_dim)
    
    Returns:
        FAISS index
    """
    if embeddings.ndim != 2:
        raise ValueError(f"Expected 2D embeddings, got {embeddings.ndim}D")
    
    dim = embeddings.shape[1]
    index = faiss.IndexFlatL2(dim)
    index.add(embeddings.astype('float32'))
    logger.info(f"Created FAISS index with dimension {dim}")
    return index


# ========== FUSION RETRIEVAL ==========

def fusion_retrieval(
    query: str,
    embedding_fn,
    index: Optional[faiss.Index],
    metadatas: List[Dict],
    k: int = 5,
    alpha: float = 0.5,
) -> List[str]:
    """
    Hybrid retrieval combining BM25 + Cosine Similarity.
    
    Score = alpha * cosine_sim + (1 - alpha) * bm25_score
    
    Args:
        query: Search query
        embedding_fn: Embedding function (must have embed_query method)
        index: FAISS index
        metadatas: List of metadata dicts (must have 'text' or 'summary' field)
        k: Number of results to return
        alpha: Weight for cosine similarity (BM25 weight = 1 - alpha)
    
    Returns:
        List of top-k document texts
    """
    if index is None or not metadatas:
        logger.warning("Empty index or metadata")
        return []
    
    # Extract document texts from metadata
    docs = [m.get('text') or m.get('summary') or '' for m in metadatas]
    if not any(docs):
        logger.warning("No valid documents in metadata")
        return []
    
    # ===== BM25 Scoring =====
    try:
        tokenized = [d.split() for d in docs]
        bm25 = BM25Okapi(tokenized)
        bm_scores = np.array(bm25.get_scores(query.split()))
    except Exception as e:
        logger.warning(f"BM25 scoring failed: {str(e)}, using zeros")
        bm_scores = np.zeros(len(docs))
    
    # ===== Cosine Similarity Scoring =====
    try:
        query_emb = np.array(embedding_fn.embed_query(query)).astype('float32')
        
        # Reconstruct all embeddings from FAISS index
        xb = np.vstack([index.reconstruct(i) for i in range(index.ntotal)])
        
        # Normalize for cosine similarity
        xb_norm = xb / (np.linalg.norm(xb, axis=1, keepdims=True) + 1e-9)
        q_norm = query_emb / (np.linalg.norm(query_emb) + 1e-9)
        cos_sims = np.dot(xb_norm, q_norm)
    except Exception as e:
        logger.warning(f"Cosine similarity scoring failed: {str(e)}")
        cos_sims = np.zeros(len(docs))
    
    # ===== Normalize and Combine Scores =====
    bm_scores_min, bm_scores_max = bm_scores.min(), bm_scores.max()
    if bm_scores_max > bm_scores_min:
        bm_scores_norm = (bm_scores - bm_scores_min) / (bm_scores_max - bm_scores_min + 1e-9)
    else:
        bm_scores_norm = np.zeros_like(bm_scores)
    
    cos_sims_min, cos_sims_max = cos_sims.min(), cos_sims.max()
    if cos_sims_max > cos_sims_min:
        cos_sims_norm = (cos_sims - cos_sims_min) / (cos_sims_max - cos_sims_min + 1e-9)
    else:
        cos_sims_norm = np.zeros_like(cos_sims)
    
    # Weighted fusion
    scores = alpha * cos_sims_norm + (1 - alpha) * bm_scores_norm
    
    # Get top-k indices
    idx = np.argsort(scores)[::-1][:k]
    
    logger.info(f"Fusion retrieval: returned {len(idx)} results")
    return [docs[i] for i in idx]

def build_incremental_vectorstore(child_df: pd.DataFrame,
                                  summary_df: pd.DataFrame,
                                  embedding_fn) -> FAISS:
    """
    Build vectorstore from BOTH:
    - child (level 0)
    - summary (level 1)
    """

    documents = []

    # ===== LEVEL 0 =====
    for _, row in child_df.iterrows():
        documents.append(
            Document(
                page_content=row["text"],
                metadata={
                    "level": 0,
                    "cluster_id": row["cluster_id"]
                }
            )
        )

    # ===== LEVEL 1 =====
    for _, row in summary_df.iterrows():
        documents.append(
            Document(
                page_content=row["summary"],
                metadata={
                    "level": 1,
                    "cluster_id": row["cluster_id"]
                }
            )
        )

    logger.info(f"Building FAISS with {len(documents)} docs (child + summary)")

    return FAISS.from_documents(documents, embedding_fn)
