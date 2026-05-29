"""
Complete RAG evaluation pipeline: ingest → retrieval → evaluation
"""

import os
import logging
from typing import List, Dict, Any, Optional
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv
from langchain_text_splitters import RecursiveCharacterTextSplitter

# Custom imports
from src.retrieval.naive_rag.retrieve import NaiveRAG
from evaluation.retrieval.rag import evaluate_rag

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

load_dotenv()


def load_vifactcheck_data(
    split: str = "train",
    sample_size: Optional[int] = None,
) -> pd.DataFrame:
    """
    Load ViFactCheck dataset from Hugging Face.
    
    Args:
        split: Dataset split (train/dev/test/eval/all)
        sample_size: Number of samples to use (None = all)
    
    Returns:
        DataFrame with columns: id, claim, evidence, label
    """
    logger.info(f"Loading ViFactCheck dataset (split={split})...")
    
    hf_data = HF_Data()
    result = hf_data.load_data(
        dataset_name="tranthaihoa/vifactcheck",
        split=split  # type: ignore
    )
    
    # Handle both single DataFrame and Dict[str, DataFrame] returns
    if isinstance(result, dict):
        # If all splits, take the first one (usually train)
        df = list(result.values())[0]
        logger.info(f"Multiple splits loaded, using first split")
    elif isinstance(result, pd.DataFrame):
        df = result
    else:
        raise ValueError("Failed to load dataset")
    
    logger.info(f"Loaded {len(df)} samples")
    
    if sample_size and len(df) > sample_size:
        df = df.sample(n=sample_size, random_state=42)
        logger.info(f"Sampled {len(df)} examples")
    
    return df


def chunk_evidence_texts(
    texts: List[str],
    chunk_size: int = 1000,
    chunk_overlap: int = 100,
) -> List[str]:
    """
    Split long evidence texts into smaller chunks.
    
    Args:
        texts: List of evidence documents
        chunk_size: Chunk size in characters
        chunk_overlap: Overlap between chunks
    
    Returns:
        List of chunked texts
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", "。", ".", " ", ""]
    )
    
    all_chunks = []
    for text in texts:
        chunks = splitter.split_text(text)
        all_chunks.extend(chunks)
    
    logger.info(f"Split {len(texts)} documents into {len(all_chunks)} chunks")
    return all_chunks


def ingest_and_retrieval(
    df: pd.DataFrame,
    embed_model: str = "mxbai-embed-large",
    embed_model_type: str = "ollama",
    collection_name: str = "vifactcheck",
    persist_dir: str = "./chroma_store_eval",
    k: int = 3,
) -> Dict[str, Any]:
    """
    Ingest evidence into NaiveRAG and perform retrieval for evaluation.
    
    Args:
        df: DataFrame with 'claim' and 'evidence' columns
        embed_model: Embedding model name
        embed_model_type: Type of embedding (ollama/st/openai)
        collection_name: Chroma collection name
        persist_dir: Directory to persist Chroma store
        k: Number of top-k documents to retrieve
    
    Returns:
        Dictionary with retrieved contexts and metadata
    """
    logger.info("Initializing NaiveRAG...")
    
    rag = NaiveRAG(
        collection=collection_name,
        embed_model=embed_model,
        persist_dir=persist_dir,
        embedd_model_type=embed_model_type,
    )
    
    # Prepare evidence chunks for ingestion
    logger.info("Preparing evidence chunks...")
    evidence_texts = df['evidence'].dropna().tolist()
    chunks = chunk_evidence_texts(evidence_texts)
    
    # Ingest
    logger.info("Ingesting chunks into vector store...")
    ingest_result = rag.ingest(chunks)
    logger.info(f"Ingest result: {ingest_result}")
    
    # Retrieve contexts for each claim
    logger.info(f"Retrieving top-{k} contexts for each claim...")
    retrieval_results = []
    claims = df['claim'].tolist()
    
    for idx, claim in enumerate(claims):
        try:
            contexts = rag.search_docs(claim, k=k)
            retrieval_results.append({
                'claim_id': idx,
                'claim': claim,
                'retrieved_contexts': contexts,
                'context_count': len(contexts),
            })
            
            if (idx + 1) % 10 == 0:
                logger.info(f"Retrieved contexts for {idx + 1}/{len(claims)} claims")
        
        except Exception as e:
            logger.error(f"Error retrieving for claim {idx}: {e}")
            retrieval_results.append({
                'claim_id': idx,
                'claim': claim,
                'retrieved_contexts': [],
                'context_count': 0,
                'error': str(e),
            })
    
    return {
        'rag_instance': rag,
        'retrieval_results': retrieval_results,
        'chunks_count': len(chunks),
    }


def prepare_evaluation_data(
    df: pd.DataFrame,
    retrieval_results: List[Dict],
) -> Dict[str, List]:
    """
    Prepare data for RAGAS evaluation.
    
    Args:
        df: Original DataFrame with ground truth labels
        retrieval_results: Retrieval results from ingest_and_retrieval
    
    Returns:
        Dictionary with predictions, references, contexts, questions
    """
    logger.info("Preparing evaluation data...")
    
    predictions = []
    references = []
    contexts = []
    questions = []
    
    for result in retrieval_results:
        if result['context_count'] > 0:
            # Use retrieved contexts as "prediction"
            prediction = " ".join(result['retrieved_contexts'])
            predictions.append(prediction)
            
            # Use claim as question
            questions.append(result['claim'])
            
            # Contexts as list
            contexts.append(result['retrieved_contexts'])
            
            # For ground truth, we can use the label or evidence
            # Here we use evidence as reference
            idx = result['claim_id']
            if idx < len(df):
                references.append(df.iloc[idx]['evidence'] if pd.notna(df.iloc[idx]['evidence']) else "N/A")
            else:
                references.append("N/A")
    
    logger.info(f"Prepared {len(predictions)} evaluation samples")
    
    return {
        'predictions': predictions,
        'references': references,
        'contexts': contexts,
        'questions': questions,
    }


def run_evaluation_pipeline(
    dataset_split: str = "train",
    sample_size: Optional[int] = 50,
    embed_model: str = "mxbai-embed-large",
    embed_model_type: str = "ollama",
    k: int = 3,
    output_dir: str = "./evaluation/experiments",
) -> Dict[str, Any]:
    """
    Run complete RAG evaluation pipeline.
    
    Args:
        dataset_split: Dataset split to use
        sample_size: Number of samples (None = all)
        embed_model: Embedding model
        embed_model_type: Embedding backend type
        k: Number of top-k documents to retrieve
        output_dir: Directory to save results
    
    Returns:
        Evaluation results dictionary
    """
    logger.info("=" * 60)
    logger.info("Starting RAG Evaluation Pipeline")
    logger.info("=" * 60)
    
    # Step 1: Load data
    logger.info("\n[STEP 1] Loading data...")
    try:
        df = load_vifactcheck_data(split=dataset_split, sample_size=sample_size)
    except Exception as e:
        logger.error(f"Failed to load data: {e}")
        logger.info("Creating sample data for demonstration...")
        # Fallback: create sample data
        df = pd.DataFrame({
            'claim': [
                'Việt Nam nằm ở Đông Nam Á',
                'Thủ đô của Việt Nam là Hà Nội',
                'Tiếng Việt sử dụng chữ Latinh',
            ],
            'evidence': [
                'Việt Nam là một quốc gia nằm ở Đông Nam Á, biên giới với Trung Quốc, Lào và Campuchia',
                'Hà Nội là thủ đô của nước Cộng hòa Xã hội chủ nghĩa Việt Nam từ năm 1010',
                'Chữ Việt Nam hiện nay sử dụng chữ cái Latinh kèm các dấu (chữ Quốc Ngữ)',
            ],
            'label': ['SUPPORTED', 'SUPPORTED', 'SUPPORTED'],
        })
        logger.info(f"Created sample dataset with {len(df)} samples")
    
    # Step 2: Ingest and retrieve
    logger.info("\n[STEP 2] Ingesting data and retrieving contexts...")
    try:
        ingest_data = ingest_and_retrieval(
            df=df,
            embed_model=embed_model,
            embed_model_type=embed_model_type,
            k=k,
        )
    except Exception as e:
        logger.error(f"Failed during ingest and retrieval: {e}")
        raise
    
    # Step 3: Prepare evaluation data
    logger.info("\n[STEP 3] Preparing evaluation data...")
    eval_data = prepare_evaluation_data(df, ingest_data['retrieval_results'])
    
    # Step 4: Run evaluation
    logger.info("\n[STEP 4] Running RAGAS evaluation...")
    try:
        scores = evaluate_rag(
            predictions=eval_data['predictions'],
            references=eval_data['references'],
            contexts=eval_data['contexts'],
            questions=eval_data['questions'],
        )
        logger.info(f"Evaluation scores: {scores}")
    except Exception as e:
        logger.error(f"Failed during evaluation: {e}")
        scores = {}
    
    # Step 5: Save results
    logger.info("\n[STEP 5] Saving results...")
    os.makedirs(output_dir, exist_ok=True)
    
    # Save retrieval results
    retrieval_df = pd.DataFrame(ingest_data['retrieval_results'])
    retrieval_path = os.path.join(output_dir, 'retrieval_results.csv')
    retrieval_df.to_csv(retrieval_path, index=False)
    logger.info(f"Saved retrieval results to {retrieval_path}")
    
    # Save evaluation scores
    scores_df = pd.DataFrame([scores])
    scores_path = os.path.join(output_dir, 'evaluation_scores.csv')
    scores_df.to_csv(scores_path, index=False)
    logger.info(f"Saved evaluation scores to {scores_path}")
    
    # Save summary
    summary = {
        'dataset_split': dataset_split,
        'sample_size': sample_size or len(df),
        'embed_model': embed_model,
        'embed_model_type': embed_model_type,
        'k': k,
        'total_documents': ingest_data['chunks_count'],
        'total_queries': len(eval_data['predictions']),
        **scores,
    }
    
    summary_df = pd.DataFrame([summary])
    summary_path = os.path.join(output_dir, 'evaluation_summary.csv')
    summary_df.to_csv(summary_path, index=False)
    logger.info(f"Saved evaluation summary to {summary_path}")
    
    logger.info("\n" + "=" * 60)
    logger.info("RAG Evaluation Pipeline Completed!")
    logger.info("=" * 60)
    
    return {
        'scores': scores,
        'summary': summary,
        'retrieval_results': ingest_data['retrieval_results'],
    }


if __name__ == "__main__":
    # Run evaluation pipeline with default parameters
    results = run_evaluation_pipeline(
        dataset_split="train",
        sample_size=20,  # Start with small sample
        embed_model="mxbai-embed-large",
        embed_model_type="ollama",
        k=3,
    )
    
    print("\n" + "=" * 60)
    print("Final Scores:")
    print("=" * 60)
    for metric, score in results['scores'].items():
        print(f"{metric}: {score:.4f}")
