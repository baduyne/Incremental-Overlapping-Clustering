import numpy as np
from langchain.embeddings.base import Embeddings
from typing import List, Union
import pandas as pd

from src.schemas.extract_content import ExtractContent
from src.prompt_engineering.template import extract_content_prompt
from src.schemas.cluster_summary import ClusterSummary




class STEmbeddingFunction(Embeddings):
    def __init__(self, model):
        self.model = model

    def embed_documents(self, texts):
        return self.model.encode(texts, convert_to_numpy=True).tolist()

    def embed_query(self, text):
        return self.model.encode([text], convert_to_numpy=True)[0].tolist()


def cosine_similarities(xb: np.ndarray, query_emb: np.ndarray) -> np.ndarray:
    """Compute cosine similarities between rows of xb and single query_emb.

    Handles normalization and small epsilon for numerical stability.
    Returns a 1D array of similarities.
    """
    xb_norm = xb / (np.linalg.norm(xb, axis=1, keepdims=True) + 1e-9)
    q_norm = query_emb / (np.linalg.norm(query_emb) + 1e-9)
    return np.dot(xb_norm, q_norm)


async def preprocessing(
    df: Union[pd.DataFrame, pd.Series, List[str]],
    columns: Union[List[str], str],
    llm,
    tracker=None,
) -> List[str]:
    if isinstance(columns, str):
        columns = [columns]

    if isinstance(df, pd.Series):
        df = df.to_frame()

    texts = []
    for _, row in df.iterrows():
        combined = " ".join(str(row[c]) for c in columns)
        sentences = await extract_sentences(llm, tracker, combined)
        texts.extend(sentences)

    return texts


async def extract_sentences(llm, tracker, text: str):
    extract_llm = llm.with_structured_output(ExtractContent, include_raw=True)
    result = await extract_llm.ainvoke(extract_content_prompt.format(content=text))
    if tracker:
        model_name = getattr(result["raw"], "model", None) or getattr(llm, "model_name", "gpt-3.5-turbo")
        tracker.track(result["raw"], model_name, {"task": "structured"})
    return result.sentences


async def get_summary(llm, sentences: List[str]):
    llm_summary = llm.with_structured_output(ClusterSummary, include_raw=True)
    result = await llm_summary.ainvoke(extract_content_prompt.format(content=" ".join(sentences)))
    return result.summary
