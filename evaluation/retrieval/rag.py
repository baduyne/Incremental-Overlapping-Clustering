from __future__ import annotations

import os
from typing import Any, Dict, List, Optional, Sequence

from datasets import Dataset
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from pydantic.v1 import SecretStr
from ragas import evaluate
from ragas.metrics import context_precision, context_recall


def _validate_lengths(
    predictions: Sequence[str],
    references: Sequence[str],
    contexts: Sequence[Sequence[str]],
    questions: Sequence[str],
) -> None:
    expected = len(predictions)
    if not (len(references) == len(contexts) == len(questions) == expected):
        raise ValueError(
            "predictions, references, contexts, and questions must have the same length. "
            f"Got predictions={len(predictions)}, references={len(references)}, "
            f"contexts={len(contexts)}, questions={len(questions)}"
        )


def _extract_metric_scores(ragas_result: Any) -> Dict[str, float]:
    """Extract aggregate metric scores from ragas evaluate output."""
    if isinstance(ragas_result, dict):
        return {k: float(v) for k, v in ragas_result.items() if isinstance(v, (int, float))}

    if hasattr(ragas_result, "to_dict"):
        data = ragas_result.to_dict()
        if isinstance(data, dict):
            return {k: float(v) for k, v in data.items() if isinstance(v, (int, float))}

    if hasattr(ragas_result, "__dict__") and isinstance(ragas_result.__dict__, dict):
        data = ragas_result.__dict__
        if "scores" in data and isinstance(data["scores"], list):
            rows = data["scores"]
            if rows:
                keys = [k for k in rows[0].keys() if isinstance(rows[0].get(k), (int, float))]
                return {
                    key: float(sum(float(row.get(key, 0.0)) for row in rows) / len(rows))
                    for key in keys
                }

    raise ValueError("Could not extract metric scores from ragas evaluation result")



def evaluate_rag(
    predictions: List[str],
    references: List[str],
    contexts: List[List[str]],
    questions: Optional[List[str]] = None,
    llm: Any = None,
    embeddings: Any = None,
) -> Dict[str, float]:
    """
    Evaluate RAG outputs with RAGAS metrics.

    Pass `llm` and `embeddings` explicitly when possible.
    If `use_openrouter=True`, the function will build an OpenRouter judge LLM
    and embeddings from `OPENROUTER_API_KEY`.
    """
    if questions is None:
        questions = [f"question_{i}" for i in range(len(predictions))]

    _validate_lengths(predictions, references, contexts, questions)

    dataset = Dataset.from_dict(
        {
            "question": list(questions),
            "answer": list(predictions),
            "contexts": [list(ctx) for ctx in contexts],
            "ground_truth": list(references),
        }
    )

    ragas_result = evaluate(
        dataset=dataset,
        metrics=[context_recall, context_precision],
        llm=llm,
        embeddings=embeddings,
    )

    return _extract_metric_scores(ragas_result)
