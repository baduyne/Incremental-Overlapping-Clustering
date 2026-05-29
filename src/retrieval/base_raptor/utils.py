import numpy as np
import pandas as pd
from typing import List, Dict, Any, Optional

from sklearn.mixture import GaussianMixture
from langchain_openai.embeddings import OpenAIEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_openai import ChatOpenAI
from langchain_classic.retrievers import ContextualCompressionRetriever
from langchain_classic.retrievers.document_compressors import LLMChainExtractor
from langchain_core.messages import AIMessage
from langchain_community.docstore.document import Document
import matplotlib.pyplot as plt
import logging
import os
import sys
from dotenv import load_dotenv



def extract_text(item):
    """Extract text content from either a string or an AIMessage object."""
    if isinstance(item, AIMessage):
        content = item.content
        return content if isinstance(content, str) else str(content)
    return str(item)


def embed_texts(texts: List[str]) -> List[List[float]]:
    """Embed texts using OpenAIEmbeddings."""
    embeddings = OpenAIEmbeddings()
    logging.info(f"Embedding {len(texts)} texts")
    return embeddings.embed_documents([extract_text(text) for text in texts])


def perform_clustering(embeddings: np.ndarray, n_clusters: int = 10) -> np.ndarray:
    """Perform clustering on embeddings using Gaussian Mixture Model."""
    logging.info(f"Performing clustering with {n_clusters} clusters")
    gm = GaussianMixture(n_components=n_clusters, random_state=42)
    return gm.fit_predict(embeddings)


def summarize_texts(texts: List[str], llm: ChatOpenAI, tracker = None) -> str:
    """Summarize a list of texts using OpenAI."""
    logging.info(f"Summarizing {len(texts)} texts")
    prompt = PromptTemplate.from_template("Summarize the following text concisely:\n\n{text}")
    chain = prompt | llm
    input_data = {"text": "\n\n".join([extract_text(text) for text in texts])}
    result = chain.invoke(input_data)
    # Thêm tracker
    if tracker:
        model_name = getattr(result, "model", None) or getattr(llm, "model_name", "gpt-3.5-turbo")
        tracker.track(result, model_name, {"task": "chat"})
    return str(extract_text(result))


def visualize_clusters(embeddings: np.ndarray, labels: np.ndarray, level: int):
    """Visualize clusters using PCA."""
    from sklearn.decomposition import PCA

    pca = PCA(n_components=2)
    reduced_embeddings = pca.fit_transform(embeddings)

    plt.figure(figsize=(10, 8))
    scatter = plt.scatter(
        reduced_embeddings[:, 0],
        reduced_embeddings[:, 1],
        c=labels.tolist(),
        cmap="viridis",
    )
    plt.colorbar(scatter)
    plt.title(f"Cluster Visualization - Level {level}")
    plt.xlabel("First Principal Component")
    plt.ylabel("Second Principal Component")
    plt.show()


def build_vectorstore(tree_results: Dict[int, pd.DataFrame], embeddings) -> FAISS:
    """Build a FAISS vectorstore from all texts in the RAPTOR tree."""
    all_texts = []
    all_embeddings = []
    all_metadatas = []

    for level, df in tree_results.items():
        all_texts.extend([str(text) for text in df["text"].tolist()])
        all_embeddings.extend(
            [
                embedding.tolist() if isinstance(embedding, np.ndarray) else embedding
                for embedding in df["embedding"].tolist()
            ]
        )
        all_metadatas.extend(df["metadata"].tolist())

    logging.info(f"Building vectorstore with {len(all_texts)} texts")
    documents = [
        Document(page_content=str(text), metadata=metadata) for text, metadata in zip(all_texts, all_metadatas)
    ]
    return FAISS.from_documents(documents, embeddings)


def create_retriever(vectorstore: FAISS, llm: ChatOpenAI) -> ContextualCompressionRetriever:
    """Create a retriever with contextual compression."""
    logging.info("Creating contextual compression retriever")
    base_retriever = vectorstore.as_retriever()

    prompt = PromptTemplate.from_template(
        "Given the following context and question, extract only the relevant information for answering the question:\n\n"
        "Context: {context}\n"
        "Question: {question}\n\n"
        "Relevant Information:"
    )

    extractor = LLMChainExtractor.from_llm(llm, prompt=prompt)
    return ContextualCompressionRetriever(base_compressor=extractor, base_retriever=base_retriever)
