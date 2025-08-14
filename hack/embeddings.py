from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np
import faiss  # type: ignore
from sentence_transformers import SentenceTransformer

from pdf_processing import Chunk


_MODEL_CACHE: Dict[str, SentenceTransformer] = {}


def get_embedding_model(model_name: str) -> SentenceTransformer:
    """Load or fetch from cache the SentenceTransformer model."""
    global _MODEL_CACHE
    if model_name in _MODEL_CACHE:
        return _MODEL_CACHE[model_name]
    model = SentenceTransformer(model_name)
    _MODEL_CACHE[model_name] = model
    return model


def build_embeddings_and_index(
    chunks: List[Chunk],
    embedding_model: SentenceTransformer,
) -> Tuple[faiss.IndexFlatIP, Dict[int, Chunk], int]:
    """Compute embeddings for chunks, normalize for cosine similarity, and build a FAISS index.

    Returns:
        (index, id_to_chunk, embedding_dim)
    """
    texts = [c.text for c in chunks]
    # SentenceTransformers returns numpy array of shape (N, D)
    embeddings = embedding_model.encode(texts, batch_size=64, show_progress_bar=True, convert_to_numpy=True, normalize_embeddings=False)
    if not isinstance(embeddings, np.ndarray):
        embeddings = np.array(embeddings)
    # Ensure float32 for FAISS
    embeddings = embeddings.astype("float32")

    # Normalize to use inner product as cosine similarity
    norms = np.linalg.norm(embeddings, axis=1, keepdims=True) + 1e-12
    embeddings = embeddings / norms

    embedding_dim = embeddings.shape[1]
    index = faiss.IndexFlatIP(embedding_dim)
    index.add(embeddings)

    # Map row id -> chunk, also set Chunk.id
    id_to_chunk: Dict[int, Chunk] = {}
    for i, chunk in enumerate(chunks):
        chunk.id = i
        id_to_chunk[i] = chunk

    return index, id_to_chunk, embedding_dim


