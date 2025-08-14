from __future__ import annotations

from typing import Dict, List, Any

import numpy as np
import faiss  # type: ignore
from sentence_transformers import SentenceTransformer

from pdf_processing import Chunk


def search_similar_passages(
    faiss_index: faiss.IndexFlatIP,
    query: str,
    embedding_model: SentenceTransformer,
    id_to_chunk: Dict[int, Chunk],
    top_k: int = 6,
) -> List[Dict[str, Any]]:
    """Search FAISS index for passages similar to the query.

    Returns a list of dicts with keys: 'chunk' and 'score'.
    """
    query_embedding = embedding_model.encode([query], convert_to_numpy=True, normalize_embeddings=False)
    if not isinstance(query_embedding, np.ndarray):
        query_embedding = np.array(query_embedding)
    query_vec = query_embedding.astype("float32")[0]

    # Normalize for cosine similarity
    norm = np.linalg.norm(query_vec) + 1e-12
    query_vec = query_vec / norm

    scores, indices = faiss_index.search(np.expand_dims(query_vec, axis=0), top_k)
    scores = scores[0]
    indices = indices[0]

    results: List[Dict[str, Any]] = []
    for idx, score in zip(indices, scores):
        if idx == -1:
            continue
        chunk = id_to_chunk.get(int(idx))
        if not chunk:
            continue
        results.append({"chunk": chunk, "score": float(score)})

    # Sort descending by score just in case
    results.sort(key=lambda x: x["score"], reverse=True)
    return results


