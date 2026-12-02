"""Обёртка над multilingual-e5-small.

E5 требует префиксы:
- "passage: " для документов (чанков)
- "query: "   для запросов
Без них качество поиска сильно падает.
"""
from __future__ import annotations

import numpy as np
from sentence_transformers import SentenceTransformer


MODEL_NAME = "intfloat/multilingual-e5-small"
QUERY_PREFIX = "query: "
PASSAGE_PREFIX = "passage: "


class E5Embedder:
    def __init__(self, model_name: str = MODEL_NAME) -> None:
        self.model = SentenceTransformer(model_name)
        self.dim: int = self.model.get_sentence_embedding_dimension()
        print(f"Модель: {model_name}, dim={self.dim}")

    def encode_passages(
        self,
        texts: list[str],
        batch_size: int = 64,
        show_progress: bool = True,
    ) -> np.ndarray:
        prefixed = [PASSAGE_PREFIX + t for t in texts]
        return self.model.encode(
            prefixed,
            batch_size=batch_size,
            normalize_embeddings=True,
            show_progress_bar=show_progress,
            convert_to_numpy=True,
        ).astype(np.float32)

    def encode_queries(
        self,
        texts: list[str] | str,
        batch_size: int = 64,
    ) -> np.ndarray:
        if isinstance(texts, str):
            texts = [texts]
        prefixed = [QUERY_PREFIX + t for t in texts]
        return self.model.encode(
            prefixed,
            batch_size=batch_size,
            normalize_embeddings=True,
            show_progress_bar=False,
            convert_to_numpy=True,
        ).astype(np.float32)