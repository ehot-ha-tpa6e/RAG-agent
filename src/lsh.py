"""LSH-индекс на случайных гиперплоскостях (SimHash).

Задание 1 из ДЗ: реализовать быстрый поиск ближайших соседей
по косинусному сходству без полного перебора.

Идея:
- L хеш-таблиц, в каждой k случайных гиперплоскостей.
- Хеш вектора = k бит (1 если вектор по ту же сторону от гиперплоскости, что и нормаль).
- Поиск: берем хеши запроса во всех L таблицах, собираем объединение
  кандидатов, переранжируем по косинусу, отдаем top-n.
"""
from __future__ import annotations

import numpy as np


class LSHIndex:
    def __init__(
        self,
        dim: int,
        n_tables: int = 8,
        n_planes: int = 4,
        random_state: int | None = 42,
    ) -> None:
        """Создает LSH-индекс.

        Args:
            dim: размерность векторов.
            n_tables: число хеш-таблиц (L).
            n_planes: число гиперплоскостей в таблице (k).
            random_state: для воспроизводимости.
        """
        if dim <= 0:
            raise ValueError("dim должен быть > 0")
        if n_tables <= 0 or n_planes <= 0:
            raise ValueError("n_tables и n_planes должны быть > 0")

        self.dim = dim
        self.n_tables = n_tables
        self.n_planes = n_planes
        rng = np.random.default_rng(random_state)

        # planes[i] — матрица (n_planes, dim) для i-й таблицы.
        # Строки — нормали гиперплоскостей, сэмплируем из N(0, 1).
        self.planes = [
            rng.normal(size=(n_planes, dim)).astype(np.float32)
            for _ in range(n_tables)
        ]

        # tables[i] — dict: hash_bits (tuple 0/1) -> list of vector indices
        self.tables: list[dict[tuple[int, ...], list[int]]] = [
            {} for _ in range(n_tables)
        ]

        # Храним сами векторы (нужны для переранжирования и для add)
        self._vectors: list[np.ndarray] = []

    def _hash(self, vector: np.ndarray, table_idx: int) -> tuple[int, ...]:
        """Считает хеш вектора в таблице table_idx."""
        planes = self.planes[table_idx]
        projections = planes @ vector  # (n_planes,)
        return tuple(int(x > 0) for x in projections)

    def add(self, vector: np.ndarray) -> int:
        """Добавляет вектор в индекс, возвращает его id."""
        vector = np.asarray(vector, dtype=np.float32).ravel()
        if vector.shape[0] != self.dim:
            raise ValueError(f"ожидалась размерность {self.dim}, получено {vector.shape[0]}")

        idx = len(self._vectors)
        self._vectors.append(vector)

        for t in range(self.n_tables):
            h = self._hash(vector, t)
            self.tables[t].setdefault(h, []).append(idx)

        return idx

    def add_batch(self, vectors: np.ndarray) -> None:
        """Батчевое добавление (n, dim)."""
        vectors = np.asarray(vectors, dtype=np.float32)
        if vectors.ndim != 2 or vectors.shape[1] != self.dim:
            raise ValueError(f"ожидался shape (n, {self.dim}), получено {vectors.shape}")

        for i in range(vectors.shape[0]):
            self._vectors.append(vectors[i])
            for t in range(self.n_tables):
                h = self._hash(vectors[i], t)
                self.tables[t].setdefault(h, []).append(len(self._vectors) - 1)

    def _get_candidates(self, query: np.ndarray) -> list[int]:
        """Собирает кандидатов из всех L таблиц."""
        candidates: set[int] = set()
        for t in range(self.n_tables):
            h = self._hash(query, t)
            bucket = self.tables[t].get(h)
            if bucket:
                candidates.update(bucket)
        return list(candidates)

    def search(self, query: np.ndarray, top_n: int = 5) -> list[tuple[int, float]]:
        """Возвращает top_n ближайших соседей по косинусу: [(id, score), ...]."""
        query = np.asarray(query, dtype=np.float32).ravel()
        candidates = self._get_candidates(query)

        if not candidates:
            return []

        cand_matrix = np.array([self._vectors[i] for i in candidates])  # (C, dim)
        # Косинусное сходство
        q_norm = query / (np.linalg.norm(query) + 1e-12)
        c_norms = cand_matrix / (np.linalg.norm(cand_matrix, axis=1, keepdims=True) + 1e-12)
        sims = c_norms @ q_norm

        order = np.argsort(sims)[::-1][:top_n]
        return [(candidates[i], float(sims[i])) for i in order]

    def brute_force(self, query: np.ndarray, top_n: int = 5) -> list[tuple[int, float]]:
        """Полный перебор — для сравнения точности и скорости."""
        query = np.asarray(query, dtype=np.float32).ravel()
        all_matrix = np.array(self._vectors)
        q_norm = query / (np.linalg.norm(query) + 1e-12)
        v_norms = all_matrix / (np.linalg.norm(all_matrix, axis=1, keepdims=True) + 1e-12)
        sims = v_norms @ q_norm
        order = np.argsort(sims)[::-1][:top_n]
        return [(int(i), float(sims[i])) for i in order]

    @property
    def n_vectors(self) -> int:
        return len(self._vectors)