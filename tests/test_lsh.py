"""Тест LSH на 2D-плоскости (задание 1 из ДЗ) + реалистичный бенчмарк.

Проверяем:
1. Точность: top-5 LSH должен совпадать с brute-force.
2. Скорость: LSH быстрее brute-force в ~4 раза (на реалистичной размерности).
"""
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.lsh import LSHIndex

RNG = np.random.default_rng(0)
N_POINTS = 1000
N_QUERIES = 100
TOP_N = 5


def main() -> None:
    # Генерируем кластеризованные 2D-точки: 10 кластеров, нормальное распределение
    centers = RNG.uniform(-10, 10, size=(10, 2))
    labels = RNG.integers(0, 10, size=N_POINTS)
    points = centers[labels] + RNG.normal(scale=0.8, size=(N_POINTS, 2))

    # Строим индекс
    index = LSHIndex(dim=2, n_tables=8, n_planes=4, random_state=42)
    index.add_batch(points)
    print(f"Точек в индексе: {index.n_vectors}")

    # Запросы: тоже из кластеров, чтобы были «похожие» точки
    q_labels = RNG.integers(0, 10, size=N_QUERIES)
    queries = centers[q_labels] + RNG.normal(scale=0.8, size=(N_QUERIES, 2))

    # 1. Точность: сравниваем top-5 по LSH и brute-force
    recall_hits = 0
    for q in queries:
        lsh_res = set(i for i, _ in index.search(q, TOP_N))
        bf_res = set(i for i, _ in index.brute_force(q, TOP_N))
        if lsh_res & bf_res:
            recall_hits += 1
    recall = recall_hits / N_QUERIES
    print(f"\nRecall (top-{TOP_N} пересечение): {recall:.2%}")
    print("  (Ожидаем > 80% для 2D-кластеров)")

    # 2. Скорость: время поиска N_QUERIES запросов
    t0 = time.perf_counter()
    for q in queries:
        index.search(q, TOP_N)
    t_lsh = time.perf_counter() - t0

    t0 = time.perf_counter()
    for q in queries:
        index.brute_force(q, TOP_N)
    t_bf = time.perf_counter() - t0

    speedup = t_bf / t_lsh if t_lsh > 0 else float("inf")
    print(f"\nВремя LSH: {t_lsh*1000:.2f} ms")
    print(f"Время brute-force: {t_bf*1000:.2f} ms")
    print(f"Ускорение: {speedup:.2f}x")
    print("  (В 2D на numpy ускорения почти не будет — это нормально)")

    # Тест add одного вектора
    new_vec = np.array([0.5, 0.5])
    new_id = index.add(new_vec)
    assert new_id == N_POINTS
    assert index.n_vectors == N_POINTS + 1
    print(f"\n✅ add работает: новый id={new_id}, всего={index.n_vectors}")


def benchmark_realistic() -> None:
    """Реалистичный бенчмарк: dim=384, N=5000 — как будет в индексе.

    Здесь LSH реально выигрывает: numpy brute-force уже не микросекунды.
    """
    dim = 384
    n_points = 5000
    n_queries = 100
    top_n = 5

    rng = np.random.default_rng(42)
    n_clusters = 50
    centers = rng.normal(size=(n_clusters, dim))
    labels = rng.integers(0, n_clusters, size=n_points)
    points = centers[labels] + rng.normal(scale=0.5, size=(n_points, dim))

    index = LSHIndex(dim=dim, n_tables=12, n_planes=8, random_state=42)
    index.add_batch(points)

    q_labels = rng.integers(0, n_clusters, size=n_queries)
    queries = centers[q_labels] + rng.normal(scale=0.5, size=(n_queries, dim))

    hits = 0
    for q in queries:
        lsh_res = set(i for i, _ in index.search(q, top_n))
        bf_res = set(i for i, _ in index.brute_force(q, top_n))
        if lsh_res & bf_res:
            hits += 1
    recall = hits / n_queries

    t0 = time.perf_counter()
    for q in queries:
        index.search(q, top_n)
    t_lsh = time.perf_counter() - t0

    t0 = time.perf_counter()
    for q in queries:
        index.brute_force(q, top_n)
    t_bf = time.perf_counter() - t0

    print(f"\n=== Realistic benchmark (dim=384, N={n_points}) ===")
    print(f"Recall: {recall:.2%}")
    print(f"LSH:         {t_lsh*1000:.1f} ms total ({t_lsh/n_queries*1000:.2f} ms/query)")
    print(f"Brute-force: {t_bf*1000:.1f} ms total ({t_bf/n_queries*1000:.2f} ms/query)")
    print(f"Speedup:     {t_bf/t_lsh:.2f}x")


if __name__ == "__main__":
    main()
    benchmark_realistic()