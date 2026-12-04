"""Метрики retrieval: Recall@k, MRR, nDCG@k для LSH vs brute-force.

Запуск: python eval/retrieval_eval.py
Результат: eval/retrieval_report.json + таблица в консоли
"""
import json
import pickle
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.embedder import E5Embedder

ROOT = Path(__file__).resolve().parent.parent
EVAL_DIR = ROOT / "eval"
GOLDEN_PATH = EVAL_DIR / "golden_retrieval.jsonl"
ARTIFACTS_DIR = ROOT / "data" / "processed"
REPORT_PATH = EVAL_DIR / "retrieval_report.json"

SEARCH_K = 100  # сколько чанков тянем из индекса (до агрегации по рецептам)


def load_golden() -> list[dict]:
    items = []
    with open(GOLDEN_PATH, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                items.append(json.loads(line))
    return items


def aggregate_by_recipe(chunks: list[dict], results: list[tuple[int, float]]) -> list[tuple[int, float]]:
    """Схлопывает результаты на уровне чанков в результаты на уровне рецептов.

    Для одного рецепта берётся максимальный score среди его чанков.
    Возвращает отсортированный по score список (recipe_id, score).
    """
    best: dict[int, float] = {}
    for chunk_id, score in results:
        rid = chunks[chunk_id]["recipe_id"]
        if rid not in best or score > best[rid]:
            best[rid] = score
    return sorted(best.items(), key=lambda x: -x[1])


def recall_at_k(ranked: list[int], relevant: set[int], k: int) -> float:
    return 1.0 if any(rid in relevant for rid in ranked[:k]) else 0.0


def mrr(ranked: list[int], relevant: set[int]) -> float:
    for i, rid in enumerate(ranked, 1):
        if rid in relevant:
            return 1.0 / i
    return 0.0


def ndcg_at_k(ranked: list[int], relevant: set[int], k: int) -> float:
    dcg = 0.0
    for i, rid in enumerate(ranked[:k], 1):
        if rid in relevant:
            dcg += 1.0 / np.log2(i + 1)
    idcg = sum(1.0 / np.log2(i + 1) for i in range(1, min(len(relevant), k) + 1))
    return dcg / idcg if idcg > 0 else 0.0


def evaluate_search(
    name: str,
    chunks: list[dict],
    embedder: E5Embedder,
    golden: list[dict],
    search_fn,
) -> dict:
    print(f"\n--- {name} ---")
    per_query = []

    for item in golden:
        q_emb = embedder.encode_queries(item["query"])[0]
        relevant = set(item["relevant_recipe_ids"])

        t0 = time.perf_counter()
        raw = search_fn(q_emb)
        latency = time.perf_counter() - t0

        ranked = aggregate_by_recipe(chunks, raw)
        ranked_ids = [rid for rid, _ in ranked]

        per_query.append({
            "query": item["query"],
            "query_kind": item.get("query_kind", ""),
            "ranked_ids": ranked_ids,
            "relevant": list(relevant),
            "recall@1": recall_at_k(ranked_ids, relevant, 1),
            "recall@3": recall_at_k(ranked_ids, relevant, 3),
            "recall@5": recall_at_k(ranked_ids, relevant, 5),
            "recall@10": recall_at_k(ranked_ids, relevant, 10),
            "mrr": mrr(ranked_ids, relevant),
            "ndcg@3": ndcg_at_k(ranked_ids, relevant, 3),
            "ndcg@5": ndcg_at_k(ranked_ids, relevant, 5),
            "ndcg@10": ndcg_at_k(ranked_ids, relevant, 10),
            "latency_ms": latency * 1000,
        })

    result = {
        "name": name,
        "n_queries": len(per_query),
        "recall@1": float(np.mean([q["recall@1"] for q in per_query])),
        "recall@3": float(np.mean([q["recall@3"] for q in per_query])),
        "recall@5": float(np.mean([q["recall@5"] for q in per_query])),
        "recall@10": float(np.mean([q["recall@10"] for q in per_query])),
        "mrr": float(np.mean([q["mrr"] for q in per_query])),
        "ndcg@3": float(np.mean([q["ndcg@3"] for q in per_query])),
        "ndcg@5": float(np.mean([q["ndcg@5"] for q in per_query])),
        "ndcg@10": float(np.mean([q["ndcg@10"] for q in per_query])),
        "avg_latency_ms": float(np.mean([q["latency_ms"] for q in per_query])),
        "per_query": per_query,
    }

    print(f"  Recall@1:  {result['recall@1']:.3f}")
    print(f"  Recall@3:  {result['recall@3']:.3f}")
    print(f"  Recall@5:  {result['recall@5']:.3f}")
    print(f"  Recall@10: {result['recall@10']:.3f}")
    print(f"  MRR:       {result['mrr']:.3f}")
    print(f"  nDCG@3:    {result['ndcg@3']:.3f}")
    print(f"  nDCG@5:    {result['ndcg@5']:.3f}")
    print(f"  nDCG@10:   {result['ndcg@10']:.3f}")
    print(f"  Latency:   {result['avg_latency_ms']:.1f} ms/query")
    return result


def print_failures(result: dict, k: int = 5) -> None:
    """Показывает запросы, где правильный рецепт не попал в top-k."""
    fails = [pq for pq in result["per_query"] if pq[f"recall@{k}"] == 0.0]
    if not fails:
        print(f"\n✅ Все запросы попали в top-{k}!")
        return
    print(f"\n=== Ошибки Recall@{k} ({result['name']}): {len(fails)}/{result['n_queries']} ===")
    for pq in fails:
        print(f"\n  [{pq['query_kind']}] query: {pq['query']}")
        print(f"    relevant id: {pq['relevant']}")
        print(f"    top-3 retrieved ids: {pq['ranked_ids'][:3]}")


def main() -> None:
    print("Загрузка golden...")
    golden = load_golden()
    print(f"Пар: {len(golden)}")

    print("Загрузка chunks и index...")
    with open(ARTIFACTS_DIR / "chunks.pkl", "rb") as f:
        chunks = pickle.load(f)
    with open(ARTIFACTS_DIR / "index.pkl", "rb") as f:
        index = pickle.load(f)
    print(f"Чанков: {len(chunks)}, векторов: {index.n_vectors}")

    print("Загрузка E5-small...")
    embedder = E5Embedder()

    lsh_result = evaluate_search(
        "LSH",
        chunks,
        embedder,
        golden,
        search_fn=lambda q: index.search(q, top_n=SEARCH_K),
    )

    bf_result = evaluate_search(
        "Brute-force",
        chunks,
        embedder,
        golden,
        search_fn=lambda q: index.brute_force(q, top_n=SEARCH_K),
    )

    # Сводная таблица
    print("\n" + "=" * 70)
    print(f"{'Метрика':<15} {'LSH':>10} {'Brute-force':>15} {'Δ':>10}")
    print("-" * 70)
    for metric in ["recall@1", "recall@3", "recall@5", "recall@10",
                   "mrr", "ndcg@3", "ndcg@5", "ndcg@10"]:
        lsh_v = lsh_result[metric]
        bf_v = bf_result[metric]
        print(f"{metric:<15} {lsh_v:>10.3f} {bf_v:>15.3f} {lsh_v - bf_v:>+10.3f}")
    print("-" * 70)
    print(f"{'latency_ms':<15} {lsh_result['avg_latency_ms']:>10.1f} "
          f"{bf_result['avg_latency_ms']:>15.1f} "
          f"{lsh_result['avg_latency_ms'] - bf_result['avg_latency_ms']:>+10.1f}")
    print("=" * 70)

    print_failures(lsh_result, k=5)
    print_failures(bf_result, k=5)

    report = {
        "n_queries": len(golden),
        "search_k": SEARCH_K,
        "lsh": lsh_result,
        "brute_force": bf_result,
    }
    with open(REPORT_PATH, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print(f"\n✅ Отчёт сохранён: {REPORT_PATH}")


if __name__ == "__main__":
    main()