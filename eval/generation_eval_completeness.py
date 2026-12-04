"""BertScore completeness для RAG vs Baseline.

Сравнивает сгенерированный ответ с эталонным рецептом (combined-текст
правильного рецепта из golden set) через BertScore F1.

Запуск: python eval/generation_eval_completeness.py
Результат: eval/completeness_report.json + таблица в консоли
"""
import json
import sys
import time
from pathlib import Path

import pandas as pd
import torch
from bert_score import score as bert_score

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.rag import RAGAssistant

ROOT = Path(__file__).resolve().parent.parent
EVAL_DIR = ROOT / "eval"
GOLDEN_PATH = EVAL_DIR / "golden_retrieval.jsonl"
RECIPES_PATH = ROOT / "data" / "processed" / "recipes_clean.csv"
REPORT_PATH = EVAL_DIR / "completeness_report.json"

MAX_QUERIES = 10
MAX_NEW_TOKENS = 250
TOP_K = 3
BERTSCORE_LANG = "ru"


def load_golden(n: int) -> list[dict]:
    items = []
    with open(GOLDEN_PATH, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                items.append(json.loads(line))
    return items[:n]


def main() -> None:
    print("Загрузка golden (первые %d)..." % MAX_QUERIES)
    golden = load_golden(MAX_QUERIES)
    print(f"  пар: {len(golden)}")

    print("Загрузка recipes_clean.csv...")
    df = pd.read_csv(RECIPES_PATH)
    print(f"  рецептов: {len(df)}")

    print("Загрузка RAGAssistant (bf16, CPU)...")
    assistant = RAGAssistant(dtype=torch.bfloat16, load_llm=True)

    results = []
    for i, item in enumerate(golden, 1):
        q = item["query"]
        ref_id = item["relevant_recipe_ids"][0]
        reference = str(df.iloc[ref_id]["combined"])
        print(f"\n[{i}/{len(golden)}] {q}")
        print(f"  reference id: {ref_id}, len: {len(reference.split())} words")

        # RAG
        t0 = time.perf_counter()
        rag_out = assistant.generate(q, top_k=TOP_K, use_rag=True,
                                     max_new_tokens=MAX_NEW_TOKENS)
        t_rag = time.perf_counter() - t0
        rag_ans = rag_out["answer"]

        # Baseline
        t0 = time.perf_counter()
        base_out = assistant.generate(q, use_rag=False,
                                      max_new_tokens=MAX_NEW_TOKENS)
        t_base = time.perf_counter() - t0
        base_ans = base_out["answer"]

        # BertScore
        print("  Считаем BertScore...")
        P_r, R_r, F1_r = bert_score([rag_ans], [reference], lang=BERTSCORE_LANG,
                                     verbose=False, device="cpu")
        P_b, R_b, F1_b = bert_score([base_ans], [reference], lang=BERTSCORE_LANG,
                                     verbose=False, device="cpu")
        rag_f1 = float(F1_r[0])
        base_f1 = float(F1_b[0])

        # Помечаем no-answer
        no_answer_rag = "нет подходящего" in rag_ans.lower() or "нет ответа" in rag_ans.lower()
        no_answer_base = "нет подходящего" in base_ans.lower() or "нет ответа" in base_ans.lower()

        print(f"  RAG: F1={rag_f1:.3f}{' [no-answer]' if no_answer_rag else ''}, {t_rag:.1f}s")
        print(f"  Baseline: F1={base_f1:.3f}{' [no-answer]' if no_answer_base else ''}, {t_base:.1f}s")

        results.append({
            "query": q,
            "query_kind": item.get("query_kind", ""),
            "reference_id": int(ref_id),
            "reference_name": item["relevant_recipe_names"][0],
            "rag": {
                "answer": rag_ans,
                "bertscore_f1": rag_f1,
                "bertscore_precision": float(P_r[0]),
                "bertscore_recall": float(R_r[0]),
                "no_answer": no_answer_rag,
                "latency_sec": t_rag,
            },
            "baseline": {
                "answer": base_ans,
                "bertscore_f1": base_f1,
                "bertscore_precision": float(P_b[0]),
                "bertscore_recall": float(R_b[0]),
                "no_answer": no_answer_base,
                "latency_sec": t_base,
            },
        })

    # Агрегация
    print("\n" + "=" * 70)
    print(f"{'Метрика':<30} {'RAG':>15} {'Baseline':>15} {'Delta':>10}")
    print("-" * 70)

    rag_f1 = sum(r["rag"]["bertscore_f1"] for r in results) / len(results)
    base_f1 = sum(r["baseline"]["bertscore_f1"] for r in results) / len(results)
    print(f"{'Completeness (BertScore F1)':<30} {rag_f1:>15.3f} {base_f1:>15.3f} "
          f"{rag_f1 - base_f1:>+10.3f}")

    rag_answerable = [r for r in results if not r["rag"]["no_answer"]]
    base_answerable = [r for r in results if not r["baseline"]["no_answer"]]
    if rag_answerable:
        rag_f1_ans = sum(r["rag"]["bertscore_f1"] for r in rag_answerable) / len(rag_answerable)
        print(f"{'  (RAG answerable only)':<30} {rag_f1_ans:>15.3f} "
              f"{'':>15} {'':>10}  n={len(rag_answerable)}/{len(results)}")
    if base_answerable:
        base_f1_ans = sum(r["baseline"]["bertscore_f1"] for r in base_answerable) / len(base_answerable)
        print(f"{'  (Baseline answerable only)':<30} {'':>15} {base_f1_ans:>15.3f} "
              f"{'':>10}  n={len(base_answerable)}/{len(results)}")

    n_no_rag = sum(1 for r in results if r["rag"]["no_answer"])
    n_no_base = sum(1 for r in results if r["baseline"]["no_answer"])
    print("-" * 70)
    print(f"{'No-answer rate':<30} {n_no_rag:>14}/{len(results)} "
          f"{n_no_base:>14}/{len(results)}")
    print("=" * 70)

    report = {
        "n_queries": len(results),
        "bertscore_lang": BERTSCORE_LANG,
        "max_new_tokens": MAX_NEW_TOKENS,
        "aggregate": {
            "rag_bertscore_f1": rag_f1,
            "baseline_bertscore_f1": base_f1,
            "rag_no_answer_rate": n_no_rag / len(results),
            "baseline_no_answer_rate": n_no_base / len(results),
        },
        "per_query": results,
    }
    with open(REPORT_PATH, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print(f"\nOK Отчёт сохранён: {REPORT_PATH}")


if __name__ == "__main__":
    main()