"""Метрики генерации через NLI.

Faithfulness = доля claims в ответе, для которых хотя бы один
из retrieved-чанков даёт NLI-entailment.

Запуск: python eval/generation_eval_nli.py
Результат: eval/generation_report.json + таблица в консоли
"""
import json
import re
import sys
import time
from pathlib import Path

import torch
from transformers import pipeline

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.rag import RAGAssistant

ROOT = Path(__file__).resolve().parent.parent
EVAL_DIR = ROOT / "eval"
GOLDEN_PATH = EVAL_DIR / "golden_retrieval.jsonl"
REPORT_PATH = EVAL_DIR / "generation_report.json"

NLI_MODEL = "MoritzLaurer/multilingual-MiniLMv2-L6-mnli-xnli"
ENTAILMENT_THRESHOLD = 0.5
MAX_QUERIES = 10
MAX_NEW_TOKENS = 250
TOP_K = 3


def load_golden(n: int) -> list[dict]:
    items = []
    with open(GOLDEN_PATH, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                items.append(json.loads(line))
    return items[:n]


def split_claims(text: str) -> list[str]:
    """Разбивает ответ на claim'ы (предложения длиной >= 4 слов)."""
    text = text.strip()
    if not text:
        return []
    sentences = re.split(r"(?<=[.!?])\s+|\n+", text)
    claims = []
    for s in sentences:
        s = s.strip()
        if len(s.split()) >= 4:
            claims.append(s)
    return claims


def entailment_score(nli_pipe, premise: str, hypothesis: str) -> float:
    """Возвращает score класса entailment для пары (premise, hypothesis)."""
    if not premise.strip() or not hypothesis.strip():
        return 0.0
    results = nli_pipe({"text": premise, "text_pair": hypothesis}, top_k=None)
    for r in results:
        lbl = r["label"].lower()
        if "entail" in lbl:
            return float(r["score"])
    return 0.0


def faithfulness(nli_pipe, answer: str, contexts: list[str]) -> dict:
    """Считает faithfulness: доля claims, подтверждённых хотя бы одним контекстом."""
    claims = split_claims(answer)
    if not claims:
        return {"faithfulness": 0.0, "n_claims": 0, "supported": 0, "claims": []}

    supported = 0
    claim_details = []
    for claim in claims:
        best = 0.0
        for ctx in contexts:
            s = entailment_score(nli_pipe, ctx, claim)
            if s > best:
                best = s
                if best >= ENTAILMENT_THRESHOLD:
                    break
        is_sup = best >= ENTAILMENT_THRESHOLD
        supported += int(is_sup)
        claim_details.append({
            "claim": claim,
            "max_entailment": best,
            "supported": is_sup,
        })
    return {
        "faithfulness": supported / len(claims),
        "n_claims": len(claims),
        "supported": supported,
        "claims": claim_details,
    }


def main() -> None:
    print("Загрузка golden (первые %d)..." % MAX_QUERIES)
    golden = load_golden(MAX_QUERIES)
    print(f"  пар: {len(golden)}")

    print("Загрузка NLI-модели...")
    nli_pipe = pipeline(
        "text-classification",
        model=NLI_MODEL,
        device=-1,
    )
    print(f"  модель: {NLI_MODEL}")

    print("Загрузка RAGAssistant (bf16, CPU)...")
    assistant = RAGAssistant(dtype=torch.bfloat16, load_llm=True)

    results = []
    for i, item in enumerate(golden, 1):
        q = item["query"]
        print(f"\n[{i}/{len(golden)}] {q}")

        # с RAG
        t0 = time.perf_counter()
        rag_out = assistant.generate(q, top_k=TOP_K, use_rag=True,
                                     max_new_tokens=MAX_NEW_TOKENS)
        t_rag = time.perf_counter() - t0
        rag_contexts = [r["text"] for r in rag_out["retrieved"]]
        rag_f = faithfulness(nli_pipe, rag_out["answer"], rag_contexts)
        print(f"  RAG: {t_rag:.1f}s, faithfulness={rag_f['faithfulness']:.3f} "
              f"({rag_f['supported']}/{rag_f['n_claims']})")

        # без RAG
        t0 = time.perf_counter()
        base_out = assistant.generate(q, use_rag=False,
                                      max_new_tokens=MAX_NEW_TOKENS)
        t_base = time.perf_counter() - t0
        base_f = faithfulness(nli_pipe, base_out["answer"], rag_contexts)
        print(f"  Baseline: {t_base:.1f}s, faithfulness={base_f['faithfulness']:.3f} "
              f"({base_f['supported']}/{base_f['n_claims']})")

        results.append({
            "query": q,
            "query_kind": item.get("query_kind", ""),
            "rag": {
                "answer": rag_out["answer"],
                "faithfulness": rag_f["faithfulness"],
                "n_claims": rag_f["n_claims"],
                "supported": rag_f["supported"],
                "latency_sec": t_rag,
                "claims": rag_f["claims"],
            },
            "baseline": {
                "answer": base_out["answer"],
                "faithfulness": base_f["faithfulness"],
                "n_claims": base_f["n_claims"],
                "supported": base_f["supported"],
                "latency_sec": t_base,
                "claims": base_f["claims"],
            },
        })

    print("\n" + "=" * 70)
    print(f"{'Метрика':<25} {'RAG':>15} {'Baseline':>15} {'Delta':>10}")
    print("-" * 70)
    rag_faith = sum(r["rag"]["faithfulness"] for r in results) / len(results)
    base_faith = sum(r["baseline"]["faithfulness"] for r in results) / len(results)
    rag_lat = sum(r["rag"]["latency_sec"] for r in results) / len(results)
    base_lat = sum(r["baseline"]["latency_sec"] for r in results) / len(results)
    print(f"{'Faithfulness (NLI)':<25} {rag_faith:>15.3f} {base_faith:>15.3f} "
          f"{rag_faith - base_faith:>+10.3f}")
    print(f"{'Avg latency (sec)':<25} {rag_lat:>15.1f} {base_lat:>15.1f} "
          f"{rag_lat - base_lat:>+10.1f}")
    print("=" * 70)

    report = {
        "n_queries": len(results),
        "nli_model": NLI_MODEL,
        "entailment_threshold": ENTAILMENT_THRESHOLD,
        "max_new_tokens": MAX_NEW_TOKENS,
        "aggregate": {
            "rag_faithfulness": rag_faith,
            "baseline_faithfulness": base_faith,
            "rag_latency_sec": rag_lat,
            "baseline_latency_sec": base_lat,
        },
        "per_query": results,
    }
    with open(REPORT_PATH, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print(f"\nOK Отчёт сохранён: {REPORT_PATH}")


if __name__ == "__main__":
    main()