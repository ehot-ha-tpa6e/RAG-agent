"""CLI для LangGraph-агента.

Примеры:
    python chat_agent.py --demo          # 5 тестовых запросов (recipe/calc/mixed)
    python chat_agent.py --compare       # RAG-only vs Agent на одном запросе
    python chat_agent.py                 # интерактив
"""
import argparse
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

from src.agent import run_agent
from src.rag import RAGAssistant, LLM_NAME


DEMO_QUERIES = [
    ("recipe",     "Как приготовить борщ?"),
    ("calculator", "Сколько будет 500 умножить на 2?"),
    ("mixed",      "Найди рецепт борща и пересчитай на 8 порций вместо 4"),
    ("recipe",     "Что можно сделать из курицы и ананаса?"),
    ("calculator", "Пересчитай 3.5 * 1.5 + 2"),
]


def print_agent_result(result: dict) -> None:
    print(f"\n{'='*70}")
    print(f"Вопрос: {result['query']}")
    print(f"Route: {result['route']}  |  Tools: {', '.join(result['tools_used']) or '—'}")
    print(f"{'='*70}")
    if result.get("rag_sources"):
        print("Источники:")
        for s in result["rag_sources"]:
            print(f"  · {s['name']} (score={s['score']})")
    print(f"\nОтвет:\n{result['answer']}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--demo", action="store_true")
    parser.add_argument("--compare", action="store_true")
    args = parser.parse_args()

    if args.demo:
        for kind, q in DEMO_QUERIES:
            print(f"\n>>> Ожидаемый тип: {kind}")
            t0 = time.perf_counter()
            result = run_agent(q)
            print(f"  (заняло {time.perf_counter()-t0:.1f} сек)")
            print_agent_result(result)
        return

    if args.compare:
        q = input("Вопрос: ").strip()
        if not q:
            return
        print("\n### RAG-only ###")
        assistant = RAGAssistant(dtype=torch.bfloat16, load_llm=True)
        r = assistant.generate(q, top_k=3, use_rag=True, max_new_tokens=400)
        print(f"Ответ:\n{r['answer']}")
        print(f"\n### Agent ###")
        print_agent_result(run_agent(q))
        return

    print("Интерактив. Пустая строка — выход.\n")
    while True:
        try:
            q = input("Вопрос: ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not q:
            break
        print_agent_result(run_agent(q))


if __name__ == "__main__":
    main()