"""CLI для RAG-ассистента.

Примеры:
    python chat.py --demo                # 5 тестовых запросов (с RAG)
    python chat.py --compare             # один вопрос: с RAG и без
    python chat.py --no-llm --demo       # только retrieval, без LLM
    python chat.py                       # интерактивный режим

Опции:
    --dtype {fp32,bf16}   точность модели (bf16 экономит RAM)
    --max-tokens N        макс. токенов в ответе (по умолчанию 500)
    --top-k N             сколько чанков подавать в контекст (по умолчанию 3)
    --small               Qwen2-0.5B вместо 1.5B
"""
import argparse
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

from src.rag import RAGAssistant, LLM_NAME, LLM_NAME_SMALL


DEMO_QUERIES = [
    "Как приготовить борщ?",
    "Что можно сделать из курицы и ананаса?",
    "Дай рецепт пасты карбонара",
    "Рецепт шоколадного десерта",
    "Какой суп сварить из грибов?",
]


def print_result(result: dict, show_sources: bool = True) -> None:
    print(f"\n{'='*70}")
    print(f"Вопрос: {result['query']}")
    if result.get("use_rag") is not None:
        print(f"Режим: {'RAG' if result['use_rag'] else 'без RAG'}")
    print(f"{'='*70}")

    if show_sources and result.get("retrieved"):
        print(f"\nНайдено (retrieval {result.get('t_retrieve_sec', 0)*1000:.0f} ms):")
        for i, r in enumerate(result["retrieved"], 1):
            print(f"  [{i}] score={r['score']:.3f}  {r['recipe_name']}")

    print(f"\nОтвет ({result.get('t_generate_sec', 0):.1f} сек):")
    print(result["answer"])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--demo", action="store_true")
    parser.add_argument("--compare", action="store_true")
    parser.add_argument("--no-llm", action="store_true", help="только retrieval, без LLM")
    parser.add_argument("--small", action="store_true", help="Qwen2-0.5B вместо 1.5B")
    parser.add_argument("--dtype", choices=["fp32", "bf16"], default="fp32")
    parser.add_argument("--top-k", type=int, default=3)
    parser.add_argument("--max-tokens", type=int, default=500,
                        help="макс. токенов в ответе")
    args = parser.parse_args()

    dtype = torch.bfloat16 if args.dtype == "bf16" else torch.float32
    model_name = LLM_NAME_SMALL if args.small else LLM_NAME

    assistant = RAGAssistant(
        model_name=model_name,
        dtype=dtype,
        load_llm=not args.no_llm,
    )

    if args.demo:
        for q in DEMO_QUERIES:
            r = assistant.generate(
                q,
                top_k=args.top_k,
                use_rag=True,
                max_new_tokens=args.max_tokens,
            )
            print_result(r)
        return

    if args.compare:
        q = input("Вопрос: ").strip()
        if not q:
            return
        print("\n### С RAG ###")
        print_result(assistant.generate(
            q,
            top_k=args.top_k,
            use_rag=True,
            max_new_tokens=args.max_tokens,
        ))
        print("\n### Без RAG ###")
        print_result(assistant.generate(
            q,
            use_rag=False,
            max_new_tokens=args.max_tokens,
        ), show_sources=False)
        return

    print("Интерактивный режим. Пустая строка или Ctrl+C — выход.\n")
    while True:
        try:
            q = input("Вопрос: ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not q:
            break
        print_result(assistant.generate(
            q,
            top_k=args.top_k,
            use_rag=True,
            max_new_tokens=args.max_tokens,
        ))


if __name__ == "__main__":
    main()