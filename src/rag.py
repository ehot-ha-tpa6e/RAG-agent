"""RAG-ассистент: retrieval через LSH + генерация через Qwen2.

Загружает готовые артефакты (embeddings, chunks, index) из data/processed/
и модель Qwen2-1.5B-Instruct (transformers, CPU).
"""
from __future__ import annotations

import pickle
import re
import time
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from src.embedder import E5Embedder


LLM_NAME = "Qwen/Qwen2-1.5B-Instruct"
LLM_NAME_SMALL = "Qwen/Qwen2-0.5B-Instruct"

SYSTEM_PROMPT = """Ты — русскоязычный кулинарный ассистент. Отвечай ТОЛЬКО на русском языке.

Пример правильного ответа:
Вопрос: Как испечь блины?
Ответ: Возьмите 500 мл молока, 2 яйца, 200 г муки, 1 ст.л. сахара и щепотку соли. Взбейте яйца с сахаром и солью, добавьте молоко и муку, перемешайте до однородности. Разогрейте сковороду с маслом, налейте тесто тонким слоем и обжарьте с двух сторон до золотистого цвета.

Правила:
1. Отвечай ИСКЛЮЧИТЕЛЬНО на русском языке.
2. Если контекст предоставлен — опирайся ТОЛЬКО на него, не придумывай факты.
3. Если в контексте нет ответа — скажи: "В базе рецептов нет подходящего ответа".
4. Будь кратким и по делу: ингредиенты + шаги.
5. Не начинай ответ с фраз вроде "Вот рецепт..." — сразу переходи к делу."""


def _dedupe_lines(text: str) -> str:
    """Убирает точные дубли строк (игнорируя нумерацию в начале)."""
    lines = text.split("\n")
    result = []
    seen_recent = []
    for line in lines:
        stripped = line.strip()
        if not stripped:
            result.append(line)
            continue
        normalized = re.sub(r"^\s*(?:\d+[\.\)]\s*|[-•]\s*)", "", stripped).lower()
        if not normalized:
            result.append(line)
            continue
        if normalized in seen_recent[-5:]:
            continue
        result.append(line)
        seen_recent.append(normalized)
        if len(seen_recent) > 10:
            seen_recent.pop(0)
    return "\n".join(result)

def _clean_chunk(text: str, max_chars: int = 600) -> str:
    """Чистит чанк от артефактов парсинга и обрезает до max_chars."""
    text = text[:max_chars]
    fixes = {
        r"\bрупной\b": "крупной",
        r"\bптшить\b": "тушить",
    }
    for pattern, repl in fixes.items():
        text = re.sub(pattern, repl, text, flags=re.IGNORECASE)
    text = re.sub(r"\s+", " ", text)
    return text.strip()

class RAGAssistant:
    def __init__(
        self,
        artifacts_dir: str | Path = "data/processed",
        model_name: str = LLM_NAME,
        dtype: torch.dtype = torch.float32,
        load_llm: bool = True,
    ) -> None:
        artifacts_dir = Path(artifacts_dir)
        for name in ("chunks.pkl", "index.pkl"):
            p = artifacts_dir / name
            if not p.exists():
                raise FileNotFoundError(
                    f"Нет артефакта {p}. Запустите notebooks/04_build_index.py"
                )

        print("[RAG] Загрузка чанков и индекса...")
        with open(artifacts_dir / "chunks.pkl", "rb") as f:
            self.chunks = pickle.load(f)
        with open(artifacts_dir / "index.pkl", "rb") as f:
            self.index = pickle.load(f)
        print(f"[RAG] Чанков: {len(self.chunks)}, векторов: {self.index.n_vectors}")

        print("[RAG] Загрузка embedder...")
        self.embedder = E5Embedder()

        self.llm = None
        self.tokenizer = None
        if load_llm:
            self._load_llm(model_name, dtype)

    def _load_llm(self, model_name: str, dtype: torch.dtype) -> None:
        n_threads = max(1, torch.get_num_threads())
        torch.set_num_threads(n_threads)
        print(f"[RAG] torch threads: {n_threads}")
        print(f"[RAG] Загрузка LLM {model_name} (dtype={dtype})...")
        t0 = time.perf_counter()
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.llm = AutoModelForCausalLM.from_pretrained(
            model_name,
            torch_dtype=dtype,
            low_cpu_mem_usage=True,
        )
        self.llm.eval()
        print(f"[RAG] LLM готова за {time.perf_counter()-t0:.1f} сек")

    def retrieve(self, query: str, top_k: int = 3) -> list[dict]:
        q_emb = self.embedder.encode_queries(query)[0]
        results = self.index.search(q_emb, top_n=top_k)
        return [
            {
                "chunk_id": cid,
                "score": float(score),
                "recipe_id": self.chunks[cid]["recipe_id"],
                "recipe_name": self.chunks[cid]["recipe_name"],
                "text": self.chunks[cid]["chunk"],
            }
            for cid, score in results
        ]

    def _build_messages(self, query: str, retrieved: list[dict]) -> list[dict]:
        if retrieved:
            parts = []
            for i, r in enumerate(retrieved, 1):
                parts.append(f"--- {r['recipe_name']} ---\n{_clean_chunk(r['text'])}")
            context = "\n\n".join(parts)
            user_msg = (
                "На русском языке ответь на вопрос, используя ТОЛЬКО контекст.\n"
                "Выбери ОДИН наиболее подходящий рецепт из контекста и следуй "
                "ЕГО шагам. Не смешивай разные рецепты.\n"
                "Не используй временные метки (\"5 минут\", \"10 минут\") "
                "в начале пунктов.\n\n"
                f"Контекст:\n{context}\n\n"
                f"Вопрос: {query}\n\n"
                "Ответ:"
            )
        else:
            user_msg = (
                "На русском языке ответь на кулинарный вопрос.\n\n"
                f"Вопрос: {query}\n\n"
                "Ответ:"
            )
        return [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_msg},
        ]

    def generate(
        self,
        query: str,
        top_k: int = 3,
        use_rag: bool = True,
        max_new_tokens: int = 250,
        temperature: float = 0.3,
        top_p: float = 0.9,
    ) -> dict:
        t0 = time.perf_counter()

        if use_rag:
            retrieved = self.retrieve(query, top_k=top_k)
            messages = self._build_messages(query, retrieved)
        else:
            retrieved = []
            messages = self._build_messages(query, retrieved)
        t_retrieve = time.perf_counter() - t0

        if self.llm is None:
            return {
                "query": query,
                "answer": "[LLM не загружена]",
                "retrieved": retrieved,
                "use_rag": use_rag,
                "t_retrieve_sec": t_retrieve,
                "t_generate_sec": 0.0,
            }

        t0 = time.perf_counter()
        prompt = self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        inputs = self.tokenizer(prompt, return_tensors="pt")
        with torch.no_grad():
            output_ids = self.llm.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=True,
                temperature=temperature,
                top_p=top_p,
                pad_token_id=self.tokenizer.eos_token_id,
            )
        t_generate = time.perf_counter() - t0

        new_tokens = output_ids[0][inputs["input_ids"].shape[1]:]
        answer = self.tokenizer.decode(new_tokens, skip_special_tokens=True)
        answer = _dedupe_lines(answer)

        return {
            "query": query,
            "answer": answer.strip(),
            "retrieved": retrieved,
            "use_rag": use_rag,
            "t_retrieve_sec": t_retrieve,
            "t_generate_sec": t_generate,
        }