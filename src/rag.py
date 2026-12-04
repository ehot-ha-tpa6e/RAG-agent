"""RAG-ассистент: retrieval через LSH + генерация через Qwen2.

Загружает готовые артефакты (embeddings, chunks, index) из data/processed/
и модель Qwen2-1.5B-Instruct (transformers, CPU).
"""
from __future__ import annotations

import pickle
import time
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from src.embedder import E5Embedder


LLM_NAME = "Qwen/Qwen2-1.5B-Instruct"
LLM_NAME_SMALL = "Qwen/Qwen2-0.5B-Instruct"

SYSTEM_PROMPT = """Ты — кулинарный ассистент. Твоя задача — помогать пользователю с рецептами.

Правила:
1. Отвечай ТОЛЬКО на основе предоставленного контекста.
2. Если в контексте нет ответа — честно скажи: "В базе рецептов нет подходящего ответа".
3. Не придумывай ингредиенты, шаги, время готовки — используй только то, что в контексте.
4. Если пользователь спрашивает рецепт — кратко опиши его: основные ингредиенты и шаги.
5. Отвечай по-русски, дружелюбно и по делу."""

def _dedupe_lines(text: str) -> str:
    """Убирает повторяющиеся подряд строки в ответе."""
    lines = text.split("\n")
    result = []
    seen_recent = []
    for line in lines:
        stripped = line.strip()
        if not stripped:
            result.append(line)
            continue
        # Если такая же строка уже была в последних 5 — пропускаем
        if stripped in seen_recent[-5:]:
            continue
        result.append(line)
        seen_recent.append(stripped)
        if len(seen_recent) > 10:
            seen_recent.pop(0)
    return "\n".join(result)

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
                raise FileNotFoundError(f"Нет артефакта {p}. Запустите notebooks/04_build_index.py")

        print(f"[RAG] Загрузка чанков и индекса...")
        with open(artifacts_dir / "chunks.pkl", "rb") as f:
            self.chunks = pickle.load(f)
        with open(artifacts_dir / "index.pkl", "rb") as f:
            self.index = pickle.load(f)
        print(f"[RAG] Чанков: {len(self.chunks)}, векторов: {self.index.n_vectors}")

        print(f"[RAG] Загрузка embedder...")
        self.embedder = E5Embedder()

        self.llm = None
        self.tokenizer = None
        if load_llm:
            self._load_llm(model_name, dtype)

    def _load_llm(self, model_name: str, dtype: torch.dtype) -> None:
        # Оптимизация под CPU: используем все физические ядра
        n_threads = max(1, torch.get_num_threads())
        torch.set_num_threads(n_threads)
        print(f"[RAG] torch threads: {n_threads}")
        print(f"[RAG] Загрузка LLM {model_name} (dtype={dtype})...")
        print(f"      Это займёт 1-3 минуты и {self._estimate_ram(dtype)} RAM")
        t0 = time.perf_counter()
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.llm = AutoModelForCausalLM.from_pretrained(
            model_name,
            torch_dtype=dtype,
            low_cpu_mem_usage=True,
        )
        self.llm.eval()
        print(f"[RAG] LLM готова за {time.perf_counter()-t0:.1f} сек")

    @staticmethod
    def _estimate_ram(dtype: torch.dtype) -> str:
        if dtype == torch.float32:
            return "~7-8 GB"
        if dtype == torch.bfloat16 or dtype == torch.float16:
            return "~3-4 GB"
        return "неизвестно"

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
        parts = []
        for i, r in enumerate(retrieved, 1):
            parts.append(f"[Рецепт {i}] {r['recipe_name']}\n{r['text']}")
        context = "\n\n".join(parts)

        user_msg = f"""Контекст (найденные рецепты):

{context}

Вопрос: {query}

Ответь на вопрос, используя ТОЛЬКО информацию из контекста выше."""
        return [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_msg},
        ]

    def generate(
        self,
        query: str,
        top_k: int = 3,
        use_rag: bool = True,
        max_new_tokens: int = 500,
        temperature: float = 0.3,
        top_p: float = 0.9,
    ) -> dict:
        t0 = time.perf_counter()

        if use_rag:
            retrieved = self.retrieve(query, top_k=top_k)
            messages = self._build_messages(query, retrieved)
        else:
            retrieved = []
            messages = [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": query},
            ]
        t_retrieve = time.perf_counter() - t0

        if self.llm is None:
            return {"query": query, "answer": "[LLM не загружена]", "retrieved": retrieved}

        t0 = time.perf_counter()
        prompt = self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        inputs = self.tokenizer(prompt, return_tensors="pt")
        with torch.no_grad():
            output_ids = self.llm.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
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