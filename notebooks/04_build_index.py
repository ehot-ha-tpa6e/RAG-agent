"""Построение LSH-индекса по рецептам.

Запуск: python notebooks/04_build_index.py

Шаги:
1. Читаем recipes_clean.csv
2. Чанкуем через src.chunker
3. Кодируем чанки через E5-small
4. Сохраняем embeddings.npy + chunks.pkl
5. Строим LSHIndex (L=16, k=8) и сохраняем index.pkl
6. Проверяем: сравнение LSH vs brute-force на нескольких запросах
"""
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.chunker import chunk_text
from src.embedder import E5Embedder
from src.lsh import LSHIndex

ROOT = Path(__file__).resolve().parent.parent
CSV_PATH = ROOT / "data" / "processed" / "recipes_clean.csv"
OUT_DIR = ROOT / "data" / "processed"
EMB_PATH = OUT_DIR / "embeddings.npy"
CHUNKS_PATH = OUT_DIR / "chunks.pkl"
INDEX_PATH = OUT_DIR / "index.pkl"

CHUNK_SIZE = 800
OVERLAP = 400
# Параметры LSH для реального индекса (N~18760, dim=384)
N_TABLES = 16
N_PLANES = 8

DEMO_QUERIES = [
    "рецепт борща с говядиной",
    "салат с курицей и ананасом",
    "как приготовить пасту карбонара",
    "десерт с шоколадом",
    "суп с грибами",
]


def build_chunks(df: pd.DataFrame) -> list[dict]:
    chunks: list[dict] = []
    for rid, row in df.iterrows():
        for ci, chunk in enumerate(chunk_text(row["combined"], CHUNK_SIZE, OVERLAP)):
            chunks.append({
                "recipe_id": int(rid),
                "chunk_idx": ci,
                "recipe_name": row["name"],
                "chunk": chunk,
            })
    return chunks


def main() -> None:
    t_start = time.perf_counter()

    # 1. Данные
    print("1. Загрузка recipes_clean.csv...")
    df = pd.read_csv(CSV_PATH)
    print(f"   Рецептов: {len(df)}")

    # 2. Чанки
    print("2. Разбиение на чанки...")
    chunks = build_chunks(df)
    print(f"   Чанков: {len(chunks)}")
    chunk_texts = [c["chunk"] for c in chunks]

    # 3. Эмбеддинги
    print("3. Загрузка E5-small и кодирование чанков...")
    print("   (Первый запуск скачает модель ~470 MB — подождите)")
    t0 = time.perf_counter()
    embedder = E5Embedder()
    embeddings = embedder.encode_passages(chunk_texts, batch_size=64)
    dt = time.perf_counter() - t0
    print(f"   Готово за {dt:.1f} сек, shape={embeddings.shape}")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    np.save(EMB_PATH, embeddings)
    print(f"   Сохранено: {EMB_PATH}")

    # 4. Сохраняем чанки (без самих эмбеддингов — они в .npy)
    with open(CHUNKS_PATH, "wb") as f:
        pickle.dump(chunks, f)
    print(f"   Сохранено: {CHUNKS_PATH}")

    # 5. LSH-индекс
    print(f"4. Построение LSH-индекса (L={N_TABLES}, k={N_PLANES})...")
    t0 = time.perf_counter()
    index = LSHIndex(dim=embeddings.shape[1], n_tables=N_TABLES, n_planes=N_PLANES, random_state=42)
    index.add_batch(embeddings)
    dt = time.perf_counter() - t0
    print(f"   Готово за {dt:.1f} сек, векторов={index.n_vectors}")

    with open(INDEX_PATH, "wb") as f:
        pickle.dump(index, f)
    print(f"   Сохранено: {INDEX_PATH}")

    # 6. Проверка — сравнение LSH vs brute-force
    print("\n5. Проверка поиска...")
    t0 = time.perf_counter()
    query_embs = embedder.encode_queries(DEMO_QUERIES)
    print(f"   Закодировали {len(DEMO_QUERIES)} запросов за {time.perf_counter() - t0:.2f} сек")

    for q_text, q_emb in zip(DEMO_QUERIES, query_embs):
        print(f"\n   === Запрос: {q_text!r} ===")

        t0 = time.perf_counter()
        lsh_res = index.search(q_emb, top_n=3)
        t_lsh = time.perf_counter() - t0

        t0 = time.perf_counter()
        bf_res = index.brute_force(q_emb, top_n=3)
        t_bf = time.perf_counter() - t0

        print(f"   LSH ({t_lsh*1000:.2f} ms):")
        for rid, score in lsh_res:
            print(f"     [{score:.3f}] {chunks[rid]['recipe_name']}")

        print(f"   Brute-force ({t_bf*1000:.2f} ms):")
        for rid, score in bf_res:
            print(f"     [{score:.3f}] {chunks[rid]['recipe_name']}")

        overlap = set(r for r, _ in lsh_res) & set(r for r, _ in bf_res)
        print(f"   Совпало top-3: {len(overlap)}/3")

    total = time.perf_counter() - t_start
    print(f"\n✅ Всё готово за {total:.1f} сек")


if __name__ == "__main__":
    main()