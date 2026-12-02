"""Построение LSH-индекса по рецептам.

Запуск: python notebooks/04_build_index.py
Пересоздать: python notebooks/04_build_index.py --force

Если артефакты уже есть — загружает их с диска (быстро, секунды).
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


def load_from_cache() -> tuple[np.ndarray, list[dict], LSHIndex]:
    t0 = time.perf_counter()
    embeddings = np.load(EMB_PATH)
    with open(CHUNKS_PATH, "rb") as f:
        chunks = pickle.load(f)
    with open(INDEX_PATH, "rb") as f:
        index = pickle.load(f)
    print(f"Загружено за {time.perf_counter()-t0:.1f} сек")
    print(f"   embeddings: {embeddings.shape}")
    print(f"   chunks: {len(chunks)}")
    print(f"   index: {index.n_vectors} векторов")
    return embeddings, chunks, index


def build_from_scratch() -> tuple[np.ndarray, list[dict], LSHIndex]:
    print("1. Загрузка recipes_clean.csv...")
    df = pd.read_csv(CSV_PATH)
    print(f"   Рецептов: {len(df)}")

    print("2. Разбиение на чанки...")
    chunks = build_chunks(df)
    print(f"   Чанков: {len(chunks)}")
    chunk_texts = [c["chunk"] for c in chunks]

    print("3. Загрузка E5-small и кодирование чанков...")
    t0 = time.perf_counter()
    embedder = E5Embedder()
    embeddings = embedder.encode_passages(chunk_texts, batch_size=64)
    print(f"   Готово за {time.perf_counter()-t0:.1f} сек, shape={embeddings.shape}")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    np.save(EMB_PATH, embeddings)
    with open(CHUNKS_PATH, "wb") as f:
        pickle.dump(chunks, f)

    print(f"4. Построение LSH-индекса (L={N_TABLES}, k={N_PLANES})...")
    t0 = time.perf_counter()
    index = LSHIndex(dim=embeddings.shape[1], n_tables=N_TABLES, n_planes=N_PLANES, random_state=42)
    index.add_batch(embeddings)
    print(f"   Готово за {time.perf_counter()-t0:.1f} сек, векторов={index.n_vectors}")

    with open(INDEX_PATH, "wb") as f:
        pickle.dump(index, f)
    return embeddings, chunks, index


def validate(chunks: list[dict], index: LSHIndex) -> None:
    print("\n5. Проверка поиска...")
    embedder = E5Embedder()
    query_embs = embedder.encode_queries(DEMO_QUERIES)

    for q_text, q_emb in zip(DEMO_QUERIES, query_embs):
        print(f"\n   === Запрос: {q_text!r} ===")
        lsh_res = index.search(q_emb, top_n=3)
        bf_res = index.brute_force(q_emb, top_n=3)

        print(f"   LSH:")
        for rid, score in lsh_res:
            print(f"     [{score:.3f}] {chunks[rid]['recipe_name']}")
        overlap = set(r for r, _ in lsh_res) & set(r for r, _ in bf_res)
        print(f"   Совпало с brute-force top-3: {len(overlap)}/3")


def main(force: bool = False) -> None:
    t_start = time.perf_counter()

    all_exist = EMB_PATH.exists() and CHUNKS_PATH.exists() and INDEX_PATH.exists()
    if all_exist and not force:
        print("=" * 60)
        print("Артефакты найдены — загружаю с диска (быстро).")
        print("Пересоздать: python notebooks/04_build_index.py --force")
        print("=" * 60)
        _, chunks, index = load_from_cache()
    else:
        print("=" * 60)
        print("Создаю артефакты с нуля (долго, 10-50 минут).")
        print("=" * 60)
        _, chunks, index = build_from_scratch()

    validate(chunks, index)
    print(f"\n✅ Всё готово за {time.perf_counter()-t_start:.1f} сек")


if __name__ == "__main__":
    main(force="--force" in sys.argv)