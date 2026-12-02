"""Прогон чанкера по очищенным данным + статистика."""
import ast
import sys
from collections import Counter
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.chunker import chunk_text

ROOT = Path(__file__).resolve().parent.parent
CSV_PATH = ROOT / "data" / "processed" / "recipes_clean.csv"

CHUNK_SIZE = 800
OVERLAP = 400


def main() -> None:
    df = pd.read_csv(CSV_PATH)
    print(f"Рецептов: {len(df)}")

    all_chunks: list[dict] = []
    for rid, row in df.iterrows():
        for ci, chunk in enumerate(chunk_text(row["combined"], CHUNK_SIZE, OVERLAP)):
            all_chunks.append({
                "recipe_id": rid,
                "chunk_idx": ci,
                "recipe_name": row["name"],
                "chunk": chunk,
            })

    print(f"Всего чанков: {len(all_chunks)}")
    print(f"Средне чанков на рецепт: {len(all_chunks) / len(df):.2f}")

    lens = [len(c["chunk"]) for c in all_chunks]
    print("\n=== Длина чанков (символы) ===")
    print(pd.Series(lens).describe())

    # Топ-5 рецептов по числу чанков
    print("\n=== Топ-5 рецептов по числу чанков ===")
    by_recipe = Counter(c["recipe_id"] for c in all_chunks)
    for rid, cnt in by_recipe.most_common(5):
        print(f"  {df.iloc[rid]['name'][:60]}... — {cnt} чанков")

    # Пример чанков одного длинного рецепта
    print("\n=== Пример: чанки одного рецепта ===")
    sample_rid = by_recipe.most_common(1)[0][0]
    print(f"Рецепт: {df.iloc[sample_rid]['name']}")
    for c in all_chunks:
        if c["recipe_id"] == sample_rid:
            print(f"\n--- chunk #{c['chunk_idx']} ({len(c['chunk'])} chars) ---")
            print(f"  {c['chunk'][:200]}...")


if __name__ == "__main__":
    main()