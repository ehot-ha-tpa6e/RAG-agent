"""EDA для датасета povarenok.csv.

Запуск: python notebooks/01_eda.py
"""
import sys
from pathlib import Path

import pandas as pd

# Корень проекта — на уровень выше notebooks/
ROOT = Path(__file__).resolve().parent.parent
CSV_PATH = ROOT / "data" / "raw" / "povarenok.csv"


def main() -> None:
    if not CSV_PATH.exists():
        print(f"[!] Файл не найден: {CSV_PATH}")
        print("    Скачайте povarenok.csv из Colab и положите в data/raw/")
        sys.exit(1)

    df = pd.read_csv(CSV_PATH)
    print(f"Размер датасета: {df.shape}")
    print(f"Колонки: {list(df.columns)}")
    print()

    print("=== Первая запись ===")
    print(df.iloc[0].to_dict())
    print()

    print("=== Пропуски по колонкам ===")
    print(df.isna().sum())
    print()

    print("=== Дубликаты по name ===")
    print(f"Дубликатов: {df['name'].duplicated().sum()}")
    print()

    # Длины текстов в словах
    df["text_len"] = df["text"].fillna("").str.split().str.len()
    print("=== Длина текста рецепта (в словах) ===")
    print(df["text_len"].describe())
    print()

    # Длины названия
    df["name_len"] = df["name"].fillna("").str.split().str.len()
    print("=== Длина названия (в словах) ===")
    print(df["name_len"].describe())
    print()

    # Ингредиенты — это строка вида "['Молоко', 'Клубника']"
    # Проверим, что она парсится как список
    print("=== Примеры ингредиентов (первые 5) ===")
    for i in range(min(5, len(df))):
        print(f"  {df.iloc[i]['name']}: {df.iloc[i]['ingredients']}")
    print()

    # Самое частое слово в названиях (грубо, для интереса)
    from collections import Counter
    words = Counter()
    for name in df["name"].dropna().head(1000):
        words.update(str(name).lower().split())
    print("=== Топ-10 слов в названиях (первые 1000 рецептов) ===")
    for w, c in words.most_common(10):
        print(f"  {w}: {c}")


if __name__ == "__main__":
    main()