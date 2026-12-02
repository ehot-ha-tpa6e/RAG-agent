"""Подготовка povarenok.csv: парсинг ингредиентов, дедупликация,
склейка полей в единый текст для эмбеддинга.

Запуск: python notebooks/02_prepare.py
Результат: data/processed/recipes_clean.csv
"""
import ast
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RAW_PATH = ROOT / "data" / "raw" / "povarenok.csv"
OUT_PATH = ROOT / "data" / "processed" / "recipes_clean.csv"

MAX_RECIPES = 10_000  # None = все 40k
MIN_TEXT_WORDS = 20


def parse_ingredients(value: str) -> list[str]:
    """Парсит строку "['Молоко', 'Сахар']" в настоящий список строк."""
    try:
        parsed = ast.literal_eval(value)
        if isinstance(parsed, list):
            return [str(x).strip() for x in parsed if str(x).strip()]
    except (ValueError, SyntaxError):
        pass
    # fallback: если не получилось — разбиваем по запятым
    return [x.strip().strip("'\"") for x in str(value).split(",") if x.strip()]


def build_combined_text(name: str, ingredients: list[str], text: str) -> str:
    """Склеивает название, ингредиенты и инструкцию в один текст для эмбеддинга."""
    ing_line = ", ".join(ingredients)
    return f"{name}. Ингредиенты: {ing_line}. {text}"


def main() -> None:
    if not RAW_PATH.exists():
        print(f"[!] Нет файла: {RAW_PATH}")
        sys.exit(1)

    df = pd.read_csv(RAW_PATH)
    print(f"Исходно: {len(df)} строк")

    # 1. Дедупликация по name (оставляем первое вхождение)
    before = len(df)
    df = df.drop_duplicates(subset="name", keep="first").reset_index(drop=True)
    print(f"После дедупликации: {len(df)} (удалено {before - len(df)})")

    # 2. Парсим ингредиенты
    df["ingredients"] = df["ingredients"].apply(parse_ingredients)

    # 3. Считаем длину текста в словах и фильтруем короткие
    df["text_len"] = df["text"].fillna("").str.split().str.len()
    before = len(df)
    df = df[df["text_len"] >= MIN_TEXT_WORDS].reset_index(drop=True)
    print(f"После фильтра text >= {MIN_TEXT_WORDS} слов: {len(df)} "
          f"(удалено {before - len(df)})")

    # 4. Обрезаем до MAX_RECIPES (для быстрой итерации)
    if MAX_RECIPES is not None:
        df = df.head(MAX_RECIPES).reset_index(drop=True)
        print(f"Обрезано до MAX_RECIPES={MAX_RECIPES}: {len(df)}")

    # 5. Склеенный текст для эмбеддинга
    df["combined"] = df.apply(
        lambda r: build_combined_text(r["name"], r["ingredients"], r["text"]),
        axis=1,
    )

    # 6. Статистика длин склеенного текста
    df["combined_len"] = df["combined"].str.split().str.len()
    print("\n=== Длина combined (в словах) ===")
    print(df["combined_len"].describe())

    # 7. Сохраняем
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    # ingredients — список; для CSV сериализуем через repr, чтобы потом
    # можно было снова распарсить через ast.literal_eval
    df_out = df[["name", "ingredients", "text", "combined"]].copy()
    df_out["ingredients"] = df_out["ingredients"].apply(repr)
    df_out.to_csv(OUT_PATH, index=False, encoding="utf-8")
    print(f"\n✅ Сохранено: {OUT_PATH} ({len(df_out)} строк)")

    # 8. Проверка — покажем один пример
    print("\n=== Пример ===")
    print(f"name: {df_out.iloc[0]['name']}")
    print(f"ingredients: {df_out.iloc[0]['ingredients']}")
    print(f"combined (первые 300 символов):\n  {df_out.iloc[0]['combined'][:300]}...")


if __name__ == "__main__":
    main()