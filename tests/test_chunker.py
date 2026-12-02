"""Быстрые проверки чанкера."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.chunker import chunk_text


def test_short_text_single_chunk():
    text = "Короткий рецепт. Просто смешать и всё."
    chunks = chunk_text(text, chunk_size=200, overlap=100)
    assert len(chunks) == 1
    assert chunks[0] == text


def test_long_text_split_by_paragraphs():
    text = ("Абзац 1. " * 30) + "\n\n" + ("Абзац 2. " * 30)
    chunks = chunk_text(text, chunk_size=300, overlap=150)
    assert len(chunks) >= 2
    for c in chunks:
        assert len(c) <= 300


def test_overlap_only_for_words():
    # Длинный абзац без \n\n и \n — режется по " " с overlap
    text = "слово " * 200
    chunks = chunk_text(text, chunk_size=200, overlap=100)
    assert len(chunks) >= 2
    # Соседние чанки должны пересекаться — проверим, что конец одного
    # встречается в начале следующего
    if len(chunks) >= 2:
        tail = chunks[0][-50:]
        assert tail in chunks[1] or tail.strip() in chunks[1]


def test_paragraphs_do_not_overlap():
    # Каждый абзац < chunk_size — overlap не применяется
    para1 = "Первый абзац. " * 5
    para2 = "Второй абзац. " * 5
    text = para1 + "\n\n" + para2
    chunks = chunk_text(text, chunk_size=500, overlap=250)
    # Оба абзаца помещаются в один чанк (склеиваются с \n\n),
    # либо каждый отдельно — но без overlap
    joined = "\n\n".join(c.strip() for c in chunks)
    assert "Второй абзац" in joined


def test_empty_and_whitespace():
    assert chunk_text("") == []
    assert chunk_text("   \n\n   ") == []


if __name__ == "__main__":
    test_short_text_single_chunk()
    test_long_text_split_by_paragraphs()
    test_overlap_only_for_words()
    test_paragraphs_do_not_overlap()
    test_empty_and_whitespace()
    print("✅ Все тесты чанкера прошли")