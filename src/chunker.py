"""Рекурсивный чанкер текста (реализация по ДЗ, задание 2).

Разбивает текст на куски не длиннее chunk_size символов.
Иерархия разделителей: ["\n\n", "\n", " ", ""].
Overlap (пересечение) применяется только для уровней " " и "",
то есть когда приходится резать внутри абзаца/строки —
там, где теряется целостная мысль.
"""
from __future__ import annotations


DEFAULT_SEPARATORS = ["\n\n", "\n", " ", ""]
DEFAULT_CHUNK_SIZE = 800      # символов
DEFAULT_OVERLAP = 400         # символов (50% от chunk_size — как советует ДЗ)


def chunk_text(
    text: str,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    overlap: int = DEFAULT_OVERLAP,
    separators: list[str] | None = None,
) -> list[str]:
    """Разбивает текст на перекрывающиеся куски.

    Args:
        text: исходный текст.
        chunk_size: максимальная длина куска в символах.
        overlap: длина пересечения (в символах). Применяется только
            при разбиении по " " и "" (см. условие в _split).
        separators: иерархия разделителей, по умолчанию
            ["\\n\\n", "\\n", " ", ""].

    Returns:
        Список непустых кусков.
    """
    if not text or not text.strip():
        return []
    if chunk_size <= 0:
        raise ValueError("chunk_size должен быть > 0")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap должен быть в [0, chunk_size)")

    sep_list = separators or DEFAULT_SEPARATORS
    raw = _split(text, chunk_size, overlap, sep_list, 0)
    return [c for c in raw if c.strip()]


def _split(
    text: str,
    chunk_size: int,
    overlap: int,
    separators: list[str],
    level: int,
) -> list[str]:
    """Рекурсивно режет текст по иерархии разделителей."""
    if len(text) <= chunk_size:
        return [text]
    if level >= len(separators):
        return _char_split(text, chunk_size, overlap)

    sep = separators[level]

    # Последний уровень — посимвольно, с overlap
    if sep == "":
        return _char_split(text, chunk_size, overlap)

    # Разделителя нет в тексте — идём на следующий уровень
    if sep not in text:
        return _split(text, chunk_size, overlap, separators, level + 1)

    parts = text.split(sep)
    use_overlap = sep in (" ", "")
    chunks: list[str] = []
    current = ""

    for part in parts:
        candidate = (current + sep + part) if current else part
        if len(candidate) <= chunk_size:
            current = candidate
        else:
            if current:
                chunks.append(current)
            if len(part) > chunk_size:
                # часть сама больше chunk_size — режем рекурсивно
                chunks.extend(_split(part, chunk_size, overlap, separators, level + 1))
                current = ""
            else:
                current = part
    if current:
        chunks.append(current)

    # Overlap — только для уровней " " и "" (по ДЗ)
    if use_overlap and len(chunks) > 1:
        chunks = _apply_overlap(chunks, sep, chunk_size, overlap)

    return chunks


def _apply_overlap(
    chunks: list[str],
    sep: str,
    chunk_size: int,
    overlap: int,
) -> list[str]:
    """Склеивает соседние куски: новый = хвост(prev) + sep + chunk."""
    result = [chunks[0]]
    for i in range(1, len(chunks)):
        prev = chunks[i - 1]
        tail = prev[-overlap:] if len(prev) > overlap else prev
        new = tail + sep + chunks[i]
        if len(new) > chunk_size:
            new = new[-chunk_size:]
        result.append(new)
    return result


def _char_split(text: str, chunk_size: int, overlap: int) -> list[str]:
    """Посимвольное разбиение с overlap (последний уровень)."""
    step = max(1, chunk_size - overlap)
    return [text[i : i + chunk_size] for i in range(0, len(text), step)]