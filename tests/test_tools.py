"""Проверка calculator (без загрузки LLM)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.tools import calculator


def test_basic():
    assert calculator("2 + 2")["result"] == 4
    assert calculator("10 * 3.5")["result"] == 35.0
    assert calculator("(2 + 3) * 4")["result"] == 20
    assert calculator("2 ** 3")["result"] == 8
    print("✅ Базовые операции")


def test_portions():
    # пересчёт на 8 порций вместо 4: x2
    assert calculator("500 * 2")["result"] == 1000
    assert calculator("2.5 * 1.5")["result"] == 3.75
    print("✅ Пересчёт порций")


def test_errors():
    r = calculator("__import__('os').system('ls')")
    assert r["ok"] is False
    r = calculator("1 / 0")
    assert r["ok"] is False
    r = calculator("abc + 1")
    assert r["ok"] is False
    print("✅ Ошибки ловятся")


if __name__ == "__main__":
    test_basic()
    test_portions()
    test_errors()
    print("\n🎉 Все тесты calculator прошли")