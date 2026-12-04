"""Инструменты для агента: rag_search и calculator.

rag_search — обёртка над RAGAssistant.retrieve + generate
calculator — безопасный калькулятор выражений (+, -, *, /, **, скобки)
"""
from __future__ import annotations

import ast
import operator
import re
from pathlib import Path

# Ленивая загрузка RAGAssistant — не грузим Qwen, пока не понадобится
_assistant = None


def _get_assistant():
    global _assistant
    if _assistant is None:
        from src.rag import RAGAssistant
        import torch
        _assistant = RAGAssistant(dtype=torch.bfloat16, load_llm=True)
    return _assistant


def rag_search(query: str, top_k: int = 3, max_new_tokens: int = 400) -> dict:
    """Ищет рецепты по запросу и генерирует ответ.

    Возвращает dict с ключами:
        answer: str — ответ модели
        sources: list[dict] — найденные рецепты (name, score)
    """
    assistant = _get_assistant()
    result = assistant.generate(
        query,
        top_k=top_k,
        use_rag=True,
        max_new_tokens=max_new_tokens,
    )
    sources = [
        {"name": r["recipe_name"], "score": round(r["score"], 3)}
        for r in result.get("retrieved", [])
    ]
    return {"answer": result["answer"], "sources": sources}


# --- Безопасный калькулятор ---

_ALLOWED_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: operator.pow,
    ast.USub: operator.neg,
    ast.UAdd: operator.pos,
    ast.Mod: operator.mod,
}


def _safe_eval(node):
    if isinstance(node, ast.Num):
        return node.n
    if isinstance(node, ast.Constant):
        if isinstance(node.value, (int, float)):
            return node.value
        raise ValueError(f"Недопустимая константа: {node.value!r}")
    if isinstance(node, ast.BinOp):
        op = _ALLOWED_OPS.get(type(node.op))
        if op is None:
            raise ValueError(f"Недопустимая операция: {type(node.op).__name__}")
        return op(_safe_eval(node.left), _safe_eval(node.right))
    if isinstance(node, ast.UnaryOp):
        op = _ALLOWED_OPS.get(type(node.op))
        if op is None:
            raise ValueError(f"Недопустимая унарная операция: {type(node.op).__name__}")
        return op(_safe_eval(node.operand))
    raise ValueError(f"Недопустимый узел AST: {type(node).__name__}")


def calculator(expression: str) -> dict:
    """Безопасно вычисляет арифметическое выражение.

    Разрешены: +, -, *, /, **, %, скобки, целые и вещественные числа.
    Возвращает dict с ключами:
        expression: str
        result: float | str (ошибка)
        ok: bool
    """
    expr = expression.strip().replace(",", ".")
    # Оставляем только допустимые символы (цифры, операторы, точки, пробелы)
    if not re.fullmatch(r"[\d\s\.\+\-\*\/\(\)\%]+", expr):
        return {
            "expression": expression,
            "result": "Ошибка: выражение содержит недопустимые символы",
            "ok": False,
        }
    try:
        tree = ast.parse(expr, mode="eval")
        value = _safe_eval(tree.body)
        return {"expression": expr, "result": value, "ok": True}
    except (SyntaxError, ValueError, ZeroDivisionError) as e:
        return {"expression": expression, "result": f"Ошибка: {e}", "ok": False}