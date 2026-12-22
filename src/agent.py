"""LangGraph-агент: classify -> rag / calculator / mixed -> synthesize.

Гибридная логика:
- classify: rule-based (ключевые слова) + LLM-fallback для неоднозначных
- extract_expression: rule-based (слова "умножить/плюс/..." -> символы)
- rag: RAG с max_new_tokens=300 и коротким промптом
- mixed: RAG на очищенном запросе + калькулятор отдельно
"""
from __future__ import annotations

import re
from typing import Literal, TypedDict

import torch
from langgraph.graph import END, StateGraph

from src.tools import _get_assistant, calculator, rag_search


class AgentState(TypedDict):
    query: str
    route: str
    rag_result: dict | None
    calc_result: dict | None
    final_answer: str
    tools_used: list[str]


# ---------- Rule-based classify ----------

RECIPE_KEYWORDS = [
    "рецепт", "приготов", "сготов", "сделать", "свар", "пожар", "испеч",
    "салат", "суп", "борщ", "торт", "пирог", "запеканк", "каша", "плов",
    "десерт", "напиток", "блюдо", "ингредиент", "курин", "мясо", "рыб",
    "овощ", "гриб", "сыр", "тесто", "соус", "закуск", "печен",
]

CALC_KEYWORDS = [
    "сколько будет", "посчитай", "пересчитай", "вычисли", "умнож", "плюс",
    "минус", "раздели", "сложи", "прибавь", "отними", "сколько получится",
    "процент", "калорий", "бжу",
]

# слова-операции для конвертации в символы
WORD_TO_OP = [
    (r"\bумножить\s+на\b", "*"),
    (r"\bумнож\w*\s+на\b", "*"),
    (r"\bразделить\s+на\b", "/"),
    (r"\bраздел\w*\s+на\b", "/"),
    (r"\bплюс\b", "+"),
    (r"\bминус\b", "-"),
    (r"\bсложить\s+с\b", "+"),
]


def _has_any(text: str, keywords: list[str]) -> bool:
    t = text.lower()
    return any(k in t for k in keywords)


def _has_numbers_with_ops(text: str) -> bool:
    t = text.lower()
    has_digit = bool(re.search(r"\d", t))
    has_op = bool(re.search(r"[\+\-\*\/]|умнож|раздели|плюс|минус|посчитай|пересчитай|сколько будет", t))
    return has_digit and has_op


def classify_rule_based(query: str) -> str:
    has_recipe = _has_any(query, RECIPE_KEYWORDS)
    has_calc = _has_any(query, CALC_KEYWORDS) or _has_numbers_with_ops(query)

    if has_recipe and has_calc:
        return "mixed"
    if has_calc:
        return "calculator"
    return "recipe"


def _llm_fallback_classify(query: str) -> str:
    """LLM-классификатор только для случаев, где правила не уверены.

    Вызывается, если rule-based вернул 'recipe' по умолчанию,
    но есть подозрение на calc (например, есть цифры без ключевых слов).
    """
    if not re.search(r"\d", query):
        return "recipe"
    prompt = (
        "Определи тип запроса. Ответь одним словом: recipe, calculator или mixed.\n"
        "recipe — про готовку/рецепт; calculator — про арифметику; "
        "mixed — и то и другое.\n\n"
        f"Вопрос: {query}\nТип:"
    )
    assistant = _get_assistant()
    tok = assistant.tokenizer
    llm = assistant.llm
    messages = [{"role": "user", "content": prompt}]
    text_prompt = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tok(text_prompt, return_tensors="pt")
    with torch.no_grad():
        out = llm.generate(**inputs, max_new_tokens=6, do_sample=False,
                           pad_token_id=tok.eos_token_id)
    raw = tok.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True).strip().lower()
    if "mixed" in raw:
        return "mixed"
    if "calc" in raw:
        return "calculator"
    return "recipe"


# ---------- Rule-based extract expression ----------

def _normalize_words_to_ops(text: str) -> str:
    t = text.lower()
    for pattern, op in WORD_TO_OP:
        t = re.sub(pattern, op, t)
    return t


def extract_expression_rule_based(query: str) -> str:
    """Извлекает арифметическое выражение из запроса."""
    t = query.lower()

    # 1. Паттерн "пересчитай на X вместо Y" (обязательно "вместо")
    m = re.search(
        r"пересчита\w*\s+(?:на\s+)?(\d+(?:[.,]\d+)?)\s*(?:порци\w*)?\s*(?:вместо|с)\s*(\d+(?:[.,]\d+)?)",
        t,
    )
    if m:
        new_p = m.group(1).replace(",", ".")
        old_p = m.group(2).replace(",", ".")
        nums = re.findall(r"(\d+(?:[.,]\d+)?)", t)
        base = None
        for n in nums:
            if n not in (m.group(1), m.group(2)):
                base = n.replace(",", ".")
                break
        if base:
            return f"{base} * ({new_p} / {old_p})"
        return f"{new_p} / {old_p}"

    # 2. "пересчитай НА N ПОРЦИЙ" (требуем явное "порци")
    m = re.search(
        r"пересчита\w*\s+(?:на\s+)?(\d+(?:[.,]\d+)?)\s*порци\w*", t
    )
    if m:
        nums = re.findall(r"(\d+(?:[.,]\d+)?)", t)
        if len(nums) >= 2:
            base = nums[0].replace(",", ".")
            new_p = m.group(1).replace(",", ".")
            return f"{base} * {new_p}"

    # 3. Прямое арифметическое выражение с символами (приоритет)
    t_ops = _normalize_words_to_ops(query)
    m = re.search(r"[\d\.\s\+\-\*\/\(\)\%]{3,}", t_ops)
    if m:
        expr = m.group(0).strip()
        if re.search(r"\d", expr) and re.search(r"[\+\-\*\/]", expr):
            return re.sub(r"\s+", " ", expr)

    # 4. Fallback: "X умножить на Y" -> "X * Y"
    t_ops2 = _normalize_words_to_ops(query)
    m = re.search(r"(\d+(?:[.,]\d+)?)\s*([\*\/\+\-])\s*(\d+(?:[.,]\d+)?)", t_ops2)
    if m:
        a = m.group(1).replace(",", ".")
        op = m.group(2)
        b = m.group(3).replace(",", ".")
        return f"{a} {op} {b}"

    return ""


# ---------- Nodes ----------

def classify_node(state: AgentState) -> AgentState:
    query = state["query"]
    route = classify_rule_based(query)
    # LLM-fallback только если правила вернули recipe, но в тексте есть цифры
    if route == "recipe" and re.search(r"\d", query) and not _has_any(query, RECIPE_KEYWORDS):
        route = _llm_fallback_classify(query)
    print(f"  [classify] rule-based -> {route}")
    return {**state, "route": route}


def rag_node(state: AgentState) -> AgentState:
    query = state["query"]
    if state["route"] == "mixed":
        query = re.sub(
            r"\s*(?:и\s+)?(?:пересчита\w*|посчита\w*)\s+(?:на\s+)?\d+.*$",
            "",
            query,
            flags=re.IGNORECASE,
        ).strip()
        if not query:
            query = state["query"]
    print(f"  [rag] ищем: {query!r}")
    
    # Для агента: возвращаем top-1 чанк как есть (без LLM-генерации)
    assistant = _get_assistant()
    retrieved = assistant.retrieve(query, top_k=2)
    if retrieved:
        top = retrieved[0]
        answer = f"**{top['recipe_name']}**\n\n{top['text']}"
        sources = [
            {"name": r["recipe_name"], "score": round(r["score"], 3)}
            for r in retrieved
        ]
    else:
        answer = "В базе нет подходящего рецепта."
        sources = []
    
    result = {"answer": answer, "sources": sources}
    used = state.get("tools_used", []) + ["rag_search"]
    return {**state, "rag_result": result, "tools_used": used}


def calc_node(state: AgentState) -> AgentState:
    expr = extract_expression_rule_based(state["query"])
    print(f"  [calc] выражение: {expr!r}")
    if not expr:
        result = {"expression": "", "result": "Не удалось извлечь выражение", "ok": False}
    else:
        result = calculator(expr)
    used = state.get("tools_used", []) + ["calculator"]
    return {**state, "calc_result": result, "tools_used": used}


def synthesize_node(state: AgentState) -> AgentState:
    route = state["route"]
    rag = state.get("rag_result")
    calc = state.get("calc_result")

    parts = []
    if route in ("recipe", "mixed") and rag:
        parts.append(rag["answer"])
    if route in ("calculator", "mixed") and calc:
        if calc["ok"]:
            parts.append(f"Расчёт: {calc['expression']} = {calc['result']}")
        else:
            parts.append(f"Расчёт не удался: {calc['result']}")

    answer = "\n\n".join(parts) if parts else "Не удалось обработать запрос."
    return {**state, "final_answer": answer}


# ---------- Routing ----------

def _after_classify(state: AgentState) -> str:
    return state["route"]


def _after_rag(state: AgentState) -> str:
    return "calc" if state["route"] == "mixed" else "synthesize"


def build_agent():
    g = StateGraph(AgentState)
    g.add_node("classify", classify_node)
    g.add_node("rag", rag_node)
    g.add_node("calc", calc_node)
    g.add_node("synthesize", synthesize_node)
    g.set_entry_point("classify")
    g.add_conditional_edges(
        "classify",
        _after_classify,
        {"recipe": "rag", "calculator": "calc", "mixed": "rag"},
    )
    g.add_conditional_edges(
        "rag",
        _after_rag,
        {"calc": "calc", "synthesize": "synthesize"},
    )
    g.add_edge("calc", "synthesize")
    g.add_edge("synthesize", END)
    return g.compile()


def run_agent(query: str) -> dict:
    agent = build_agent()
    initial: AgentState = {
        "query": query, "route": "", "rag_result": None,
        "calc_result": None, "final_answer": "", "tools_used": [],
    }
    final = agent.invoke(initial)
    return {
        "query": query,
        "route": final["route"],
        "tools_used": final["tools_used"],
        "answer": final["final_answer"],
        "rag_sources": (final.get("rag_result") or {}).get("sources", []),
        "calc_result": final.get("calc_result"),
    }