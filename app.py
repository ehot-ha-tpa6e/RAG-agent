"""Streamlit UI для RAG-агента.

Запуск: streamlit run app.py
"""
import sys
from pathlib import Path

import streamlit as st
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

import src.tools  # чтобы установить _assistant для rag_search
from src.agent import run_agent
from src.rag import RAGAssistant


# ---------- Кэширование моделей ----------

@st.cache_resource(show_spinner="Загружаем модели (E5 + Qwen) — первый раз ~1-2 минуты...")
def load_assistant() -> RAGAssistant:
    assistant = RAGAssistant(dtype=torch.bfloat16, load_llm=True)
    # Прокидываем в src.tools, чтобы rag_search и агент использовали тот же объект
    src.tools._assistant = assistant
    return assistant


# ---------- Инициализация состояния ----------

if "messages" not in st.session_state:
    st.session_state.messages = []

if "mode" not in st.session_state:
    st.session_state.mode = "Agent"


# ---------- Sidebar ----------

with st.sidebar:
    st.title("🍳 Кулинарный RAG-агент")
    st.caption("Qwen2-1.5B + E5-small + LSH + LangGraph")

    st.subheader("Режим")
    mode = st.radio(
        "Что использовать:",
        options=["Agent", "RAG only", "Retrieval only"],
        index=["Agent", "RAG only", "Retrieval only"].index(st.session_state.mode),
        help=(
            "**Agent** — LangGraph решает, вызвать RAG или калькулятор\n\n"
            "**RAG only** — просто retrieval + Qwen без агентной логики\n\n"
            "**Retrieval only** — только поиск чанков, без LLM (быстро)"
        ),
    )
    st.session_state.mode = mode

    st.divider()

    if st.button("🗑️ Очистить историю", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

    st.divider()
    st.caption(
        "**Примеры запросов:**\n"
        "- Как приготовить борщ?\n"
        "- Что можно сделать из курицы и ананаса?\n"
        "- Сколько будет 500 умножить на 2?\n"
        "- Найди рецепт борща и пересчитай на 8 порций вместо 4"
    )


# ---------- Заголовок ----------

st.title("🍳 Кулинарный RAG-агент")
st.caption(f"Режим: **{st.session_state.mode}**")


# ---------- История ----------

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("sources"):
            with st.expander(f"📚 Источники ({len(msg['sources'])})"):
                for s in msg["sources"]:
                    st.markdown(f"- **{s['name']}** — score `{s['score']}`")
        if msg.get("tools_used"):
            st.caption(f"🛠️ Инструменты: `{', '.join(msg['tools_used'])}`")
        if msg.get("route"):
            st.caption(f"🔀 Route: `{msg['route']}`")


# ---------- Обработка запроса ----------

if prompt := st.chat_input("Спросите что-нибудь про рецепты..."):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        with st.spinner("Думаю..."):
            try:
                if st.session_state.mode == "Agent":
                    result = run_agent(prompt)
                    answer = result["answer"]
                    sources = result.get("rag_sources", [])
                    tools_used = result.get("tools_used", [])
                    route = result.get("route", "")
                elif st.session_state.mode == "RAG only":
                    assistant = load_assistant()
                    r = assistant.generate(prompt, top_k=3, use_rag=True, max_new_tokens=400)
                    answer = r["answer"]
                    sources = [
                        {"name": x["recipe_name"], "score": round(x["score"], 3)}
                        for x in r.get("retrieved", [])
                    ]
                    tools_used = ["rag_search"]
                    route = "recipe"
                else:  # Retrieval only
                    assistant = load_assistant()
                    retrieved = assistant.retrieve(prompt, top_k=3)
                    if retrieved:
                        answer = "**Топ-3 рецепта:**\n\n" + "\n".join(
                            f"{i}. **{x['recipe_name']}** — score `{x['score']:.3f}`"
                            for i, x in enumerate(retrieved, 1)
                        )
                    else:
                        answer = "Ничего не найдено."
                    sources = [
                        {"name": x["recipe_name"], "score": round(x["score"], 3)}
                        for x in retrieved
                    ]
                    tools_used = ["retrieval"]
                    route = "retrieval"

            except Exception as e:
                answer = f"⚠️ Ошибка: {e}"
                sources = []
                tools_used = []
                route = "error"

        st.markdown(answer)
        if sources:
            with st.expander(f"📚 Источники ({len(sources)})"):
                for s in sources:
                    st.markdown(f"- **{s['name']}** — score `{s['score']}`")
        if tools_used:
            st.caption(f"🛠️ Инструменты: `{', '.join(tools_used)}`")
        if route:
            st.caption(f"🔀 Route: `{route}`")

    st.session_state.messages.append({
        "role": "assistant",
        "content": answer,
        "sources": sources,
        "tools_used": tools_used,
        "route": route,
    })