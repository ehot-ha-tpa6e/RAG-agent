"""Streamlit UI для RAG-ассистента.

Запуск: streamlit run app.py
"""
import sys
from pathlib import Path

import streamlit as st
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

from src.rag import RAGAssistant


@st.cache_resource(show_spinner="Загружаем модели (E5 + Qwen) — первый раз ~1-2 минуты...")
def load_assistant() -> RAGAssistant:
    return RAGAssistant(dtype=torch.bfloat16, load_llm=True)


if "messages" not in st.session_state:
    st.session_state.messages = []

if "mode" not in st.session_state:
    st.session_state.mode = "RAG"


with st.sidebar:
    st.title("🍳 Кулинарный RAG-ассистент")
    st.caption("Qwen2-1.5B + E5-small + LSH")

    st.subheader("Режим")
    mode = st.radio(
        "Что использовать:",
        options=["RAG", "Retrieval only"],
        index=["RAG", "Retrieval only"].index(st.session_state.mode),
        help=(
            "**RAG** — retrieval + генерация ответа через Qwen\n\n"
            "**Retrieval only** — только топ-3 чанка из базы, без LLM"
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
        "- Дай рецепт пасты карбонара\n"
        "- Рецепт шоколадного десерта\n"
        "- Какой суп сварить из грибов?"
    )


st.title("🍳 Кулинарный RAG-ассистент")
st.caption(f"Режим: **{st.session_state.mode}**")


for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("sources"):
            with st.expander(f"📚 Источники ({len(msg['sources'])})"):
                for s in msg["sources"]:
                    st.markdown(f"- **{s['name']}** — score `{s['score']}`")


if prompt := st.chat_input("Спросите что-нибудь про рецепты..."):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        with st.spinner("Думаю..."):
            try:
                assistant = load_assistant()

                if st.session_state.mode == "RAG":
                    r = assistant.generate(
                        prompt, top_k=3, use_rag=True, max_new_tokens=250,
                    )
                    answer = r["answer"]
                    sources = [
                        {"name": x["recipe_name"], "score": round(x["score"], 3)}
                        for x in r.get("retrieved", [])
                    ]
                else:  # Retrieval only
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

            except Exception as e:
                answer = f"⚠️ Ошибка: {e}"
                sources = []

        st.markdown(answer)
        if sources:
            with st.expander(f"📚 Источники ({len(sources)})"):
                for s in sources:
                    st.markdown(f"- **{s['name']}** — score `{s['score']}`")

    st.session_state.messages.append({
        "role": "assistant",
        "content": answer,
        "sources": sources,
    })