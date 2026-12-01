# Cook Agent

RAG-агент для кулинарных советов на базе Qwen2-1.5B и кастомного LSH-поиска.

## Статус
В разработке. Шаг 1: структура проекта и окружение.

## Стек
- LLM: Qwen2-1.5B-Instruct (квантованная, локально через Ollama)
- Эмбеддинги: multilingual-e5-small
- Векторный поиск: собственный LSH (SimHash) на NumPy
- Чанкер: собственный RecursiveCharacterTextSplitter
- Оркестрация: LangGraph
- UI: CLI → Streamlit
- Оценка: Recall@k, MRR, nDCG@k + LLM-as-judge