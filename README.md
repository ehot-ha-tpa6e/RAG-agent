# 🍳 Кулинарный RAG-ассистент

Я сделал RAG-систему, которая отвечает на кулинарные вопросы по базе из **10 000 рецептов** с сайта «Поваренок.Ру». Всё реализовано **с нуля** — без LangChain-чанкеров, без готовых векторных БД, без LLM-судьи. Это моё решение домашнего задания курса «Глубинное обучение для текстовых данных» ФКН ВШЭ.

# Кулинарный RAG-ассистент (pet-проект / MVP)

## Стек
- LLM: `Qwen2-1.5B-Instruct` (HuggingFace transformers, bf16, CPU)
- Эмбеддинги: `intfloat/multilingual-e5-small` (384d, префиксы query:/passage:)
- Поиск: собственный LSH (SimHash на NumPy, 16 таблиц × 8 гиперплоскостей) + брутфорс для валидации
- Чанкер: собственный `RecursiveCharacterTextSplitter` (800/400, уровни `\n\n`, `\n`, пробел, символ)
- UI: Streamlit (чат, история диалога в `session_state`, вывод источников)
- Оценка: Recall@k, MRR, nDCG; NLI-faithfulness (`MoritzLaurer/multilingual-MiniLMv2-L6-mnli-xnli`); BertScore (`bert-base-multilingual-cased`)

## Что сделано и какие результаты
- Подготовка данных: дедупликация и очистка (40 000 → 10 000 рецептов), склейка «название + ингредиенты + инструкция», нарезка на 18 760 чанков.
- Векторный поиск: LSH даёт 10.18× ускорение на 384d (N=5000) при 100% Recall@5 относительно брутфорса.
- Retrieval на golden set (30 запросов): Recall@1 0.767, Recall@5 0.833, MRR 0.794, nDCG@5 0.801; latency ~31 мс/запрос. LSH vs брутфорс Δ=0 по метрикам.
- Генерация на 10 запросах: NLI-faithfulness RAG 0.800 vs baseline 0.574 (+0.226); BertScore F1 0.750 vs 0.642 (+0.109); no-answer rate 1/10.
- Промпт и пост-обработка: выбор одного рецепта из контекста, очистка артефактов парсинга (`_clean_chunk`), дедупликация строк (`_dedupe_lines`).

## Ограничения
- Qwen2-1.5B на CPU склонна к повторам/галлюцинациям; лечится промптом и пост-фильтрами, но качество ограничено размером модели.
- В `mixed`-запросах (рецепт + расчёт) экспериментальный LangGraph-агент нестабилен на 1.5B; в основной пайплайн не включён.
- Golden set мал (30 запросов) — для статзначимости нужно 100+.

## Быстрый запуск
```bash
python -m venv venv && source venv/bin/activate  # Windows: .\venv\Scripts\Activate.ps1
pip install -r requirements.txt
# положить data/raw/povarenok.csv
python notebooks/02_prepare.py
python notebooks/04_build_index.py
python chat.py --demo --dtype bf16
streamlit run app.py