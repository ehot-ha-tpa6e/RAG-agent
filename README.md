## 📄 `RAG-agent/README.md`

```markdown
# Кулинарный RAG-ассистент

RAG-система для ответов на кулинарные вопросы по базе из 10 000 рецептов (сайт «Поваренок.Ру»). Реализована с нуля на PyTorch и NumPy: собственный рекурсивный чанкер, собственный LSH-индекс (SimHash), пайплайн retrieval + генерации, метрики качества и Streamlit-интерфейс.

## Стек

- **LLM:** `Qwen/Qwen2-1.5B-Instruct` (HuggingFace `transformers`, bf16, CPU)
- **Эмбеддинги:** `intfloat/multilingual-e5-small` (384d, префиксы `query:` / `passage:`)
- **Векторный поиск:** собственный LSH (SimHash на NumPy: 16 таблиц × 8 гиперплоскостей) + брутфорс для валидации
- **Чанкер:** собственный `RecursiveCharacterTextSplitter` (chunk_size=800, overlap=400, уровни `\n\n`, `\n`, пробел, символ)
- **UI:** Streamlit (чат, история в `session_state`, вывод источников)
- **Метрики:** Recall@k, MRR, nDCG; NLI-faithfulness (`MoritzLaurer/multilingual-MiniLMv2-L6-mnli-xnli`); BertScore (`bert-base-multilingual-cased`)

## Пайплайн

1. **Подготовка данных.** Очистка и дедупликация (40 000 → 10 000 рецептов), склейка «название + ингредиенты + инструкция».
2. **Чанкинг.** 18 760 чанков (средняя длина 708 символов, max 800, overlap 400).
3. **Эмбеддинги.** Каждый чанк → вектор 384d через E5-small (с префиксами `passage:` / `query:`).
4. **LSH-индекс.** SimHash: 16 хеш-таблиц × 8 гиперплоскостей. Поиск — кандидаты из совпавших бакетов + переранжирование по косинусу.
5. **Генерация.** Top-3 чанка → промпт → Qwen2-1.5B → пост-обработка (`_clean_chunk`, `_dedupe_lines`).

## Результаты

### LSH-поиск

| dim | N | Recall@5 (vs brute-force) | Speedup |
|---|---|---|---|
| 2 | 1 000 | 100% | 0.78× |
| **384** | **5 000** | **100%** | **10.18×** |

### Retrieval на golden set (30 запросов)

| Метрика | LSH | Brute-force | Δ |
|---|---|---|---|
| Recall@1 | 0.767 | 0.767 | 0 |
| Recall@3 | 0.800 | 0.800 | 0 |
| **Recall@5** | **0.833** | **0.833** | **0** |
| MRR | 0.794 | 0.794 | 0 |
| nDCG@5 | 0.801 | 0.801 | 0 |
| Latency (ms/query) | 30.8 | 31.8 | −1.0 |

### Генерация (10 запросов, RAG vs baseline)

| Метрика | RAG | Baseline (без RAG) | Δ |
|---|---|---|---|
| **NLI-faithfulness** | **0.800** | **0.574** | **+0.226** |
| **BertScore F1** | **0.750** | **0.642** | **+0.109** |
| Completeness (answerable only) | 0.770 | 0.642 | +0.128 |
| No-answer rate | 1/10 | 0/10 | — |
| Avg latency (sec) | 63.1 | 36.3 | +26.8 |

## Примеры работы

RAG-запрос: «Как приготовить борщ?»

```text
Борщ с жёлтыми помидорами:
1. Морковь и красные помидоры крупной теркой нарезать.
2. Болгарский перец на крупной терке тертый.
...
9. Подавать горячим.
Baseline без RAG на тот же запрос галлюцинирует (переход на китайский/английский) — наглядно показывает необходимость RAG.

Ограничения и что улучшить
Qwen2-1.5B на CPU склонна к повторам и галлюцинациям; смягчается промптом, do_sample=False / temperature, пост-фильтрами.

Golden set мал (30 запросов) — для статзначимости нужно 100+.

На запросах по ингредиентам (без названия) Recall ниже — поможет гибридный поиск (BM25 + LSH).

Генерация на CPU медленная (~60–140 сек/ответ); на GPU с Qwen2-7B качество и скорость будут выше.

Структура

RAG-agent/
├── app.py
├── chat.py
├── src/
│   ├── chunker.py
│   ├── lsh.py
│   ├── embedder.py
│   └── rag.py
├── notebooks/
│   ├── 01_eda.py
│   ├── 02_prepare.py
│   ├── 03_chunk_preview.py
│   ├── 04_build_index.py
│   └── 05_build_golden.py
├── eval/
│   ├── golden_retrieval.jsonl
│   ├── retrieval_eval.py
│   ├── retrieval_report.json
│   ├── generation_eval_nli.py
│   ├── generation_report.json
│   ├── generation_eval_completeness.py
│   └── completeness_report.json
├── tests/
│   ├── test_chunker.py
│   └── test_lsh.py
└── data/processed/