# Кулинарный RAG-ассистент

RAG-система для ответов на кулинарные вопросы по базе из 10 000 рецептов (сайт «Поваренок.Ру»). Реализована с нуля на PyTorch и NumPy: собственный рекурсивный чанкер, собственный LSH-индекс (SimHash), собственный пайплайн retrieval + генерации, метрики качества и Streamlit-интерфейс.

## Стек
- **LLM:** `Qwen/Qwen2-1.5B-Instruct` (HuggingFace `transformers`, bf16, CPU)
- **Эмбеддинги:** `intfloat/multilingual-e5-small` (384d, с префиксами `query:` / `passage:`)
- **Векторный поиск:** собственный LSH (SimHash на NumPy: 16 таблиц × 8 гиперплоскостей) + брутфорс для валидации
- **Чанкер:** собственный `RecursiveCharacterTextSplitter` (chunk_size=800, overlap=400, уровни `\n\n`, `\n`, пробел, символ)
- **UI:** Streamlit (чат, история диалога в `session_state`, вывод источников)
- **Метрики:** Recall@k, MRR, nDCG; NLI-faithfulness (`MoritzLaurer/multilingual-MiniLMv2-L6-mnli-xnli`); BertScore (`bert-base-multilingual-cased`)

## Пайплайн
1. **Подготовка данных.** Очистка и дедупликация (40 000 → 10 000 рецептов), склейка «название + ингредиенты + инструкция» в единый текст.
2. **Чанкинг.** 18 760 чанков (средняя длина 708 символов, max 800, overlap 400).
3. **Эмбеддинги.** Каждый чанк → вектор 384d через E5-small (с префиксами `passage:` / `query:`).
4. **LSH-индекс.** SimHash: 16 хеш-таблиц × 8 гиперплоскостей. Поиск — сбор кандидатов из совпавших бакетов + переранжирование по косинусу.
5. **Генерация.** Top-3 чанка → промпт → Qwen2-1.5B → пост-обработка (`_clean_chunk`, `_dedupe_lines`).

## Результаты

### LSH-поиск
| dim | N | Recall@5 (vs brute-force) | Speedup |
|---|---|---|---|
| 2 | 1 000 | 100% | 0.78× |
| **384** | **5 000** | **100%** | **10.18×** |

На реальной размерности эмбеддингов LSH даёт **10-кратное ускорение** без потери recall.

### Retrieval на golden set (30 запросов)
| Метрика | LSH | Brute-force | Δ |
|---|---|---|---|
| Recall@1 | 0.767 | 0.767 | 0 |
| Recall@3 | 0.800 | 0.800 | 0 |
| **Recall@5** | **0.833** | **0.833** | **0** |
| MRR | 0.794 | 0.794 | 0 |
| nDCG@5 | 0.801 | 0.801 | 0 |
| Latency (ms/query) | 30.8 | 31.8 | −1.0 |

Все 5 провалов Recall@5 — на запросах по ингредиентам (`kind=ingredients`): в базе много рецептов с похожим набором ингредиентов, а в golden set размечен один эталон.

### Генерация (10 запросов, RAG vs baseline)
| Метрика | RAG | Baseline (без RAG) | Δ |
|---|---|---|---|
| **NLI-faithfulness** | **0.800** | **0.574** | **+0.226** |
| **BertScore F1** | **0.750** | **0.642** | **+0.109** |
| Completeness (answerable only) | 0.770 | 0.642 | +0.128 |
| No-answer rate | 1/10 | 0/10 | — |
| Avg latency (sec) | 63.1 | 36.3 | +26.8 |

**Методология:** вместо LLM-as-judge используются детерминированные метрики:
- **Faithfulness (NLI):** ответ разбивается на claims, для каждого проверяется, следует ли он из retrieved-контекста (NLI-модель).
- **Completeness (BertScore):** семантическое сходство ответа с эталонным рецептом.

## Примеры работы

**RAG, запрос «Как приготовить борщ?»:**
Борщ с жёлтыми помидорами:

Морковь и красные помидоры крупной теркой нарезать.

Болгарский перец на крупной терке тертый.
...

Подавать горячим.

text

**Baseline без RAG на тот же запрос:** галлюцинации с переходом на китайский/английский язык — именно поэтому RAG необходим.

## Ограничения и что улучшить
- Qwen2-1.5B на CPU склонна к повторам и галлюцинациям; смягчается промптом, `do_sample=False` / `temperature`, пост-фильтрами.
- Golden set мал (30 запросов) — для статзначимости нужно 100+.
- На запросах по ингредиентам (без названия блюда) Recall ниже — поможет гибридный поиск (BM25 + LSH).
- Генерация на CPU медленная (~60–140 сек/ответ); на GPU с Qwen2-7B качество и скорость будут выше.

## Структура
├── app.py # Streamlit UI
├── chat.py # CLI (RAG / compare / retrieval-only)
├── src/
│ ├── chunker.py # рекурсивный чанкер
│ ├── lsh.py # LSH (SimHash)
│ ├── embedder.py # E5-small
│ └── rag.py # retrieval + generation
├── notebooks/ # 01_eda, 02_prepare, 03_chunk_preview, 04_build_index, 05_build_golden
├── eval/ # golden_retrieval.jsonl, retrieval_eval, generation_eval_nli, generation_eval_completeness
├── tests/ # test_chunker, test_lsh
└── data/processed/ # embeddings.npy, chunks.pkl, index.pkl (в .gitignore)

text

## Быстрый запуск
```bash
git clone https://github.com/ehot-ha-tpa6e/RAG-agent.git
cd RAG-agent
python -m venv venv
# Windows: .\venv\Scripts\Activate.ps1
# Linux/macOS: source venv/bin/activate

pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt

# Положить data/raw/povarenok.csv
python notebooks/02_prepare.py
python notebooks/04_build_index.py

# CLI
python chat.py --demo --dtype bf16
# Streamlit
streamlit run app.py
Источники
Qwen2-1.5B-Instruct: https://huggingface.co/Qwen/Qwen2-1.5B-Instruct

multilingual-e5-small: https://huggingface.co/intfloat/multilingual-e5-small

LSH / SimHash: Charikar, 2002

NLI-faithfulness: Dziri et al., 2019; Honovich et al. (Q²), 2021

BertScore: Zhang et al., 2019