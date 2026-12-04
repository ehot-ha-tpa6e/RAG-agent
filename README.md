# 🍳 Кулинарный RAG-ассистент

Я сделал RAG-систему, которая отвечает на кулинарные вопросы по базе из **10 000 рецептов** с сайта «Поваренок.Ру». Всё реализовано **с нуля** — без LangChain-чанкеров, без готовых векторных БД, без LLM-судьи. Это моё решение домашнего задания курса «Глубинное обучение для текстовых данных» ФКН ВШЭ.

**Стек:** Qwen2-1.5B-Instruct + multilingual-e5-small + собственный LSH + Streamlit.

---

## 🚀 Быстрый старт

```bash
# 1. Клонировать
git clone https://github.com/ehot-ha-tpa6e/RAG-agent.git
cd RAG-agent

# 2. Установить зависимости
python -m venv venv
# Windows:
.\venv\Scripts\Activate.ps1
# Linux/macOS:
# source venv/bin/activate

pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt

# 3. Положить data/raw/povarenok.csv (датасет из ДЗ)

# 4. Подготовить данные и индекс (первый раз ~10-15 мин на CPU)
python notebooks/02_prepare.py
python notebooks/04_build_index.py

# 5. Запустить CLI или Streamlit
python chat.py --demo --dtype bf16
streamlit run app.py
🎯 Зачем здесь RAG: проверка без него
Прежде чем строить RAG, я проверил, как Qwen2-1.5B отвечает без доступа к базе рецептов:

bash
python chat.py --compare --dtype bf16
Что я увидел: без RAG модель галлюцинирует — придумывает пропорции («1 ст.л. соли»), иногда переключается на китайский или английский, путает ингредиенты. С RAG ответы становятся связными и опираются на реальные рецепты из базы.

Вывод: RAG для этой задачи не просто «улучшение», а необходимость. Без него Qwen2-1.5B на CPU нестабильна.

📋 Задание 1: LSH-поиск (src/lsh.py)
Я реализовал SimHash на случайных гиперплоскостях:

L хеш-таблиц × k гиперплоскостей на таблицу.

Хеш = k бит (1 если вектор по ту же сторону от гиперплоскости, что и нормаль).

Поиск: собираю кандидатов из всех L таблиц, переранжирую по косинусу.

Бенчмарк (tests/test_lsh.py):

dim	N	Recall@5 (vs brute-force)	Speedup
2	1 000	100%	0.78× (numpy BLAS съедает выигрыш)
384	5 000	100%	10.18×
На реальной размерности эмбеддингов мой LSH даёт 10-кратное ускорение без потери качества.

📋 Задание 2: рекурсивный чанкер (src/chunker.py)
Я написал собственный RecursiveCharacterTextSplitter:

Уровни: ["\n\n", "\n", " ", ""].

Overlap применяется только для [" ", ""] — чтобы не терять контекст при разрезании внутри абзаца.

chunk_size=800, overlap=400.

Результат на 10 000 рецептах:

18 760 чанков, средняя длина 708 символов.

Медиана длины combined-текста — 133 слова.

Корректно обрабатывает длинные рецепты (например, «Плов» → 33 чанка).

📋 Задание 3: векторная база данных (src/embedder.py + src/lsh.py)
Эмбеддинги: intfloat/multilingual-e5-small (dim=384), с префиксами query: / passage: (обязательно для E5).

Индекс: мой LSHIndex (L=16, k=8).

Кэширование: data/processed/{embeddings.npy, chunks.pkl, index.pkl} — сохраняю на диск, не пересчитываю при перезапуске.

Метрики retrieval на золотом сете (30 запросов):

Метрика	LSH	Brute-force	Δ
Recall@1	0.767	0.767	0
Recall@3	0.800	0.800	0
Recall@5	0.833	0.833	0
MRR	0.794	0.794	0
nDCG@5	0.801	0.801	0
Latency (ms)	30.8	31.8	−1.0
LSH не теряет качества относительно полного перебора и чуть быстрее.

Все 5 провалов Recall@5 — на ingredients-запросах («что можно сделать из X и Y»). Это ограничение разметки: в базе много рецептов с этими ингредиентами, а в golden set размечен один эталон.

📋 Задание 4: формирование контекста и генерация (src/rag.py)
Промпт:

System prompt с few-shot примером (блины) и жёстким указанием «отвечать ТОЛЬКО на русском».

User-сообщение: «используй ТОЛЬКО контекст, выбери ОДИН рецепт, не смешивай».

В контексте — top-3 чанка с названием и ингредиентами.

Пост-обработка: _clean_chunk (чистка артефактов парсинга) + _dedupe_lines (удаление повторов).

Гиперпараметры: do_sample=True, temperature=0.3, top_p=0.9, max_new_tokens=400.

Примеры работы (python chat.py --demo --dtype bf16)
Пример 1 — «Как приготовить борщ?» (удачный):

text
Борщ с жёлтыми помидорами:

1. Морковь и красные помидоры крупной теркой нарезать.
2. Болгарский перец на крупной терке тертый.
3. Свеклу нарезать на пластинки.
...
9. Подавать горячим.
Пример 2 — «Что можно сделать из курицы и ананаса?» (неудачный — короткий):

text
Салат-коктейль с курицей и ананасом.
Пример 3 — «Дай рецепт пасты карбонара» (удачный):

text
Рецепт пасты карбонара:
1. Подготовка ингредиентов: Макароны 200 гр, Бекон 100 гр, Лук 1 шт, ...
2. Подготовка бекона: ...
8. Сборка пасты: ...
📋 Задание 5: анализ качества
Преимущества моего решения:

Полностью локальное (CPU, без API-ключей).

LSH-поиск без потери качества относительно полного перебора.

Всё написано с нуля — контроль над каждой компонентой.

Ограничения Qwen2-1.5B на CPU:

Склонна к дегенеративным повторам при do_sample=True, temperature<0.5 — лечится пост-фильтром.

Иногда копирует маркеры промпта (исправлено в _clean_chunk).

Может «залипать» на заголовке рецепта, если retrieved-чанк начинается с названия.

Склонна к галлюцинациям в узких доменах (шоколадные десерты).

Без RAG — переключается на китайский/английский.

Как улучшить в проде:

Qwen2-7B (GPU) — качества в 3-5 раз выше.

top_k=1 для recipe-запросов — меньше «смешивания» рецептов.

Гибридный retrieval (BM25 + LSH) — +5-10% Recall на ingredients.

Больше golden set (100+ запросов) для статзначимости.

📊 Метрики генерации (мои дополнения)
Без LLM-as-judge (по требованиям академической строгости) — использую NLI и BertScore.

Faithfulness через NLI (10 запросов)
Для каждого claim в ответе проверяю NLI-моделью (MoritzLaurer/multilingual-MiniLMv2-L6-mnli-xnli), следует ли он из retrieved-контекста.

Метрика	RAG	Baseline (без RAG)	Δ
Faithfulness	0.800	0.574	+0.226
Completeness через BertScore (10 запросов)
Сравниваю ответ с эталонным рецептом (bert-base-multilingual-cased):

Метрика	RAG	Baseline	Δ
Completeness (F1)	0.750	0.642	+0.109
No-answer rate	1/10	0/10	—
Честные ограничения метрик:

NLI ловит случайные совпадения ингредиентов → завышает baseline.

BertScore не различает no-answer.

Стохастичность do_sample=True → no-answer rate 1-2 из 10 между прогонами.

Вывод: RAG значимо лучше по обеим метрикам, но абсолютные числа ограничены Qwen2-1.5B.

💬 Streamlit UI (app.py)
Я сделал чат-интерфейс с двумя режимами:

RAG — retrieval + Qwen2-1.5B (основной).

Retrieval only — только топ-3 чанка без генерации (мгновенно).

История чата сохраняется в st.session_state — это моя упрощённая реализация бонуса «история» из ДЗ (без переформулировки запроса, но с сохранением контекста сессии).

https://docs/screenshot.png

🧪 Экспериментальная агентная надстройка
В репозитории также есть src/agent.py, src/tools.py, chat_agent.py — LangGraph-агент с tools: rag_search и calculator. Классификатор rule-based + LLM-fallback.

Статус: работает, но ограничен Qwen2-1.5B — модель плохо тянет нативный tool-calling и промпт-классификацию, часто путает типы запросов. В основном README не включён в демо, оставлен как эксперимент.

📁 Структура проекта
text
├── app.py                  # Streamlit UI
├── chat.py                 # CLI (RAG / compare / retrieval only)
├── chat_agent.py           # CLI агента (эксперимент)
├── src/
│   ├── chunker.py          # Задание 2 — рекурсивный чанкер
│   ├── lsh.py              # Задание 1 — LSH
│   ├── embedder.py         # E5-small
│   ├── rag.py              # Задание 4 — retrieval + generation
│   ├── tools.py            # rag_search + calculator
│   └── agent.py            # LangGraph (эксперимент)
├── notebooks/
│   ├── 01_eda.py
│   ├── 02_prepare.py
│   ├── 03_chunk_preview.py
│   ├── 04_build_index.py
│   └── 05_build_golden.py
├── eval/
│   ├── golden_retrieval.jsonl
│   ├── retrieval_eval.py
│   ├── generation_eval_nli.py
│   ├── generation_eval_completeness.py
│   └── *_report.json
├── tests/
│   ├── test_chunker.py
│   ├── test_lsh.py
│   └── test_tools.py
└── data/processed/         # embeddings.npy, chunks.pkl, index.pkl (в .gitignore)
📚 Источники
Qwen2-1.5B-Instruct: https://huggingface.co/Qwen/Qwen2-1.5B-Instruct

multilingual-e5-small: https://huggingface.co/intfloat/multilingual-e5-small

LSH / SimHash: Charikar, 2002

NLI-faithfulness: Dziri et al., 2019; Honovich et al. (Q²), 2021

BertScore: Zhang et al., 2019