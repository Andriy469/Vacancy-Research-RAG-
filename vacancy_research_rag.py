import json
import os
import operator
import time
import random
from pathlib import Path
from typing import Annotated, Any, TypedDict

from dotenv import load_dotenv
from pymongo import MongoClient
from langchain_groq import ChatGroq
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.graph import StateGraph, START, END
from langgraph.types import Send


# ---------------------------------------------------------------------
# Налаштування
# ---------------------------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")

MONGODB_URI = os.getenv("MONGODB_URI")
GROQ_API_KEY = os.getenv("GROQ_API_KEY")

DATABASE_NAME = "vacancy_research"
COLLECTION_NAME = "vacancy_chunks"
VECTOR_INDEX_NAME = "vacancy_vector_index"
EMBEDDING_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
TOP_K = int(os.getenv("RAG_TOP_K", "3"))
QUALITY_THRESHOLD = int(os.getenv("RAG_QUALITY_THRESHOLD", "75"))
MAX_ITERATIONS = int(os.getenv("RAG_MAX_ITERATIONS", "3"))
MODEL_NAME = os.getenv("GROQ_MODEL", "openai/gpt-oss-20b")
HALLUCINATION_MODEL_NAME = os.getenv(
    "HALLUCINATION_MODEL", "openai/gpt-oss-120b"
)

# Обмеження контексту для незалежної перевірки. Це допомагає вкладатися
# у TPM-ліміт Groq, не передаючи повторно всі довгі тексти вакансій.
VERIFY_MAX_TASKS = int(os.getenv("RAG_VERIFY_MAX_TASKS", "2"))
VERIFY_SOURCES_PER_TASK = int(os.getenv("RAG_VERIFY_SOURCES_PER_TASK", "1"))
VERIFY_SOURCE_TEXT_CHARS = int(os.getenv("RAG_VERIFY_SOURCE_TEXT_CHARS", "40"))
VERIFY_AGENT_ANSWER_CHARS = int(os.getenv("RAG_VERIFY_AGENT_ANSWER_CHARS", "60"))

if HALLUCINATION_MODEL_NAME == "llama-3.3-70b-versatile":
    print(
        "[Налаштування] Модель llama-3.3-70b-versatile більше не доступна. "
        "Використовуємо openai/gpt-oss-120b для перевірки."
    )
    HALLUCINATION_MODEL_NAME = "openai/gpt-oss-120b"

if not MONGODB_URI:
    raise RuntimeError("Не знайдено MONGODB_URI у файлі .env")
if not GROQ_API_KEY:
    raise RuntimeError("Не знайдено GROQ_API_KEY у файлі .env")

# Ініціалізуються один раз, а не при кожному запиті.
mongo_client = MongoClient(MONGODB_URI, serverSelectionTimeoutMS=10000)
mongo_client.admin.command("ping")
chunks_collection = mongo_client[DATABASE_NAME][COLLECTION_NAME]

embeddings = HuggingFaceEmbeddings(
    model_name=EMBEDDING_MODEL,
    model_kwargs={"device": "cpu"},
    encode_kwargs={"normalize_embeddings": True},
)

llm = ChatGroq(
    model=MODEL_NAME,
    temperature=0,
    api_key=GROQ_API_KEY,
)

# Модель для незалежної перевірки фінальної відповіді.
hallucination_llm = ChatGroq(
    model=HALLUCINATION_MODEL_NAME,
    temperature=0,
    model_kwargs={
        "response_format": {"type": "json_object"}
    },
    api_key=GROQ_API_KEY,
)


# ---------------------------------------------------------------------
# Стан графа
# ---------------------------------------------------------------------

def merge_result_maps(
    left: dict[str, dict[str, Any]] | None,
    right: dict[str, dict[str, Any]] | None,
) -> dict[str, dict[str, Any]]:
    """Об'єднує результати паралельних RAG-вузлів без втрати попередніх ітерацій."""
    return {**(left or {}), **(right or {})}


class GraphState(TypedDict, total=False):
    user_query: str
    subqueries: list[str]
    iteration: int
    quality_score: int
    quality_reason: str
    results_by_key: Annotated[dict[str, dict[str, Any]], merge_result_maps]
    final_answer: str
    verified_answer: str
    hallucination_check: str
    hallucination_issues: list[str]
    hallucination_reason: str
    stop_reason: str


class RagTask(TypedDict):
    user_query: str
    query: str
    iteration: int
    task_index: int


# ---------------------------------------------------------------------
# Допоміжні функції LLM та JSON
# ---------------------------------------------------------------------

def llm_text(system_prompt: str, user_prompt: str, model=None) -> str:
    """LLM-виклик"""
    max_retries = 3
    for attempt in range(max_retries + 1):
        try:
            response = (model or llm).invoke([
                SystemMessage(content=system_prompt),
                HumanMessage(content=user_prompt),
            ])
            break
        except Exception as error:
            status_code = getattr(error, "status_code", None)
            message = str(error).lower()
            is_rate_limit = status_code == 429 or "rate_limit_exceeded" in message
            if not is_rate_limit or attempt >= max_retries:
                raise
            delay = min(2 ** attempt, 8) + random.uniform(0.1, 0.5)
            print(f"[Groq] Ліміт 429. Повтор через {delay:.1f} с "
                  f"({attempt + 1}/{max_retries})")
            time.sleep(delay)
    content = response.content
    if isinstance(content, list):
        return "\n".join(
            part.get("text", "") if isinstance(part, dict) else str(part)
            for part in content
        ).strip()
    return str(content).strip()


def parse_json_object(text: str) -> dict[str, Any]:
    """Дістає JSON-об'єкт"""
    cleaned = text.strip()
    if cleaned.startswith("```"):
        cleaned = cleaned.split("\n", 1)[-1]
        if cleaned.endswith("```"):
            cleaned = cleaned[:-3]
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start == -1 or end == -1:
        raise ValueError(f"Модель не повернула JSON-об'єкт: {text}")
    return json.loads(cleaned[start:end + 1])


# ---------------------------------------------------------------------
# Вузол 1: декомпозиція запиту
# ---------------------------------------------------------------------

def decompose_query(state: GraphState) -> dict[str, Any]:
    prompt = f"""
Запит користувача:
{state['user_query']}

Розбий його на 2–5 незалежних, конкретних підзапитів, які можна окремо
перевірити пошуком у базі вакансій. Збережи важливі обмеження користувача:
посаду, рівень досвіду, технології, зарплату, формат і місце роботи.
Не додавай вимог, яких користувач не задавав.
Якщо запит простий, створи 1–2 підзапити.
Поверни тільки JSON такого вигляду:
{{"subqueries": ["підзапит 1", "підзапит 2"]}}
"""
    data = parse_json_object(llm_text(
        "Ти агент декомпозиції запитів для пошуку вакансій. Відповідай українською.",
        prompt,
    ))
    queries = data.get("subqueries", [])
    if not isinstance(queries, list):
        queries = []
    queries = [str(q).strip() for q in queries if str(q).strip()]
    if not queries:
        queries = [state["user_query"]]
    print(f"\n[Декомпозиція] Знайдено {len(queries)} підзапитів: {queries}")
    return {
        "subqueries": queries[:5],
        "iteration": 0,
        "quality_score": 0,
        "quality_reason": "",
        "results_by_key": {},
    }


# ---------------------------------------------------------------------
# Вузол 2: диспетчеризація паралельних RAG-задач через Send
# ---------------------------------------------------------------------

def dispatch_rag(state: GraphState):
    queries = state.get("subqueries") or [state["user_query"]]
    iteration = state.get("iteration", 0)
    return [
        Send(
            "rag_worker",
            {
                "user_query": state["user_query"],
                "query": query,
                "iteration": iteration,
                "task_index": index,
            },
        )
        for index, query in enumerate(queries)
    ]


# ---------------------------------------------------------------------
# RAG-працівник: векторний пошук + окремий виклик LLM
# ---------------------------------------------------------------------

def semantic_search(query: str, top_k: int = TOP_K) -> list[dict[str, Any]]:
    vector = embeddings.embed_query(query)
    pipeline = [
        {
            "$vectorSearch": {
                "index": VECTOR_INDEX_NAME,
                "path": "embedding",
                "queryVector": vector,
                "numCandidates": max(top_k * 20, 100),
                "limit": top_k,
            }
        },
        {
            "$project": {
                "_id": 0,
                "vacancy_id": 1,
                "source": 1,
                "source_id": 1,
                "text": 1,
                "metadata": 1,
                "score": {"$meta": "vectorSearchScore"},
            }
        },
    ]
    return list(chunks_collection.aggregate(pipeline))

def rag_worker(task: RagTask) -> dict[str, Any]:
    query = task["query"]
    try:
        documents = semantic_search(query)
        if not documents:
            answer = "За цим підзапитом у базі не знайдено відповідних фрагментів вакансій."
            sources = []
        else:
            context_parts = []
            sources = []
            for index, doc in enumerate(documents, start=1):
                metadata = doc.get("metadata") or {}
                context_parts.append(
                    f"[Фрагмент {index}]\n"
                    f"Джерело: {doc.get('source', 'невідомо')}\n"
                    f"Назва вакансії: {metadata.get('title', 'не вказано')}\n"
                    f"Компанія: {metadata.get('company', 'не вказано')}\n"
                    f"URL: {metadata.get('url') or metadata.get('source_url') or 'не вказано'}\n"
                    f"Текст: {doc.get('text', '')[:700]}"
                )
                sources.append({
                    "source": doc.get("source", "невідомо"),
                    "title": metadata.get("title", "не вказано"),
                    "company": metadata.get("company", "не вказано"),
                    "url": metadata.get("url") or metadata.get("source_url") or "",
                    "similarity": doc.get("score"),
                    "text": doc.get("text", ""),
                })

            answer = llm_text(
                "Ти RAG-агент з аналізу вакансій. Відповідай українською. "
                "Використовуй лише наданий контекст і не вигадуй фактів.",
                f"""
Початковий запит користувача:
{task['user_query']}

Поточний підзапит:
{query}

Знайдені фрагменти вакансій:
{chr(10).join(context_parts)}

Дай конкретну відповідь на підзапит. Вказуй лише факти, які є у фрагментах.
Якщо інформації недостатньо, прямо скажи про це.
""",
            )

        key = f"{task['iteration']}_{task['task_index']}"
        print(f"\n[RAG] Ітерація {task['iteration'] + 1}, запит: {query}")
        return {
            "results_by_key": {
                key: {
                    "iteration": task["iteration"],
                    "query": query,
                    "answer": answer,
                    "sources": sources,
                }
            }
        }
    except Exception as error:
        print(f"[RAG] Помилка для запиту '{query}': {error}")
        key = f"{task['iteration']}_{task['task_index']}"
        return {
            "results_by_key": {
                key: {
                    "iteration": task["iteration"],
                    "query": query,
                    "answer": f"Помилка під час пошуку: {error}",
                    "sources": [],
                }
            }
        }


# ---------------------------------------------------------------------
# Вузол 3: оцінювання якості результатів
# ---------------------------------------------------------------------

def evaluate_results(state: GraphState) -> dict[str, Any]:
    current_iteration = state.get("iteration", 0)
    results = [
        item for item in state.get("results_by_key", {}).values()
        if item.get("iteration", 0) == current_iteration
    ]

    if not results:
        return {
            "quality_score": 0,
            "quality_reason": "Не отримано результатів від RAG-працівників.",
        }

    compact_results = []
    for index, item in enumerate(results, start=1):
        source_lines = []
        for source in item.get("sources", []):
            source_lines.append(
                f"- {source.get('title', '')} | {source.get('company', '')} "
                f"| similarity={source.get('similarity')}"
            )
        compact_results.append(
            f"""
Результат {index}
Підзапит: {item.get('query', '')}
Відповідь агента: {item.get('answer', '')[:700]}
Джерела:
{chr(10).join(source_lines)}
"""
        )

    prompt = f"""
Початковий запит користувача:
{state['user_query']}

Результати поточної ітерації:
{chr(10).join(compact_results)}

Оціни якість результатів від 0 до 100 за критеріями:
- відповідність початковому запиту;
- релевантність знайдених вакансій;
- достатність інформації;
- покриття вимог користувача;
- узгодженість відповідей із джерелами.

Не оцінюй якість лише за кількістю результатів. Якщо результати не відповідають
запиту або важливі вимоги не покриті, постав низьку оцінку.

Поверни лише JSON:
{{
  "score": 0,
  "reason": "коротке пояснення оцінки"
}}
"""
    try:
        data = parse_json_object(llm_text(
            "Ти незалежний оцінювач якості пошуку вакансій. Відповідай українською.",
            prompt,
        ))
        score = max(0, min(100, int(data.get("score", 0))))
        reason = str(data.get("reason", ""))
    except Exception as error:
        score = 0
        reason = f"Не вдалося оцінити результати: {error}"

    print(f"\n[Оцінювання] Якість: {score}/100 — {reason}")
    return {
        "quality_score": score,
        "quality_reason": reason,
    }


# ---------------------------------------------------------------------
# Вузол 4: покращення пошукових запитів
# ---------------------------------------------------------------------

def refine_queries(state: GraphState) -> dict[str, Any]:
    current_iteration = state.get("iteration", 0)
    results = [
        item for item in state.get("results_by_key", {}).values()
        if item.get("iteration", 0) == current_iteration
    ]

    result_summary = []
    for item in results:
        result_summary.append(
            f"""
Підзапит: {item.get('query', '')}
Відповідь: {item.get('answer', '')[:500]}
"""
        )

    prompt = f"""
Початковий запит користувача:
{state['user_query']}

Поточні пошукові запити:
{json.dumps(state.get('subqueries', []), ensure_ascii=False)}

Оцінка якості:
{state.get('quality_score', 0)}/100

Причина оцінки:
{state.get('quality_reason', '')}

Результати поточної ітерації:
{chr(10).join(result_summary)}

Покращи пошукові запити, щоб наступний пошук був релевантнішим.
Збережи всі обмеження користувача: посаду, рівень, технології, зарплату,
формат роботи та місце. Не додавай вимог, яких користувач не задавав.
Створи від 1 до 5 конкретних підзапитів.

Поверни лише JSON:
{{
  "subqueries": ["новий запит 1", "новий запит 2"]
}}
"""
    try:
        data = parse_json_object(llm_text(
            "Ти агент оптимізації пошукових запитів RAG-системи. Відповідай українською.",
            prompt,
        ))
        queries = data.get("subqueries", [])
        if not isinstance(queries, list):
            queries = []
        queries = [str(q).strip() for q in queries if str(q).strip()]
        if not queries:
            queries = state.get("subqueries", [state["user_query"]])
    except Exception as error:
        print(f"[Refine] Не вдалося покращити запити: {error}")
        queries = state.get("subqueries", [state["user_query"]])

    next_iteration = current_iteration + 1
    print(f"\n[Refine] Перехід до ітерації {next_iteration + 1}: {queries[:5]}")
    return {
        "subqueries": queries[:5],
        "iteration": next_iteration,
    }


# ---------------------------------------------------------------------
# Умова переходу після оцінювання
# ---------------------------------------------------------------------

def choose_after_evaluation(state: GraphState) -> str:
    score = state.get("quality_score", 0)
    iteration = state.get("iteration", 0)

    if score >= QUALITY_THRESHOLD:
        return "final_answer"

    if iteration + 1 >= MAX_ITERATIONS:
        return "final_answer"

    return "refine_queries"

# ---------------------------------------------------------------------
# Вузол 5: формування фінальної відповіді
# ---------------------------------------------------------------------

def generate_final_answer(state: GraphState) -> dict[str, Any]:
    all_results = list(state.get("results_by_key", {}).values())

    if not all_results:
        return {
            "final_answer": "Не вдалося знайти відповідні вакансії у базі даних."
        }

    compact_results = []
    for index, item in enumerate(all_results, start=1):
        source_lines = []
        for source in item.get("sources", [])[:3]:
            source_lines.append(
                f"- Назва: {source.get('title', 'не вказано')}\n"
                f"  Компанія: {source.get('company', 'не вказано')}\n"
                f"  URL: {source.get('url', '')}\n"
                f"  Релевантність: {source.get('similarity')}"
            )
        compact_results.append(
            f"""
Результат {index} (ітерація {item.get('iteration', 0) + 1})
Підзапит: {item.get('query', '')}
Відповідь RAG-агента:
{item.get('answer', '')}
Джерела:
{chr(10).join(source_lines)}
"""
        )

    prompt = f"""
Початковий запит користувача:
{state['user_query']}

Загальна оцінка якості останнього пошуку:
{state.get('quality_score', 0)}/100
Причина оцінки:
{state.get('quality_reason', '')}

Результати всіх ітерацій пошуку:
{chr(10).join(compact_results)}

Сформуй цілісну, структуровану відповідь українською мовою.

Вимоги:
1. Використовуй лише факти, які містяться у результатах і джерелах.
2. Не вигадуй вакансії, компанії, зарплати, технології, вимоги чи посилання.
3. Об'єднуй дублікати вакансій.
4. Для кожної знайденої вакансії вкажи назву, компанію та посилання, якщо вони є.
5. Поясни, наскільки знайдені вакансії відповідають запиту.
6. Якщо інформації про зарплату, досвід або формат роботи немає, так і зазнач.
7. Якщо результати неповні або нерелевантні, чесно попередь про це.
8. Не приховуй суперечності між джерелами.

Зроби відповідь зручною для читання: заголовки, списки та короткий висновок.
"""
    answer = llm_text(
        "Ти фінальний агент RAG-системи для дослідження вакансій. "
        "Створюй точні відповіді українською мовою, не вигадуй фактів.",
        prompt,
    )
    print("\n[Фінальна відповідь] Відповідь сформовано.")
    return {"final_answer": answer}


# ---------------------------------------------------------------------
# Вузол 6: незалежна перевірка фінальної відповіді на галюцинації
# ---------------------------------------------------------------------

def verify_final_answer(state: GraphState) -> dict[str, Any]:
    """Перевіряє фінальну відповідь окремою моделлю на основі стислого контексту."""

    all_results = list(state.get("results_by_key", {}).values())
    all_results.sort(key=lambda item: item.get("iteration", 0))

    selected_results = all_results[-VERIFY_MAX_TASKS:]
    compact_context = []

    for item in selected_results:
        sources = item.get("sources", [])
        sources = sorted(
            sources,
            key=lambda source: float(source.get("similarity") or 0),
            reverse=True,
        )[:VERIFY_SOURCES_PER_TASK]

        compact_sources = []
        for source in sources:
            compact_sources.append({
                "title": str(source.get("title", ""))[:150],
                "company": str(source.get("company", ""))[:100],
                "source": str(source.get("source", ""))[:100],
                "url": str(source.get("url", ""))[:300],
                "similarity": source.get("similarity"),
                "evidence": str(source.get("text", ""))[:VERIFY_SOURCE_TEXT_CHARS],
            })

        compact_context.append({
            "iteration": item.get("iteration", 0) + 1,
            "query": str(item.get("query", ""))[:250],
            "agent_answer": str(item.get("answer", ""))[:VERIFY_AGENT_ANSWER_CHARS],
            "sources": compact_sources,
        })

    prompt = f"""
ПОЧАТКОВИЙ ЗАПИТ КОРИСТУВАЧА:
{state.get('user_query', '')}

КОМПАКТНИЙ ДОКАЗОВИЙ КОНТЕКСТ ПОШУКУ З УСІХ ІТЕРАЦІЙ:
{json.dumps(compact_context, ensure_ascii=False, default=str)}

ФІНАЛЬНА ВІДПОВІДЬ, ЯКУ ПОТРІБНО ПЕРЕВІРИТИ:
{state.get('final_answer', '')}

Перевір фінальну відповідь незалежно та критично:
1. Чи підтверджуються фактичні твердження наведеними фрагментами та метаданими?
2. Чи немає суперечностей між відповіддю та джерелами або між її частинами?
3. Чи не вигадані назви компаній, посад, зарплати, вимоги, URL та інші деталі?
4. Чи правильно передані обмеження й невизначеність джерел?
5. Чи відповідає результат початковому запиту?

Увага: контекст навмисно скорочений для дотримання ліміту токенів. Не роби
висновків про деталі, яких немає в переданих доказах. Якщо твердження не
підтверджується наданими даними, познач його як непідтверджене або прибери.
Не додавай нових фактів. Якщо проблем немає, поверни початкову відповідь.

Поверни лише JSON такого вигляду:
{{
  "status": "passed" або "corrected",
  "reason": "короткий висновок перевірки",
  "issues": ["виявлена проблема 1"],
  "corrected_answer": "перевірена або виправлена фінальна відповідь"
}}
"""
    try:
        data = parse_json_object(llm_text(
            "Ти незалежний аудитор достовірності RAG-відповідей. "
            "Твоя задача — знаходити галюцинації та суперечності. "
            "Будь суворим, спирайся лише на надані докази й відповідай українською.",
            prompt,
            model=hallucination_llm,
        ))
        status = str(data.get("status", "corrected")).lower()
        if status not in {"passed", "corrected"}:
            status = "corrected"
        issues = data.get("issues", [])
        if not isinstance(issues, list):
            issues = [str(issues)]
        verified_answer = str(data.get("corrected_answer") or state.get("final_answer", ""))
        reason = str(data.get("reason", "Перевірку завершено."))
    except Exception as error:
        status = "unavailable"
        issues = [f"Не вдалося виконати незалежну перевірку: {error}"]
        verified_answer = state.get("final_answer", "")
        reason = "Перевірка на галюцинації недоступна; показано початкову відповідь."

    print(f"\n[Перевірка галюцинацій] Статус: {status} — {reason}")
    return {
        "verified_answer": verified_answer,
        "hallucination_check": status,
        "hallucination_issues": [str(issue) for issue in issues],
        "hallucination_reason": reason,
    }

# ---------------------------------------------------------------------
# Побудова графа
# ---------------------------------------------------------------------

def build_graph():
    graph = StateGraph(GraphState)
    graph.add_node("decompose_query", decompose_query)
    graph.add_node("dispatch_rag", lambda state: {})
    graph.add_node("rag_worker", rag_worker)
    graph.add_node("evaluate_results", evaluate_results)
    graph.add_node("refine_queries", refine_queries)
    graph.add_node("generate_final_answer", generate_final_answer)
    graph.add_node("verify_final_answer", verify_final_answer)

    graph.add_edge(START, "decompose_query")
    graph.add_edge("decompose_query", "dispatch_rag")
    graph.add_conditional_edges("dispatch_rag", dispatch_rag, ["rag_worker"])
    graph.add_edge("rag_worker", "evaluate_results")
    graph.add_conditional_edges(
        "evaluate_results",
        choose_after_evaluation,
        {
            "refine_queries": "refine_queries",
            "final_answer": "generate_final_answer",
        },
    )
    graph.add_edge("refine_queries", "dispatch_rag")
    graph.add_edge("generate_final_answer", "verify_final_answer")
    graph.add_edge("verify_final_answer", END)
    return graph.compile()


def run_streamlit():
    """Вебінтерфейс для системи пошуку та аналізу вакансій."""
    import streamlit as st

    st.set_page_config(page_title="Vacancy Research AI", layout="wide")
    st.title("Vacancy Research AI")
    st.caption("Інтелектуальний пошук вакансій: RAG, паралельні агенти та незалежна перевірка відповіді")

    with st.sidebar:
        st.header("Налаштування системи")
        st.markdown(f"**Основна модель:** `{MODEL_NAME}`")
        st.markdown(f"**Модель перевірки:** `{HALLUCINATION_MODEL_NAME}`")
        st.markdown(f"**Поріг якості:** {QUALITY_THRESHOLD}/100")
        st.markdown(f"**Максимум ітерацій:** {MAX_ITERATIONS}")
        st.markdown(f"**Фрагментів на запит:** {TOP_K}")
        st.divider()
        st.info("Введіть запит. Система знайде вакансії, узагальнить результати та перевірить відповідь.")
        if st.button("Очистити історію чату", use_container_width=True):
            st.session_state.messages = []
            st.rerun()

    @st.cache_resource
    def get_graph():
        return build_graph()

    if "messages" not in st.session_state:
        st.session_state.messages = []

    def show_details(details):
        with st.expander("Перевірка достовірності та джерела"):
            status = details.get("hallucination_check", "unavailable")
            if status == "passed":
                st.success("Перевірку на галюцинації пройдено.")
            elif status == "corrected":
                st.warning("Відповідь перевірено та скориговано.")
            else:
                st.error("Незалежна перевірка не виконана.")
            st.write(details.get("hallucination_reason", ""))
            issues = details.get("hallucination_issues", [])
            if issues:
                st.markdown("**Виявлені зауваження:**")
                for issue in issues:
                    st.markdown(f"- {issue}")
            st.markdown(f"**Оцінка якості RAG:** {details.get('quality_score', 0)}/100")
            st.markdown(f"**Ітерацій:** {details.get('iterations', 1)}")
            sources = details.get("sources", [])
            if sources:
                st.markdown("**Використані вакансії:**")
                seen = set()
                for source in sources:
                    url = source.get("url", "")
                    title = source.get("title", "Вакансія без назви")
                    company = source.get("company", "Компанія не вказана")
                    key = (title, company, url)
                    if key in seen:
                        continue
                    seen.add(key)
                    line = f"- **{title}** — {company}"
                    if url:
                        line += f" ([відкрити]({url}))"
                    st.markdown(line)

    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            if message["role"] == "assistant" and message.get("details"):
                show_details(message["details"])

    user_query = st.chat_input("Наприклад: Знайди Python Developer вакансії рівня Junior у віддаленому форматі")
    if user_query:
        st.session_state.messages.append({"role": "user", "content": user_query})
        with st.chat_message("user"):
            st.markdown(user_query)

        with st.chat_message("assistant"):
            progress = st.status("Обробка запиту...", expanded=True)
            try:
                progress.write("1. Декомпозиція запиту")
                progress.write("2. Паралельний пошук у векторній базі")
                progress.write("3. Оцінювання та уточнення результатів")
                progress.write("4. Формування фінальної відповіді")
                progress.write("5. Незалежна перевірка на галюцинації")
                result = get_graph().invoke(
                    {"user_query": user_query, "results_by_key": {}, "iteration": 0},
                    config={"recursion_limit": max(25, MAX_ITERATIONS * 8 + 10)},
                )
                answer = result.get("verified_answer") or result.get("final_answer", "Відповідь не сформовано.")
                progress.update(label="Аналіз завершено", state="complete", expanded=False)
                st.markdown(answer)

                check = result.get("hallucination_check", "unavailable")
                if check == "passed":
                    st.success("Відповідь пройшла перевірку на галюцинації.")
                elif check == "corrected":
                    st.warning("Перевіряльна модель знайшла проблеми та скоригувала відповідь.")
                else:
                    st.error("Перевірка недоступна. Відповідь потребує ручної перевірки.")

                sources = [
                    source
                    for item in result.get("results_by_key", {}).values()
                    for source in item.get("sources", [])
                ]
                details = {
                    "hallucination_check": check,
                    "hallucination_reason": result.get("hallucination_reason", ""),
                    "hallucination_issues": result.get("hallucination_issues", []),
                    "quality_score": result.get("quality_score", 0),
                    "iterations": result.get("iteration", 0) + 1,
                    "sources": sources,
                }
                show_details(details)
                st.session_state.messages.append({"role": "assistant", "content": answer, "details": details})
            except Exception as error:
                progress.update(label="Сталася помилка", state="error")
                st.error(f"Не вдалося обробити запит: {error}")


def main():
    run_streamlit()


if __name__ == "__main__":
    main()