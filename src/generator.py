"""
Генерація відповіді за знайденими анотаціями: answer() — спільний контракт команди.

    from src.generator import answer
    result = answer("How can sensor networks save battery?", k=5, model="qwen3:4b-instruct",
                    use_rag=True, hyde=False, rerank=True)
    result["answer"], result["sources"]

Крім обов'язкових ключів answer і sources, результат містить:
refused, refusal_reason, confidence ("high" / "uncertain" / "low"), relevance,
claims (перевірка цитат), supported_ratio, citations_checked, timings, config,
hyde_passage, search_query (англійський переклад неанглійського питання).
"""
import re
from functools import partial

from .citations import supported_ratio, verify_citations
from .corpus import abstract_of
from .llm import default_model, generate
from .timings import Timings
from .query import confidence, language, load_thresholds, retrieve
from .retriever import get_retriever

# --- Промпти й налаштування -------------------------------------------------

MAX_SOURCE_CHARS = 1500  # ~350 токенів на анотацію: вистачає майже для всіх анотацій arXiv
NOT_FOUND = "NOT_FOUND"
# Модель інколи відмовляє словами замість NOT_FOUND: «The provided sources do not explain…».
_DECLINE = re.compile(r"^\W*(the\s+)?(provided\s+|given\s+)?(sources|abstracts|papers)\s+do\s+not\b"
                      r"|^\W*(надані\s+)?джерела\s+не\b", re.IGNORECASE)

SYSTEM_RAG = """You are a research assistant that answers questions using arXiv paper abstracts.
Rules:
- Use ONLY the numbered sources below. Do not use outside knowledge.
- After every sentence with a factual claim, cite its sources as [1], [2] or [1][3].
- Cite only numbers that exist in the sources list.
- {length}
- Answer in the same language as the question.
- If the sources do not contain the answer, reply with exactly {not_found} and nothing else."""

SYSTEM_PLAIN = """You are a research assistant. Answer the question {length}
in the same language as the question."""

# Формат відповіді: інструкція про довжину для RAG і без RAG та ліміт токенів генерації.
STYLES = {
    "short": {"rag": "Be concise: 2-6 sentences.", "plain": "concisely (2-6 sentences)", "max_tokens": 768},
    "detailed": {"rag": "Give a detailed answer of 6-10 sentences: explain what each relevant source "
                        "proposes or finds, and how the sources differ or complement each other.",
                 "plain": "in detail (6-10 sentences)", "max_tokens": 1280},
}

REFUSAL = {
    "uk": "У корпусі немає статей, які відповідають на це питання.",
    "en": "The corpus has no papers that answer this question.",
}

# Значення refusal_reason: за ними cli.py і app.py вибирають, що показати користувачеві.
REFUSED_BY_THRESHOLD = "low_score"
REFUSED_BY_LLM = "llm"


# --- Побудова промпту -------------------------------------------------------

def build_context(sources: list[dict]) -> str:
    blocks = []
    for n, s in enumerate(sources, 1):
        abstract = abstract_of(s)
        if len(abstract) > MAX_SOURCE_CHARS:
            abstract = abstract[:MAX_SOURCE_CHARS] + "…"
        blocks.append(f"Source [{n}]\nTitle: {s['title']}\nAbstract: {abstract}")
    return "\n\n".join(blocks)


def build_prompt(query: str, sources: list[dict]) -> str:
    # Явна вимога писати своїми словами: інакше qwen3:0.6b копіює шапки джерел у відповідь.
    return (f"{build_context(sources)}\n\nQuestion: {query}\n\n"
            f"Write the answer in your own words, citing sources like [1]. "
            f"If the sources do not answer the question, reply {NOT_FOUND}.")


def is_refusal(text: str) -> bool:
    """Модель не відповіла: порожній текст, слово NOT_FOUND або фраза «The sources do not…»."""
    return not text.strip() or NOT_FOUND in text.upper() or bool(_DECLINE.search(text))


# --- Кроки answer() ---------------------------------------------------------

def _validate(query: str, style: str) -> None:
    if not isinstance(query, str) or not query.strip():
        raise ValueError("Питання має бути непорожнім рядком.")
    if style not in STYLES:
        raise ValueError(f"Невідомий формат відповіді {style!r}, можливі: {', '.join(STYLES)}.")
    

def _new_result(config: dict, timings: Timings) -> dict:
    """Порожній результат з усіма ключами, щоб cli.py і app.py не перевіряли їх наявність."""
    return {
        "answer": "", "sources": [], "refused": False, "refusal_reason": None,
        "confidence": None, "relevance": None,
        "claims": [], "supported_ratio": None, "citations_checked": False,
        "hyde_passage": None, "search_query": None,
        "timings": timings, "config": config,
    }


def _source_record(n: int, hit: dict) -> dict:
    return {"n": n, **hit, "url": f"https://arxiv.org/abs/{hit['arxiv_id']}"}


def _refuse(result: dict, lang: str, reason: str) -> dict:
    """Замінює відповідь стандартною відмовою мовою питання."""
    result.update(answer=REFUSAL[lang], refused=True, refusal_reason=reason)
    return result


def _answer_without_rag(result: dict, query: str, fmt: dict, model: str) -> dict:
    """Бейзлайн для порівняння: питання йде в LLM без пошуку й без джерел."""
    with result["timings"].stage("llm"):
        result["answer"] = generate(query, system=SYSTEM_PLAIN.format(length=fmt["plain"]), model=model, max_tokens=fmt["max_tokens"])
    return result

def _check_citations(result: dict, text: str, hits: list[dict]) -> None:
    """Заповнює claims і supported_ratio: чи підтверджують процитовані анотації кожне речення."""
    result["citations_checked"] = True
    with result["timings"].stage("verify"):
        encode = partial(get_retriever().encode, side="passage")
        result["claims"] = verify_citations(text, hits, encode)
        result["supported_ratio"] = supported_ratio(result["claims"])


# --- Публічна точка входу ---------------------------------------------------

def answer(
        query: str,                         # питання користувача
        k: int = 5,                         # максимум джерел для llm
        model: str | None = None,           # назва llm
        use_rag: bool = True,               # використання rag
        hyde: bool = False,                 # пошку за гіпотетичною анотацією
        rerank: bool = False,               # переоцінка кандидатів (cross-encoder)
        verify: bool = True,                # перевірка цитат у відповіді
        refuse: bool = True,                # застосування порогу відмови
        thresholds: dict | None = None,     # словник low, high для відмови, попередження або звичайної відповіді
        translate: bool = True,             # факт перекладання
        style: str = "short"                # формат відповіді
    ) -> dict:
    """
    Відповідь на питання з пронумерованими джерелами.

    use_rag=False — питання йде в LLM без пошуку (бейзлайн для порівняння).
    Якщо схожість питання з найкращою анотацією нижча за нижній поріг — відмова без LLM;
    між нижнім і верхнім — відповідь з confidence="uncertain", щоб інтерфейс показав попередження.
    refuse=False вимикає відмову за порогом (наприклад, щоб оцінити генерацію на всіх питаннях).
    Неанглійське питання для пошуку перекладається англійською (translate=False вимикає),
    а відповідь LLM пише мовою питання. Перевірка цитат працює лише для англійських відповідей:
    енкодер BGE не зіставляє українське речення з англійською анотацією.
    style: "short" (2-6 речень) або "detailed" (6-10 речень з описом кожного джерела).
    """
    _validate(query, style)
    fmt = STYLES[style]
    query = query.strip()
    lang = language(query)
    model = model or default_model()

    config = {"k": k, "model": model, "use_rag": use_rag, "hyde": hyde, "rerank": rerank, "translate": translate, "style": style}
    result = _new_result(config, Timings())
    timings = result["timings"]

    if not use_rag:
        return _answer_without_rag(result, query, fmt, model)

    # 1. Пошук (з перекладом, HyDE і reranker, якщо ввімкнені).
    hits, info = retrieve(query, k=k, hyde=hyde, use_rerank=rerank, model=model, timings=timings, translate=translate)
    thresholds = thresholds or load_thresholds()
    config["thresholds"] = thresholds
    result.update(sources=[_source_record(n, h) for n, h in enumerate(hits, 1)],
                  hyde_passage=info["hyde_passage"], search_query=info["search_query"],
                  relevance=info["relevance"], confidence=confidence(info["relevance"], thresholds))

    # 2. Відмова за порогом: до LLM справа не доходить.
    if refuse and result["confidence"] == "low":
        return _refuse(result, lang, REFUSED_BY_THRESHOLD)

    # 3. Генерація; модель сама може відмовити, якщо у джерелах немає відповіді.
    with timings.stage("llm"):
        system = SYSTEM_RAG.format(length=fmt["rag"], not_found=NOT_FOUND)
        text = generate(build_prompt(query, hits), system=system, model=model, max_tokens=fmt["max_tokens"])
    if is_refusal(text):
        return _refuse(result, lang, REFUSED_BY_LLM)
    result["answer"] = text

    # 4. Перевірка цитат (лише для англійських відповідей).
    if verify and lang == "en":
        _check_citations(result, text, hits)
    return result