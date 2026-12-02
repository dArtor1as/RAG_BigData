"""Покращення пошуку на рівні запиту: переклад, HyDE, reranker і дворівневий поріг відмови.

Кожне покращення вмикається прапорцем, щоб можна було виміряти його внесок окремо.
Пороги підбирає python -m src.evaluation.calibrate.
"""
import re
from functools import lru_cache
from pathlib import Path

import numpy as np

from .common import read_json
from .llm import generate
from .retriever import get_retriever
from .timings import Timings

RERANKER = "cross-encoder/ms-marco-MiniLM-L-6-v2"
RERANK_CANDIDATES = 50
# Пороги за косинусом питання з найкращою анотацією, якщо немає thresholds.json у RAG_WORK:
# нижче low — відмова без LLM, між low і high — відповідь із попередженням.
# Оцінка cross-encoder для цього не годиться: для правильної статті вона буває −9…−10.
DEFAULT_THRESHOLDS = {"low": 0.60, "high": 0.70}

HYDE_SYSTEM = ("You write abstracts of computer science research papers. "
               "Reply with the abstract text only, in English, 4-6 sentences, no title.")
HYDE_PROMPT = "Write the abstract of a paper that answers this question:\n{query}"

TRANSLATE_SYSTEM = ("You translate search questions about computer science into English. "
                    "Use the standard English names of technical terms. Keep abbreviations, names "
                    "and formulas as they are. Reply with the translated question only.")


def language(text: str) -> str:
    """Груба евристика: кирилиця — "uk", інакше "en". Енкодер і reranker розуміють лише англійську."""
    return "uk" if re.search(r"[а-яіїєґё]", text, re.IGNORECASE) else "en"


def translate_query(query: str, model: str | None = None, backend: str | None = None) -> str:
    """Переклад питання англійською для пошуку.

    BGE розбиває кирилицю на окремі літери і на українське питання знаходить статті
    про українську мову, а не про тему питання. Англійський переклад повертає пошук,
    поріг і reranker до мови, на якій їх калібрували.
    """
    text = generate(query, system=TRANSLATE_SYSTEM, model=model, backend=backend,
                    temperature=0.0, max_tokens=100).strip().strip('"')
    return text or query


def hyde_passage(query: str, model: str | None = None, backend: str | None = None) -> str:
    """HyDE (Gao et al., 2022): LLM пише гіпотетичну анотацію, яка відповідає на питання.

    Коротке питання і довга анотація лежать у просторі ембедінгів далеко одне від одного,
    а дві анотації — близько. Тому шукати за вектором вигаданої анотації точніше.
    Факти в ній можуть бути вигадані — це не страшно, вона потрібна лише для пошуку.
    """
    return generate(HYDE_PROMPT.format(query=query), system=HYDE_SYSTEM, model=model,
                    backend=backend, temperature=0.7, max_tokens=256)


def hyde_vector(q_vec: np.ndarray, p_vec: np.ndarray) -> np.ndarray:
    """Як у статті HyDE, усереднюємо вектор гіпотетичного документа з вектором питання:
    якщо LLM пішла не в той бік, питання утримує пошук біля теми."""
    vec = q_vec + p_vec
    return (vec / np.linalg.norm(vec, axis=1, keepdims=True)).astype(np.float32)


@lru_cache(maxsize=1)
def _cross_encoder():
    from sentence_transformers import CrossEncoder
    return CrossEncoder(RERANKER, device="cpu")


def rerank(query: str, hits: list[dict], top_n: int) -> list[dict]:
    """Cross-encoder читає пару «питання — анотація» разом і оцінює її точніше за косинус.

    Дорожче за векторний пошук, тому застосовується лише до топ-50 кандидатів.
    Модель навчена на англійських запитах MS MARCO.
    """
    if not hits:
        return []
    scores = _cross_encoder().predict([(query, h["text"]) for h in hits], show_progress_bar=False)
    ranked = sorted(zip(hits, scores), key=lambda pair: float(pair[1]), reverse=True)
    return [{**h, "rerank_score": float(s)} for h, s in ranked[:top_n]]


def retrieve(query: str, k: int = 5, hyde: bool = False, use_rerank: bool = False,
             model: str | None = None, backend: str | None = None, timings: Timings | None = None,
             translate: bool = True):
    """Повертає (hits, info).

    info: relevance (косинус питання з найкращою анотацією, для порогу відмови),
    hyde_passage (текст гіпотетичної анотації або None),
    search_query (англійський переклад, за яким шукали, або None, якщо питання англійською).
    """
    timings = timings if timings is not None else Timings()
    retriever = get_retriever()
    passage = translated = None

    if translate and language(query) != "en":
        # Перекладає завжди основна модель бекенда: qwen3:0.6b плутає терміни
        # («федеративне навчання» → «federal education»), і пошук іде не туди.
        with timings.stage("translate"):
            translated = query = translate_query(query, backend=backend)

    with timings.stage("encode"):
        q_vec = retriever.encode([query], "query")
    if hyde:
        with timings.stage("hyde"):
            passage = hyde_passage(query, model=model, backend=backend)
        with timings.stage("encode"):
            vec = hyde_vector(q_vec, retriever.encode([passage], "passage"))
    else:
        vec = q_vec

    with timings.stage("search"):
        hits = retriever.search_vector(vec, RERANK_CANDIDATES if use_rerank else k)

    if not hits:
        relevance = float("-inf")
    elif hyde:
        # Поріг калібрувався на схожості самого питання, а при HyDE score рахується для
        # гібридного вектора. Тому окремо шукаємо найкращу анотацію для питання (~20 мс).
        with timings.stage("search"):
            relevance = retriever.search_vector(q_vec, 1)[0]["score"]
    else:
        relevance = hits[0]["score"]

    if use_rerank:
        with timings.stage("rerank"):
            hits = rerank(query, hits, k)

    return hits, {"relevance": float(relevance), "hyde_passage": passage, "search_query": translated}


def thresholds_path() -> Path:
    return get_retriever().work / "thresholds.json"


def load_thresholds() -> dict:
    path = thresholds_path()
    if path.is_file():
        data = read_json(path)
        return {"low": data["low"], "high": data["high"]}
    return dict(DEFAULT_THRESHOLDS)


def confidence(relevance: float, thresholds: dict | None = None) -> str:
    """"low" — відмова, "uncertain" — відповідь із попередженням, "high" — звичайна відповідь."""
    t = thresholds or load_thresholds()
    if relevance < t["low"]:
        return "low"
    return "uncertain" if relevance < t["high"] else "high"
