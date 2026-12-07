"""Оцінка самих відповідей, а не лише пошуку.

    python -m src.evaluation.eval_answers --out results/full        # з RAG_WORK=artifacts/full

Для питань з корпусу (кожне зроблене з конкретної статті) рахує, як часто система відповідає,
чи потрапляє ця стаття в джерела і чи цитує її відповідь, яка частка речень підтверджується
процитованими анотаціями і чи трапляються посилання на неіснуючі джерела.
Для питань поза корпусом рахує, як часто система відмовляє: за порогом чи сама LLM.
Порівнює три конфігурації: qwen3:4b-instruct без reranker'а і з ним, qwen3:0.6b з reranker'ом.

Пише answers.csv (кожна відповідь) і answers.md (підсумкові таблиці).
"""
import argparse
from pathlib import Path

from ..citations import parse_citations
from ..common import DEFAULT_QUESTIONS, ROOT, read_questions, write_csv
from ..generator import answer
from ..llm import default_backend

CONFIGS = {
    "4b": {"model": "qwen3:4b-instruct", "rerank": False},
    "4b+rerank": {"model": "qwen3:4b-instruct", "rerank": True},
    "0.6b+rerank": {"model": "qwen3:0.6b", "rerank": True},
}
STATUSES = ("ok", "low_similarity", "no_citation", "bad_index")


def evaluate(question: str, gold: str | None, config: dict, k: int, backend: str) -> dict:
    result = answer(question, k=k, backend=backend, **config)
    ids = [s["arxiv_id"] for s in result["sources"]]
    gold_rank = ids.index(gold) + 1 if gold in ids else None
    cited = [] if result["refused"] else parse_citations(result["answer"])
    statuses = [c["status"] for c in result["claims"]]
    return {
        "refused": result["refused"], "refusal_reason": result["refusal_reason"] or "",
        "confidence": result["confidence"], "relevance": round(result["relevance"], 4),
        "gold_rank": gold_rank, "gold_cited": bool(gold_rank and gold_rank in cited),
        "bad_citation": any(n < 1 or n > len(ids) for n in cited),
        "citations_checked": result["citations_checked"],
        **{s: statuses.count(s) for s in STATUSES},
        "seconds": round(sum(result["timings"].values()), 3),
        "answer": result["answer"],
    }


def _pct(part: int, whole: int) -> str:
    return f"{part / whole:.0%} ({part})" if whole else "—"


def summary(rows: list[dict], configs: list[str]) -> list[str]:
    inside = [r for r in rows if r["set"] == "inside"]
    outside = [r for r in rows if r["set"] == "outside"]
    n_in = len(inside) // len(configs)
    n_out = len(outside) // len(configs)
    lines = [f"## Питання з корпусу ({n_in})", "",
             "Стаття — та, з якої зроблено питання. «Речень підтверджено» рахується по всіх перевірених "
             "реченнях відповідей англійською (поріг схожості 0.60).", "",
             "| Конфігурація | Відповіла | Відмова за порогом | Відмова LLM | Стаття в джерелах | "
             "Стаття процитована | Речень підтверджено | Неіснуюче посилання | Час, с |",
             "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for name in configs:
        g = [r for r in inside if r["config"] == name]
        checked = sum(r[s] for r in g for s in STATUSES)
        ok = sum(r["ok"] for r in g)
        lines.append(" | ".join([
            f"| {name}", _pct(sum(not r["refused"] for r in g), len(g)),
            _pct(sum(r["refusal_reason"] == "low_score" for r in g), len(g)),
            _pct(sum(r["refusal_reason"] == "llm" for r in g), len(g)),
            _pct(sum(bool(r["gold_rank"]) for r in g), len(g)),
            _pct(sum(r["gold_cited"] for r in g), len(g)),
            f"{ok / checked:.0%}" if checked else "—",
            _pct(sum(r["bad_citation"] for r in g), len(g)),
            f"{sum(r['seconds'] for r in g) / len(g):.1f} |"]))

    lines += ["", f"## Питання поза корпусом ({n_out})", "",
              "Правильна поведінка тут — відмова. «Відповіла» розділено за тим, чи показала система попередження.", "",
              "| Конфігурація | Відмова за порогом | Відмова LLM | Відмовила загалом | Відповіла з попередженням | "
              "Відповіла впевнено |",
              "| --- | ---: | ---: | ---: | ---: | ---: |"]
    for name in configs:
        g = [r for r in outside if r["config"] == name]
        answered = [r for r in g if not r["refused"]]
        lines.append(" | ".join([
            f"| {name}", _pct(sum(r["refusal_reason"] == "low_score" for r in g), len(g)),
            _pct(sum(r["refusal_reason"] == "llm" for r in g), len(g)),
            _pct(sum(r["refused"] for r in g), len(g)),
            _pct(sum(r["confidence"] == "uncertain" for r in answered), len(g)),
            _pct(sum(r["confidence"] == "high" for r in answered), len(g)) + " |"]))
    return lines


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--inside", type=Path, nargs="+", default=[DEFAULT_QUESTIONS])
    p.add_argument("--outside", type=Path, default=ROOT / "eval" / "offtopic.json")
    p.add_argument("--configs", nargs="+", choices=CONFIGS, default=list(CONFIGS))
    p.add_argument("--limit", type=int, default=None, help="лише перші N питань з кожного файлу")
    p.add_argument("--backend", default=None)
    p.add_argument("-k", type=int, default=5)
    p.add_argument("--out", type=Path, default=ROOT / "results" / "sample")
    args = p.parse_args()
    backend = args.backend or default_backend()

    questions = [("inside", item) for f in args.inside for item in read_questions(f)[:args.limit]]
    questions += [("outside", item) for item in read_questions(args.outside)[:args.limit]]
    args.out.mkdir(parents=True, exist_ok=True)
    rows = []
    for name in args.configs:
        answer(questions[0][1]["question"], k=args.k, backend=backend, **CONFIGS[name])  # прогрів моделей
        for i, (kind, item) in enumerate(questions, 1):
            row = {"config": name, "set": kind, "question": item["question"], "arxiv_id": item.get("arxiv_id", ""),
                   **evaluate(item["question"], item.get("arxiv_id"), CONFIGS[name], args.k, backend)}
            rows.append(row)
            state = row["refusal_reason"] or ("cited" if row["gold_cited"] else "answered")
            print(f"{name:12} {i:3}/{len(questions)} {kind:7} {state:10} {row['seconds']:5.1f} с", flush=True)
        write_csv(args.out / "answers.csv", rows)  # зберігаємо після кожної конфігурації

    done = list(dict.fromkeys(r["config"] for r in rows))
    lines = [f"# Оцінка відповідей (k={args.k}, бекенд {backend})", ""] + summary(rows, done)
    (args.out / "answers.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
