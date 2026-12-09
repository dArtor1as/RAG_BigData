"""Відповіді з RAG і без RAG на тих самих 30 питаннях.

Питання — eval/rag_vs_norag.json: 20 звичайних і 10 вузьких (абревіатури, рідкісні терміни)
з наших 118 питань, у кожного є цільова стаття. Модель одна — qwen3:4b-instruct.
  з RAG:   answer(q, rerank=True) — пошук, reranker, поріг і відповідь з посиланнями [n];
  без RAG: answer(q, use_rag=False) — те саме питання йде в LLM без джерел.

Кроки:
  python -m src.evaluation.rag_vs_norag run     # 60 відповідей → results/full/rag_vs_norag_answers.json
  python -m src.evaluation.rag_vs_norag report  # мітки eval/rag_vs_norag_labels.json → .md/.csv

Кожну відповідь звіряють з анотацією цільової статті й ставлять одну мітку:
  correct    — по суті: називає метод або висновок, описаний у статті, без хибних тверджень;
  generic    — загальні міркування без хибних фактів, але конкретної відповіді немає;
  fabricated — містить твердження, що суперечать статті, або вигадані факти (назви, числа, результати);
  refused    — система відмовила.
Мітки ставляться окремим файлом, тож їх можна перевірити й виправити.
"""
import argparse
import csv
import json
from collections import Counter
from pathlib import Path

from ..corpus import connect_catalog
from ..generator import answer

QUESTIONS = Path("eval/rag_vs_norag.json")
ANSWERS = Path("results/full/rag_vs_norag_answers.json")
LABELS = Path("eval/rag_vs_norag_labels.json")
OUT = Path("results/full")
MODES = ("rag", "no_rag")
VERDICTS = ("correct", "generic", "fabricated", "refused")


def gold_paper(work, arxiv_id):
    with connect_catalog(work) as db:
        title, text = db.execute("SELECT title, text FROM papers WHERE arxiv_id = ?", (arxiv_id,)).fetchone()
    return {"title": title, "text": text}


def run(work, model):
    questions = json.loads(QUESTIONS.read_text(encoding="utf-8"))
    rows = []
    for n, q in enumerate(questions, 1):
        rag = answer(q["question"], model=model, rerank=True)
        plain = answer(q["question"], model=model, use_rag=False)
        rows.append({
            **q, "gold": gold_paper(work, q["arxiv_id"]),
            "rag": {"answer": rag["answer"], "refused": rag["refused"],
                    "sources": [s["arxiv_id"] for s in rag["sources"]],
                    "gold_in_sources": q["arxiv_id"] in [s["arxiv_id"] for s in rag["sources"]],
                    "supported_ratio": rag.get("supported_ratio")},
            "no_rag": {"answer": plain["answer"], "refused": False},
        })
        print(f"[{n}/{len(questions)}] {q['question'][:70]}")
        ANSWERS.write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")


def report():
    rows = json.loads(ANSWERS.read_text(encoding="utf-8"))
    labels = {(x["question"], x["mode"]): x for x in json.loads(LABELS.read_text(encoding="utf-8"))}
    table = []
    for r in rows:
        for mode in MODES:
            verdict = "refused" if r[mode]["refused"] else labels[(r["question"], mode)]["verdict"]
            table.append({"question": r["question"], "kind": r["kind"], "mode": mode, "verdict": verdict,
                          "note": labels.get((r["question"], mode), {}).get("note", "")})
    with open(OUT / "rag_vs_norag.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["question", "kind", "mode", "verdict", "note"])
        w.writeheader()
        w.writerows(table)

    def counts(mode, kind=None):
        c = Counter(t["verdict"] for t in table if t["mode"] == mode and (kind is None or t["kind"] == kind))
        return [c[v] for v in VERDICTS]

    lines = [f"# Відповіді з RAG і без RAG ({len(rows)} питань, qwen3:4b-instruct)", "",
             "| Режим | Питання | По суті | Загальна | Вигадані факти | Відмова |",
             "| --- | --- | ---: | ---: | ---: | ---: |"]
    for mode in MODES:
        for kind, name in ((None, "усі"), ("regular", "звичайні"), ("narrow", "вузькі")):
            lines.append(f"| {mode} | {name} | " + " | ".join(map(str, counts(mode, kind))) + " |")
    gold = sum(r["rag"]["gold_in_sources"] for r in rows)
    labelers = sorted({x.get("labeler", "?") for x in labels.values()})
    lines += ["", f"З RAG цільова стаття була серед 5 джерел у {gold} з {len(rows)} питань.",
              f"Мітки — `{LABELS.as_posix()}` (поставив: {', '.join(labelers)}), з коротким поясненням для кожної "
              "відповіді, крім очевидних."]
    (OUT / "rag_vs_norag.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("step", choices=["run", "report"])
    p.add_argument("--work", type=Path, default=Path("artifacts/full"))
    p.add_argument("--model", default="qwen3:4b-instruct")
    args = p.parse_args()
    run(args.work, args.model) if args.step == "run" else report()


if __name__ == "__main__":
    main()
