"""Precision@5 трьох режимів пошуку на незалежних питаннях без «правильної» статті.

У питань студентки 2 (eval/benchmark_questions_100.json) немає однієї цільової статті,
тому Recall тут не порахувати. Замість цього кожну статтю з топ-5 оцінюють як релевантну
чи ні (pooling): об'єднуємо топ-5 BM25, BGE і BGE+reranker, кожну пару «питання — стаття»
розмічаємо один раз, і Precision@5 режиму — частка релевантних статей у його топ-5.

Кроки:
  python -m src.evaluation.precision_at_k pool    # топ-5 трьох режимів → results/full/p5_pool.json
  python -m src.evaluation.precision_at_k judge   # LLM-суддя розмічає пари → eval/relevance_labels.json
  python -m src.evaluation.precision_at_k report  # Precision@5 → results/full/precision_at_5.md/.csv

Мітки зберігаються окремим файлом: людина може виправити будь-яку з них (поле "label"),
і report порахує вже з виправленнями. Поле "checked" позначає мітки, перевірені вручну.
Потрібні RAG_WORK=artifacts/full і зібраний BM25 (python -m src.bm25 --work artifacts/full build).
"""
import argparse
import csv
import json
import re
from pathlib import Path

from ..bm25 import BM25Retriever
from ..llm import generate
from ..query import get_retriever, rerank, RERANK_CANDIDATES

QUESTIONS = Path("eval/benchmark_questions_100.json")
POOL = Path("results/full/p5_pool.json")
LABELS = Path("eval/relevance_labels.json")
OUT = Path("results/full")
METHODS = ("bm25", "bge", "bge+rerank")
K = 5

JUDGE_SYSTEM = """You judge search results for a scientific search engine.
Given a user question and one arXiv paper (title and abstract), grade how well the paper answers the question:
2 = the paper directly studies the SAME specific problem the question asks about (proposes, analyzes or evaluates a solution to it). A researcher asking this question would cite it.
1 = same broad area or shared keywords, but the paper addresses a different specific problem, setting or goal.
0 = unrelated.
Be strict: sharing a topic, a technique name or an application domain is NOT enough for 2.
Reply with a single digit: 2, 1 or 0."""


def pool(work):
    """Топ-5 кожного режиму для кожного питання; тексти статей зберігаються для судді."""
    questions = json.loads(QUESTIONS.read_text(encoding="utf-8"))
    bm25 = BM25Retriever(work)
    retriever = get_retriever()
    rows, papers = [], {}
    for n, q in enumerate(questions, 1):
        text = q["question"]
        candidates = retriever.search(text, RERANK_CANDIDATES)
        result = {
            "bm25": bm25.search(text, K),
            "bge": candidates[:K],
            "bge+rerank": rerank(text, candidates, K),
        }
        for hits in result.values():
            for h in hits:
                papers[h["arxiv_id"]] = {"title": h["title"], "text": h["text"]}
        rows.append({"question": text, "topic": q.get("topic", ""),
                     **{m: [h["arxiv_id"] for h in hits] for m, hits in result.items()}})
        print(f"[{n}/{len(questions)}] {text[:70]}")
    POOL.parent.mkdir(parents=True, exist_ok=True)
    POOL.write_text(json.dumps({"questions": rows, "papers": papers}, ensure_ascii=False, indent=1),
                    encoding="utf-8")
    pairs = {(r["question"], a) for r in rows for m in METHODS for a in r[m]}
    print(f"Пул: {len(rows)} питань, {len(pairs)} унікальних пар «питання — стаття».")


def load_labels():
    if LABELS.is_file():
        return {(x["question"], x["arxiv_id"]): x for x in json.loads(LABELS.read_text(encoding="utf-8"))}
    return {}


def save_labels(labels):
    LABELS.write_text(json.dumps(sorted(labels.values(), key=lambda x: (x["question"], x["arxiv_id"])),
                                 ensure_ascii=False, indent=1), encoding="utf-8")


def judge(model):
    """Розмічає лише ще не розмічені пари, тож перерваний запуск можна продовжити."""
    data = json.loads(POOL.read_text(encoding="utf-8"))
    labels = load_labels()
    todo = sorted({(r["question"], a) for r in data["questions"] for m in METHODS for a in r[m]} - labels.keys())
    for n, (question, arxiv_id) in enumerate(todo, 1):
        paper = data["papers"][arxiv_id]
        prompt = f"Question: {question}\n\nPaper title: {paper['title']}\nAbstract: {paper['text'][:1500]}"
        reply = generate(prompt, system=JUDGE_SYSTEM, model=model, temperature=0.0, max_tokens=5)
        digits = re.findall(r"[012]", reply)
        grade = int(digits[-1]) if digits else 0
        # Релевантна лише оцінка 2: стаття про ту саму конкретну задачу.
        labels[(question, arxiv_id)] = {"question": question, "arxiv_id": arxiv_id, "title": paper["title"],
                                        "grade": grade, "label": int(grade == 2), "judge_label": int(grade == 2),
                                        "judge": model, "checked": False}
        if n % 50 == 0 or n == len(todo):
            save_labels(labels)
            print(f"[{n}/{len(todo)}]")
    save_labels(labels)


def report():
    data = json.loads(POOL.read_text(encoding="utf-8"))
    labels = load_labels()
    per_question = []
    for r in data["questions"]:
        row = {"question": r["question"], "topic": r["topic"]}
        for m in METHODS:
            row[m] = sum(labels[(r["question"], a)]["label"] for a in r[m]) / K
            # М'яка оцінка: та сама тема теж зараховується (оцінка судді 1 або 2).
            row[m + " (м'яко)"] = sum(labels[(r["question"], a)].get("grade", 0) >= 1 for a in r[m]) / K
        per_question.append(row)
    n = len(per_question)
    mean = {m: sum(r[m] for r in per_question) / n for m in METHODS}
    soft = {m: sum(r[m + " (м'яко)"] for r in per_question) / n for m in METHODS}
    zero = {m: sum(r[m] == 0 for r in per_question) for m in METHODS}
    checked = [x for x in labels.values() if x.get("checked")]
    agree = sum(x["label"] == x["judge_label"] for x in checked)

    with open(OUT / "precision_at_5.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(per_question[0]))
        w.writeheader()
        w.writerows(per_question)
    lines = [f"# Precision@5 на {n} незалежних питаннях", "",
             f"Пул: топ-5 трьох режимів, {len(labels)} унікальних пар «питання — стаття», "
             f"суддя `{next(iter(labels.values()))['judge']}` з оцінками 0/1/2.", "",
             "Релевантна — оцінка 2: стаття про ту саму конкретну задачу. М'яко — оцінка 1 або 2, "
             "тобто зараховується й стаття на ту саму тему.", "",
             "| Режим | Precision@5 | Precision@5 (м'яко) | Питань без жодної релевантної статті |",
             "| --- | ---: | ---: | ---: |"]
    lines += [f"| {m} | {mean[m]:.2f} | {soft[m]:.2f} | {zero[m]} |" for m in METHODS]
    if checked:
        fp = sum(x["judge_label"] == 1 and x["label"] == 0 for x in checked)
        fn = sum(x["judge_label"] == 0 and x["label"] == 1 for x in checked)
        lines += ["", f"Вручну перевірено {len(checked)} випадкових міток: суддя збігся з перевіркою в {agree} "
                      f"({agree / len(checked):.0%}); зайво зарахував {fp}, пропустив {fn}. "
                      "Виправлені мітки враховано в таблиці."]
    (OUT / "precision_at_5.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("step", choices=["pool", "judge", "report"])
    p.add_argument("--work", type=Path, default=Path("artifacts/full"))
    p.add_argument("--model", default="qwen3:4b-instruct", help="LLM-суддя для кроку judge")
    args = p.parse_args()
    if args.step == "pool":
        pool(args.work)
    elif args.step == "judge":
        judge(args.model)
    else:
        report()


if __name__ == "__main__":
    main()
