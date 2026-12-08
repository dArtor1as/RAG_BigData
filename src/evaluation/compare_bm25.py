"""Compare exact Dense Retrieval (FAISS Flat) with lexical BM25 on labeled questions.

    python -m src.evaluation.compare_bm25 --work artifacts/sample
Writes reports/bm25_vs_dense.csv and reports/bm25_question_ranks.csv.
"""
import argparse
from contextlib import closing
from pathlib import Path

import faiss
import numpy as np

from ..bm25 import BM25Retriever
from ..common import DEFAULT_QUESTIONS, DEFAULT_WORK, MODELS, encode_texts, load_encoder, read_questions, write_csv
from ..corpus import connect_catalog
from ..retriever import open_index


def gold_ids(work, records):
    result = []
    with closing(connect_catalog(work)) as db:
        for row in records:
            target = row.get("arxiv_id")
            if not isinstance(target, str):
                raise ValueError("Every evaluation question must contain an arxiv_id.")
            found = db.execute("SELECT row_id FROM papers WHERE arxiv_id=?", (target,)).fetchone()
            if not found:
                raise ValueError(f"Gold paper {target} is absent from the corpus.")
            result.append(int(found[0]))
    return result


def metrics(ranks):
    ranks = np.asarray(ranks, dtype=np.int64)
    return {f"recall_at_{k}": float(np.mean(ranks <= k)) for k in (1, 5, 10)} | {
        "mrr": float(np.mean(1.0 / ranks))
    }


def compare(work=DEFAULT_WORK, questions=DEFAULT_QUESTIONS, model=None):
    work, questions = Path(work), Path(questions)
    records = read_questions(questions)
    gold = gold_ids(work, records)
    bm25 = BM25Retriever(work)
    dense_model = model
    if dense_model is None:
        from ..common import selected_model
        dense_model = selected_model(work)
    index = open_index(work, dense_model, "flat")
    encoder = load_encoder(dense_model, "cpu")
    vectors = encode_texts(encoder, [r["question"].strip() for r in records],
                           dense_model, "query", 32)
    faiss.omp_set_num_threads(1)

    summary, details = [], []
    bm25_ranks, dense_ranks = [], []
    for record, target, vector in zip(records, gold, vectors):
        # Full rankings make MRR directly comparable to the existing encoder comparison.
        bm_rows = bm25.search(record["question"], k=10**9)
        # FTS query can rank the full matching set; unmatched documents are below all matches.
        bm_rank = next((i for i, hit in enumerate(bm_rows, 1) if hit["row_id"] == target), None)
        if bm_rank is None:
            bm_rank = len(bm_rows) + 1
        _, ids = index.search(vector[None, :], index.ntotal)
        dense_rank = int(np.flatnonzero(ids[0] == target)[0]) + 1
        bm25_ranks.append(bm_rank)
        dense_ranks.append(dense_rank)
        details.append({"question": record["question"], "arxiv_id": record["arxiv_id"],
                        "bm25_gold_rank": bm_rank, "dense_gold_rank": dense_rank})
    summary.append({"method": "BM25", "model": "SQLite FTS5", "papers": index.ntotal,
                    "questions": len(records), **metrics(bm25_ranks)})
    summary.append({"method": "Dense", "model": dense_model, "papers": index.ntotal,
                    "questions": len(records), **metrics(dense_ranks)})
    reports = work / "reports"
    reports.mkdir(exist_ok=True)
    write_csv(reports / "bm25_vs_dense.csv", summary)
    write_csv(reports / "bm25_question_ranks.csv", details)
    print("BM25:", metrics(bm25_ranks))
    print("Dense:", metrics(dense_ranks))
    print(f"Reports saved to {reports}")
    return summary


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--work", type=Path, default=DEFAULT_WORK)
    p.add_argument("--questions", type=Path, default=DEFAULT_QUESTIONS)
    p.add_argument("--model", choices=MODELS)
    args = p.parse_args()
    compare(**vars(args))


if __name__ == "__main__":
    main()
