"""Disk-backed lexical BM25 retrieval using SQLite FTS5.

Build once with: python -m src.bm25 --work artifacts/sample build
Search with:      python -m src.bm25 --work artifacts/sample search "graph neural networks" -k 5
"""
import argparse
import re
import sqlite3
from contextlib import closing
from pathlib import Path

from .common import DEFAULT_WORK
from .corpus import catalog_info, connect_catalog

TOKEN = re.compile(r"[^\W_]+", re.UNICODE)


def fts_query(query: str) -> str:
    """Tokenize user input and quote tokens so punctuation cannot alter FTS syntax."""
    terms = TOKEN.findall(query.lower())
    if not terms:
        raise ValueError("The query contains no searchable Latin/number tokens.")
    return " OR ".join('"' + term.replace('"', '""') + '"' for term in terms)


class BM25Retriever:
    """SQLite FTS5 BM25 index; lower internal BM25 values indicate better matches."""

    def __init__(self, work=DEFAULT_WORK):
        self.work = Path(work)
        self.path = self.work / "bm25.sqlite"
        if not self.path.is_file():
            raise FileNotFoundError(
                f"BM25 index not found: {self.path}. Run `python -m src.bm25 --work {self.work} build`."
            )
        self._validate()

    def _connect(self):
        return sqlite3.connect(self.path)

    def _validate(self):
        with closing(self._connect()) as db:
            try:
                digest, rows = db.execute("SELECT source_sha256, rows FROM bm25_meta").fetchone()
            except sqlite3.Error as exc:
                raise ValueError("Invalid BM25 index; rebuild it.") from exc
        source = catalog_info(self.work)
        if digest != source["source_sha256"] or rows != source["rows"]:
            raise ValueError("BM25 index belongs to a different corpus. Rebuild it.")

    @staticmethod
    def build(work=DEFAULT_WORK, batch_size=2000):
        work = Path(work)
        work.mkdir(parents=True, exist_ok=True)
        target = work / "bm25.sqlite"
        source = catalog_info(work)
        pending = work / "bm25.sqlite.tmp"
        pending.unlink(missing_ok=True)
        with closing(sqlite3.connect(pending)) as dst, closing(connect_catalog(work)) as src:
            # FTS5 stores its own inverted index on disk; no full-corpus Python token list.
            dst.execute("""CREATE VIRTUAL TABLE papers_fts USING fts5(
                row_id UNINDEXED, arxiv_id UNINDEXED, title, text,
                tokenize='porter unicode61 remove_diacritics 2'
            )""")
            cursor = src.execute("SELECT row_id, arxiv_id, title, text FROM papers ORDER BY row_id")
            while rows := cursor.fetchmany(batch_size):
                dst.executemany("INSERT INTO papers_fts(row_id,arxiv_id,title,text) VALUES (?,?,?,?)", rows)
            dst.execute("CREATE TABLE bm25_meta(source_sha256 TEXT, rows INTEGER)")
            dst.execute("INSERT INTO bm25_meta VALUES (?,?)", (source["source_sha256"], source["rows"]))
            dst.commit()
        pending.replace(target)
        return {"path": str(target), **source}

    def search(self, query: str, k: int = 5):
        if not isinstance(query, str) or not query.strip():
            raise ValueError("The query must be a nonempty string.")
        if isinstance(k, bool) or not isinstance(k, int) or k < 1:
            raise ValueError("k must be a positive integer.")
        expression = fts_query(query)
        with closing(self._connect()) as db:
            rows = db.execute("""
                SELECT CAST(row_id AS INTEGER), arxiv_id, title, text,
                       bm25(papers_fts, 2.0, 1.0) AS score
                FROM papers_fts
                WHERE papers_fts MATCH ?
                ORDER BY score ASC
                LIMIT ?
            """, (expression, k)).fetchall()
            result = [{"row_id": row_id, "arxiv_id": arxiv_id, "title": title,
                       "text": text, "score": float(-score)}
                      for row_id, arxiv_id, title, text, score in rows]
        return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--work", type=Path, default=DEFAULT_WORK)
    sub = p.add_subparsers(dest="command", required=True)
    sub.add_parser("build")
    search = sub.add_parser("search")
    search.add_argument("query")
    search.add_argument("-k", type=int, default=5)
    args = p.parse_args()
    if args.command == "build":
        print(BM25Retriever.build(args.work))
    else:
        print(json.dumps(BM25Retriever(args.work).search(args.query, args.k), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    import json
    main()
