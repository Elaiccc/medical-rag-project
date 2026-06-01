#!/usr/bin/env python3
"""
BM25 retriever for chunk dataset.

Modes:
1. build  - build BM25 index from chunks.parquet and save artifacts
2. search - load BM25 artifacts and run keyword retrieval

Requirements:
pip install rank-bm25 pyarrow pandas

Usage:

# Build index
python3 scripts/w5/bm25_retriever.py build \
  --chunks "data/pmc/output_chunk_dataset_v3/chunks.parquet" \
  --outdir "data/pmc/bm25_index"

# Search
python3 scripts/w5/bm25_retriever.py search \
  --index-dir "data/pmc/bm25_index" \
  --query "metformin cardiovascular disease mortality" \
  --top-k 5
"""

from __future__ import annotations

import argparse
import json
import pickle
import re
from pathlib import Path
from typing import List, Dict, Any

import pandas as pd
from rank_bm25 import BM25Okapi


def clean_text(text) -> str:
    if pd.isna(text):
        return ""
    return str(text).strip()


def normalize_for_bm25(text: str) -> str:
    """
    Light normalization for lexical retrieval.
    """
    text = clean_text(text).lower()
    text = re.sub(r"[^a-z0-9\s]+", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def tokenize_for_bm25(text: str) -> List[str]:
    text = normalize_for_bm25(text)
    if not text:
        return []
    return text.split()


def build_metadata_record(row: pd.Series) -> Dict[str, Any]:
    fields = [
        "chunk_id",
        "doc_id",
        "chunk_index",
        "total_chunks",
        "source_title",
        "pmc_id",
        "pmc_block",
        "pmid_manifest",
        "pmid_xml",
        "article_file",
        "journal",
        "pub_date",
        "chunk_strategy",
        "token_count",
        "text",
    ]
    record = {}
    for f in fields:
        if f in row.index:
            value = row[f]
            if pd.isna(value):
                value = None
            record[f] = value
    return record


def build_index(chunks_path: Path, outdir: Path) -> None:
    outdir.mkdir(parents=True, exist_ok=True)

    print("Loading chunks...")
    df = pd.read_parquet(chunks_path)

    required_cols = ["chunk_id", "text"]
    for col in required_cols:
        if col not in df.columns:
            raise ValueError(f"Missing required column: {col}")

    print(f"Total chunks loaded: {len(df):,}")

    print("Tokenizing corpus for BM25...")
    tokenized_corpus = [tokenize_for_bm25(t) for t in df["text"].tolist()]

    print("Building BM25 index...")
    bm25 = BM25Okapi(tokenized_corpus)

    print("Preparing metadata records...")
    records = [build_metadata_record(row) for _, row in df.iterrows()]

    # Save artifacts
    with open(outdir / "bm25_index.pkl", "wb") as f:
        pickle.dump(bm25, f)

    with open(outdir / "bm25_records.pkl", "wb") as f:
        pickle.dump(records, f)

    stats = {
        "index_type": "BM25Okapi",
        "total_chunks": int(len(df)),
        "built_at": pd.Timestamp.now().isoformat(),
        "fields": list(df.columns),
    }

    with open(outdir / "bm25_stats.json", "w", encoding="utf-8") as f:
        json.dump(stats, f, ensure_ascii=False, indent=2)

    pd.DataFrame([{"metric": k, "value": v} for k, v in stats.items()]).to_csv(
        outdir / "bm25_stats.csv",
        index=False
    )

    print("Done.")
    print(f"Saved: {outdir / 'bm25_index.pkl'}")
    print(f"Saved: {outdir / 'bm25_records.pkl'}")
    print(f"Saved: {outdir / 'bm25_stats.json'}")
    print(f"Saved: {outdir / 'bm25_stats.csv'}")


def load_index(index_dir: Path):
    with open(index_dir / "bm25_index.pkl", "rb") as f:
        bm25 = pickle.load(f)

    with open(index_dir / "bm25_records.pkl", "rb") as f:
        records = pickle.load(f)

    return bm25, records


def search_index(index_dir: Path, query: str, top_k: int) -> List[Dict[str, Any]]:
    bm25, records = load_index(index_dir)

    query_tokens = tokenize_for_bm25(query)
    if not query_tokens:
        return []

    scores = bm25.get_scores(query_tokens)

    top_indices = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:top_k]

    results = []
    for rank, idx in enumerate(top_indices, start=1):
        rec = dict(records[idx])
        rec["bm25_score"] = float(scores[idx])
        rec["rank"] = rank
        rec["retrieval_source"] = "bm25"
        results.append(rec)

    return results


def main():
    parser = argparse.ArgumentParser()
    subparsers = parser.add_subparsers(dest="mode", required=True)

    build_parser = subparsers.add_parser("build")
    build_parser.add_argument("--chunks", required=True, help="Path to chunks.parquet")
    build_parser.add_argument("--outdir", required=True, help="Directory to save BM25 index")

    search_parser = subparsers.add_parser("search")
    search_parser.add_argument("--index-dir", required=True, help="BM25 index directory")
    search_parser.add_argument("--query", required=True, help="Keyword query")
    search_parser.add_argument("--top-k", type=int, default=5, help="Top-k results")

    args = parser.parse_args()

    if args.mode == "build":
        build_index(Path(args.chunks), Path(args.outdir))

    elif args.mode == "search":
        results = search_index(Path(args.index_dir), args.query, args.top_k)
        print(json.dumps(results, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()