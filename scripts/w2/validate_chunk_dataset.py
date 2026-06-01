#!/usr/bin/env python3
"""
Validate chunk dataset quality.

Inputs:
- chunks.parquet

Outputs:
- chunk_validation_summary.csv
- chunk_validation_summary.json
- chunk_validation_samples.csv
- multi_chunk_review_samples.csv

Usage:
python3 scripts/w2/validate_chunk_dataset.py \
  --chunks "data/pmc/output_chunk_dataset_v3/chunks.parquet" \
  --outdir "data/pmc/output_chunk_validation_v3" \
  --max-tokens 512
"""

from __future__ import annotations

import argparse
import json
import random
import re
from pathlib import Path
from typing import List, Dict, Any

import pandas as pd


def clean_text(text) -> str:
    if pd.isna(text):
        return ""
    return str(text).strip()


def starts_with_title_prefix(text: str) -> bool:
    return clean_text(text).startswith("Title:")


def contains_abstract_prefix(text: str) -> bool:
    return "\n\nAbstract:" in clean_text(text) or clean_text(text).startswith("Abstract:")


def get_abstract_part(text: str) -> str:
    text = clean_text(text)
    if "\n\nAbstract:" in text:
        return text.split("\n\nAbstract:", 1)[1].strip()
    if text.startswith("Abstract:"):
        return text[len("Abstract:"):].strip()
    return text


def get_last_words(text: str, n: int = 20) -> str:
    words = re.findall(r"\S+", clean_text(text))
    return " ".join(words[-n:])


def get_first_words(text: str, n: int = 20) -> str:
    words = re.findall(r"\S+", clean_text(text))
    return " ".join(words[:n])


def has_overlap_signal(text_a: str, text_b: str, overlap_window: int = 12) -> bool:
    """
    Heuristic overlap check:
    compare last few words of chunk A abstract with first few words of chunk B abstract.
    """
    a = get_last_words(get_abstract_part(text_a), overlap_window)
    b = get_first_words(get_abstract_part(text_b), overlap_window)
    return bool(a) and bool(b) and (a in get_abstract_part(text_b) or b in get_abstract_part(text_a))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--chunks", required=True, help="Path to chunks.parquet")
    parser.add_argument("--outdir", required=True, help="Output directory")
    parser.add_argument("--max-tokens", type=int, default=512, help="Embedding max token limit")
    parser.add_argument("--random-seed", type=int, default=42)
    parser.add_argument("--sample-size", type=int, default=50, help="Random chunk sample size")
    parser.add_argument("--multi-doc-sample-size", type=int, default=30, help="How many multi-chunk docs to sample")
    args = parser.parse_args()

    random.seed(args.random_seed)

    chunks_path = Path(args.chunks)
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    print("Loading chunks...")
    df = pd.read_parquet(chunks_path)

    required_cols = ["chunk_id", "text", "doc_id", "chunk_index", "total_chunks", "token_count"]
    for col in required_cols:
        if col not in df.columns:
            raise ValueError(f"Chunk file must contain column: {col}")

    df = df.copy()
    df["text"] = df["text"].apply(clean_text)

    # Basic automatic checks
    total_chunks = len(df)
    total_docs = df["doc_id"].nunique()

    over_limit_chunks = int((df["token_count"] > args.max_tokens).sum())
    empty_text_chunks = int((df["text"].str.len() == 0).sum())
    missing_title_prefix_chunks = int((~df["text"].apply(starts_with_title_prefix)).sum())
    missing_abstract_prefix_chunks = int((~df["text"].apply(contains_abstract_prefix)).sum())

    short_chunks_50 = int((df["token_count"] < 50).sum())
    short_chunks_30 = int((df["token_count"] < 30).sum())

    multi_chunk_docs = df[df["total_chunks"] > 1]["doc_id"].nunique()
    single_chunk_docs = df[df["total_chunks"] == 1]["doc_id"].nunique()

    # Consistency check: total_chunks vs actual group size
    group_sizes = df.groupby("doc_id").size().reset_index(name="actual_chunk_count")
    declared_sizes = df.groupby("doc_id")["total_chunks"].max().reset_index(name="declared_total_chunks")
    merged_sizes = group_sizes.merge(declared_sizes, on="doc_id", how="inner")
    inconsistent_total_chunks_docs = int(
        (merged_sizes["actual_chunk_count"] != merged_sizes["declared_total_chunks"]).sum()
    )

    # Multi-chunk overlap heuristic check
    overlap_checked_pairs = 0
    overlap_positive_pairs = 0

    for doc_id, group in df[df["total_chunks"] > 1].groupby("doc_id"):
        group = group.sort_values("chunk_index")
        rows = group.to_dict(orient="records")
        for i in range(len(rows) - 1):
            overlap_checked_pairs += 1
            if has_overlap_signal(rows[i]["text"], rows[i + 1]["text"]):
                overlap_positive_pairs += 1

    overlap_positive_pct = (
        overlap_positive_pairs / overlap_checked_pairs * 100
        if overlap_checked_pairs > 0 else 0.0
    )

    # Summary
    summary = {
        "validated_at": pd.Timestamp.now().isoformat(),
        "total_chunks": int(total_chunks),
        "total_docs": int(total_docs),
        "single_chunk_docs": int(single_chunk_docs),
        "multi_chunk_docs": int(multi_chunk_docs),
        "over_limit_chunks": int(over_limit_chunks),
        "empty_text_chunks": int(empty_text_chunks),
        "missing_title_prefix_chunks": int(missing_title_prefix_chunks),
        "missing_abstract_prefix_chunks": int(missing_abstract_prefix_chunks),
        "short_chunks_below_50_tokens": int(short_chunks_50),
        "short_chunks_below_30_tokens": int(short_chunks_30),
        "inconsistent_total_chunks_docs": int(inconsistent_total_chunks_docs),
        "overlap_checked_pairs": int(overlap_checked_pairs),
        "overlap_positive_pairs": int(overlap_positive_pairs),
        "overlap_positive_pct": round(overlap_positive_pct, 4),
        "avg_chunk_token_count": float(df["token_count"].mean()),
        "p95_chunk_token_count": float(df["token_count"].quantile(0.95)),
        "max_chunk_token_count": int(df["token_count"].max()),
    }

    with open(outdir / "chunk_validation_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    pd.DataFrame([{"metric": k, "value": v} for k, v in summary.items()]).to_csv(
        outdir / "chunk_validation_summary.csv",
        index=False
    )

    # Random sample of chunks for manual review
    sample_n = min(args.sample_size, len(df))
    chunk_sample = df.sample(n=sample_n, random_state=args.random_seed).copy()

    sample_cols = [c for c in [
        "chunk_id", "doc_id", "chunk_index", "total_chunks", "token_count",
        "chunk_strategy", "source_title", "text"
    ] if c in chunk_sample.columns]

    chunk_sample = chunk_sample[sample_cols]
    chunk_sample.to_csv(outdir / "chunk_validation_samples.csv", index=False)

    # Multi-chunk review sample
    multi_df = df[df["total_chunks"] > 1].copy()
    multi_review_rows: List[Dict[str, Any]] = []

    if not multi_df.empty:
        doc_ids = list(multi_df["doc_id"].drop_duplicates())
        sampled_doc_ids = random.sample(doc_ids, min(args.multi_doc_sample_size, len(doc_ids)))

        for doc_id in sampled_doc_ids:
            group = multi_df[multi_df["doc_id"] == doc_id].sort_values("chunk_index")
            rows = group.to_dict(orient="records")

            for i, row in enumerate(rows):
                overlap_note = ""
                if i < len(rows) - 1:
                    overlap_note = str(has_overlap_signal(row["text"], rows[i + 1]["text"]))

                multi_review_rows.append({
                    "doc_id": row.get("doc_id"),
                    "chunk_id": row.get("chunk_id"),
                    "chunk_index": row.get("chunk_index"),
                    "total_chunks": row.get("total_chunks"),
                    "token_count": row.get("token_count"),
                    "chunk_strategy": row.get("chunk_strategy"),
                    "source_title": row.get("source_title"),
                    "has_overlap_signal_with_next": overlap_note,
                    "text": row.get("text"),
                })

    multi_review_df = pd.DataFrame(multi_review_rows)
    multi_review_df.to_csv(outdir / "multi_chunk_review_samples.csv", index=False)

    print("Done.")
    print(f"Saved: {outdir / 'chunk_validation_summary.json'}")
    print(f"Saved: {outdir / 'chunk_validation_summary.csv'}")
    print(f"Saved: {outdir / 'chunk_validation_samples.csv'}")
    print(f"Saved: {outdir / 'multi_chunk_review_samples.csv'}")


if __name__ == "__main__":
    main()
