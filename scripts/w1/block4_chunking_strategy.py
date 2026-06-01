#!/usr/bin/env python3
"""
Block 4 final analysis: chunking strategy design based on BGE token limit.

Input:
- cleaned_articles.csv
- block3_text_token_lengths.csv

Output:
- block4_chunking_strategy_summary.csv
- block4_chunking_flags.csv
- block4_needs_chunking.csv
- block4_extreme_long_records.csv

Usage:
python3 scripts/w1/block4_chunking_strategy.py \
  --cleaned "data/pmc/output_canonical_articles_cleaned/cleaned_articles.csv" \
  --token-lengths "data/pmc/output_block3_final/block3_text_token_lengths.csv" \
  --outdir "data/pmc/output_block4_final" \
  --embedding-max-tokens 512 \
  --extreme-long-threshold 708
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cleaned", required=True, help="Path to cleaned_articles.csv")
    parser.add_argument("--token-lengths", required=True, help="Path to block3_text_token_lengths.csv")
    parser.add_argument("--outdir", required=True, help="Output directory")
    parser.add_argument(
        "--embedding-max-tokens",
        type=int,
        default=512,
        help="Embedding model max token limit. Default: 512 for BGE",
    )
    parser.add_argument(
        "--extreme-long-threshold",
        type=float,
        default=708,
        help="Threshold for extreme long records, usually p99 from block3. Default: 708",
    )
    args = parser.parse_args()

    cleaned_path = Path(args.cleaned)
    token_lengths_path = Path(args.token_lengths)
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    print("Loading cleaned articles and token lengths...")
    cleaned_df = pd.read_csv(cleaned_path)
    token_df = pd.read_csv(token_lengths_path)

    join_keys = [c for c in ["pmc_block", "pmc_id", "article_file"] if c in cleaned_df.columns and c in token_df.columns]
    if not join_keys:
        raise ValueError("No common join keys found between cleaned table and token-length table.")

    print(f"Joining on keys: {join_keys}")
    df = cleaned_df.merge(token_df, on=join_keys, how="inner")

    if "text_token_len" not in df.columns:
        raise ValueError("Joined table must contain 'text_token_len'.")

    max_tokens = args.embedding_max_tokens
    extreme_threshold = args.extreme_long_threshold

    print("Assigning chunking flags...")
    df["needs_chunking"] = df["text_token_len"] > max_tokens
    df["is_extreme_long"] = df["text_token_len"] >= extreme_threshold

    def strategy_label(row):
        if row["is_extreme_long"]:
            return "extreme_long_check_first"
        elif row["needs_chunking"]:
            return "sliding_window_chunking"
        else:
            return "keep_as_single_unit"

    df["recommended_strategy"] = df.apply(strategy_label, axis=1)

    # full strategy flags table
    flag_cols = [c for c in [
        "pmc_block",
        "pmc_id",
        "source_package",
        "article_file",
        "pmid_manifest",
        "pmid_xml",
        "text_token_len",
        "needs_chunking",
        "is_extreme_long",
        "recommended_strategy",
    ] if c in df.columns]
    flags_df = df[flag_cols].copy()
    flags_df.to_csv(outdir / "block4_chunking_flags.csv", index=False)

    # records that need chunking
    needs_chunking_df = flags_df[flags_df["needs_chunking"]].copy()
    needs_chunking_df.to_csv(outdir / "block4_needs_chunking.csv", index=False)

    # extreme long records
    extreme_df = flags_df[flags_df["is_extreme_long"]].copy()
    extreme_df.to_csv(outdir / "block4_extreme_long_records.csv", index=False)

    total_n = len(flags_df)
    single_n = int((flags_df["recommended_strategy"] == "keep_as_single_unit").sum())
    chunk_n = int((flags_df["recommended_strategy"] == "sliding_window_chunking").sum())
    extreme_n = int((flags_df["recommended_strategy"] == "extreme_long_check_first").sum())

    summary = pd.DataFrame([
        {"metric": "total_records", "value": total_n},
        {"metric": "embedding_max_tokens", "value": max_tokens},
        {"metric": "extreme_long_threshold", "value": extreme_threshold},
        {"metric": "keep_as_single_unit_records", "value": single_n},
        {"metric": "keep_as_single_unit_pct", "value": round(single_n / total_n * 100, 4) if total_n else 0.0},
        {"metric": "sliding_window_chunking_records", "value": chunk_n},
        {"metric": "sliding_window_chunking_pct", "value": round(chunk_n / total_n * 100, 4) if total_n else 0.0},
        {"metric": "extreme_long_check_first_records", "value": extreme_n},
        {"metric": "extreme_long_check_first_pct", "value": round(extreme_n / total_n * 100, 4) if total_n else 0.0},
    ])
    summary.to_csv(outdir / "block4_chunking_strategy_summary.csv", index=False)

    print("Done.")
    print(f"Saved: {outdir / 'block4_chunking_strategy_summary.csv'}")
    print(f"Saved: {outdir / 'block4_chunking_flags.csv'}")
    print(f"Saved: {outdir / 'block4_needs_chunking.csv'}")
    print(f"Saved: {outdir / 'block4_extreme_long_records.csv'}")


if __name__ == "__main__":
    main()
