#!/usr/bin/env python3
"""
Prepare review file for extreme-long title+abstract records.

Input:
- cleaned_articles.csv
- block4_extreme_long_records.csv

Output:
- block4_extreme_long_review.csv

Usage:
python3 scripts/w1/block4_extreme_long_review_prep.py \
  --cleaned "data/pmc/output_canonical_articles_cleaned/cleaned_articles.csv" \
  --extreme "data/pmc/output_block4_final/block4_extreme_long_records.csv" \
  --outdir "data/pmc/output_block4_review"
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cleaned", required=True, help="Path to cleaned_articles.csv")
    parser.add_argument("--extreme", required=True, help="Path to block4_extreme_long_records.csv")
    parser.add_argument("--outdir", required=True, help="Output directory")
    args = parser.parse_args()

    cleaned_path = Path(args.cleaned)
    extreme_path = Path(args.extreme)
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    print("Loading cleaned articles...")
    cleaned_df = pd.read_csv(cleaned_path)

    print("Loading extreme-long records...")
    extreme_df = pd.read_csv(extreme_path)

    join_keys = [c for c in ["pmc_block", "pmc_id", "article_file"] if c in cleaned_df.columns and c in extreme_df.columns]
    if not join_keys:
        raise ValueError("No common join keys found between cleaned table and extreme-long table.")

    print(f"Joining on keys: {join_keys}")
    merged = extreme_df.merge(cleaned_df, on=join_keys, how="left", suffixes=("", "_cleaned"))

    # choose useful review columns
    review_cols = [c for c in [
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
        "title",
        "main_abstract",
    ] if c in merged.columns]

    review_df = merged[review_cols].copy()

    out_path = outdir / "block4_extreme_long_review.csv"
    review_df.to_csv(out_path, index=False)

    print("Done.")
    print(f"Saved: {out_path}")


if __name__ == "__main__":
    main()
