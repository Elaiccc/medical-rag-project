#!/usr/bin/env python3
"""
Block 3 final analysis: token-length analysis on title + main abstract.

Input:
- cleaned_articles.csv

Output:
- block3_text_token_lengths.csv
- block3_length_group_thresholds.csv
- block3_length_group_counts.csv
- block3_sampled_papers_by_length_group.csv
- block3_token_length_quantiles.csv
- block3_p99_plus_records.csv

Usage:
python3 scripts/w1/block3_token_length_analysis.py \
  --input "data/pmc/output_canonical_articles_cleaned/cleaned_articles.csv" \
  --outdir "data/pmc/output_block3_final" \
  --tokenizer "BAAI/bge-base-en-v1.5" \
  --sample-per-group 20
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path
from typing import List

import pandas as pd
from transformers import AutoTokenizer


def clean_text(text) -> str:
    if pd.isna(text):
        return ""
    text = str(text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def batched_token_lengths(texts: List[str], tokenizer, batch_size: int = 256) -> List[int]:
    lengths = []
    for i in range(0, len(texts), batch_size):
        batch = texts[i:i + batch_size]
        enc = tokenizer(
            batch,
            add_special_tokens=True,
            truncation=False,
            padding=False,
        )
        lengths.extend(len(ids) for ids in enc["input_ids"])
    return lengths


def assign_length_group(token_len: int, q33: float, q67: float) -> str:
    if token_len <= q33:
        return "short"
    elif token_len <= q67:
        return "medium"
    else:
        return "long"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, help="Path to cleaned_articles.csv")
    parser.add_argument("--outdir", required=True, help="Output directory")
    parser.add_argument(
        "--tokenizer",
        default="BAAI/bge-base-en-v1.5",
        help="Embedding tokenizer name or local path. Default: BAAI/bge-base-en-v1.5",
    )
    parser.add_argument(
        "--sample-per-group",
        type=int,
        default=20,
        help="How many papers to sample for each length group",
    )
    parser.add_argument(
        "--random-seed",
        type=int,
        default=42,
        help="Random seed for reproducible sampling",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=256,
        help="Batch size for tokenizer",
    )
    args = parser.parse_args()

    input_path = Path(args.input)
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    print("Loading cleaned articles...")
    df = pd.read_csv(input_path)

    required_cols = ["title", "main_abstract"]
    for col in required_cols:
        if col not in df.columns:
            raise ValueError(f"Input CSV must contain column: {col}")

    df = df.copy()
    df["title"] = df["title"].apply(clean_text)
    df["main_abstract"] = df["main_abstract"].apply(clean_text)

    # final analysis unit: title + abstract
    df["title_abstract_text"] = (
        df["title"].fillna("").astype(str).str.strip()
        + ". "
        + df["main_abstract"].fillna("").astype(str).str.strip()
    ).str.strip()

    print(f"Records in cleaned table: {len(df):,}")

    print(f"Loading tokenizer: {args.tokenizer}")
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, trust_remote_code=True)

    print("Computing token lengths on title + main abstract...")
    df["text_token_len"] = batched_token_lengths(
        df["title_abstract_text"].tolist(),
        tokenizer,
        batch_size=args.batch_size,
    )

    # base token-length table
    base_cols = [c for c in [
        "pmc_block",
        "pmc_id",
        "source_package",
        "article_file",
        "pmid_manifest",
        "pmid_xml",
        "text_token_len",
    ] if c in df.columns]
    df[base_cols].to_csv(outdir / "block3_text_token_lengths.csv", index=False)

    # quantiles
    q33 = df["text_token_len"].quantile(1 / 3)
    q67 = df["text_token_len"].quantile(2 / 3)
    q90 = df["text_token_len"].quantile(0.90)
    q95 = df["text_token_len"].quantile(0.95)
    q99 = df["text_token_len"].quantile(0.99)

    quantile_df = pd.DataFrame([
        {"quantile": "p33", "token_length": round(float(q33), 4)},
        {"quantile": "p67", "token_length": round(float(q67), 4)},
        {"quantile": "p90", "token_length": round(float(q90), 4)},
        {"quantile": "p95", "token_length": round(float(q95), 4)},
        {"quantile": "p99", "token_length": round(float(q99), 4)},
    ])
    quantile_df.to_csv(outdir / "block3_token_length_quantiles.csv", index=False)

    # length groups by tertiles
    df["length_group"] = df["text_token_len"].apply(lambda x: assign_length_group(x, q33, q67))

    short_upper = int(q33)
    medium_upper = int(q67)

    thresholds_df = pd.DataFrame([
        {
            "length_group": "short",
            "rule": f"<= {short_upper}",
            "short_max_inclusive": short_upper,
            "medium_min_exclusive": None,
            "medium_max_inclusive": None,
            "long_min_exclusive": None,
        },
        {
            "length_group": "medium",
            "rule": f"> {short_upper} and <= {medium_upper}",
            "short_max_inclusive": None,
            "medium_min_exclusive": short_upper,
            "medium_max_inclusive": medium_upper,
            "long_min_exclusive": None,
        },
        {
            "length_group": "long",
            "rule": f"> {medium_upper}",
            "short_max_inclusive": None,
            "medium_min_exclusive": None,
            "medium_max_inclusive": None,
            "long_min_exclusive": medium_upper,
        },
    ])
    thresholds_df.to_csv(outdir / "block3_length_group_thresholds.csv", index=False)

    # counts
    counts_df = (
        df.groupby("length_group")
        .size()
        .reset_index(name="paper_count")
    )

    counts_df = counts_df.merge(
        thresholds_df[["length_group", "rule"]],
        on="length_group",
        how="left"
    )

    group_order = {"short": 0, "medium": 1, "long": 2}
    counts_df["group_order"] = counts_df["length_group"].map(group_order)
    counts_df = counts_df.sort_values("group_order").drop(columns=["group_order"])

    counts_df.to_csv(outdir / "block3_length_group_counts.csv", index=False)

    # sample papers by group: only source + file + group
    sampled_parts = []
    for group in ["short", "medium", "long"]:
        sub = df[df["length_group"] == group].copy()
        n = min(args.sample_per_group, len(sub))
        sampled = sub.sample(n=n, random_state=args.random_seed)

        sample_cols = [c for c in ["length_group", "source_package", "article_file"] if c in sampled.columns]
        sampled_parts.append(sampled[sample_cols])

    sampled_df = pd.concat(sampled_parts, ignore_index=True)
    sampled_df.to_csv(outdir / "block3_sampled_papers_by_length_group.csv", index=False)

    # p99+ records for anomaly inspection
    p99_threshold = float(q99)
    p99_cols = [c for c in [
        "pmc_block",
        "pmc_id",
        "source_package",
        "article_file",
        "pmid_manifest",
        "pmid_xml",
        "text_token_len",
    ] if c in df.columns]

    p99_df = df[df["text_token_len"] >= p99_threshold][p99_cols].copy()
    p99_df = p99_df.sort_values("text_token_len", ascending=False)
    p99_df.to_csv(outdir / "block3_p99_plus_records.csv", index=False)

    print("Done.")
    print(f"Short: <= {short_upper} tokens")
    print(f"Medium: > {short_upper} and <= {medium_upper} tokens")
    print(f"Long: > {medium_upper} tokens")
    print(f"P99 threshold: >= {p99_threshold:.4f} tokens")
    print(f"Saved: {outdir / 'block3_text_token_lengths.csv'}")
    print(f"Saved: {outdir / 'block3_length_group_thresholds.csv'}")
    print(f"Saved: {outdir / 'block3_length_group_counts.csv'}")
    print(f"Saved: {outdir / 'block3_sampled_papers_by_length_group.csv'}")
    print(f"Saved: {outdir / 'block3_token_length_quantiles.csv'}")
    print(f"Saved: {outdir / 'block3_p99_plus_records.csv'}")


if __name__ == "__main__":
    main()
