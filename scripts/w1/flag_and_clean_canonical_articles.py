#!/usr/bin/env python3
"""
Script 2: flag and clean canonical article table.

What it does:
1) Reads canonical_articles.csv
2) Flags problematic main abstracts:
   - missing
   - placeholder / invalid
   - extremely long by character length
3) Exports:
   - canonical_articles_flagged.csv
   - cleaned_articles.csv
   - abstract_flag_summary.csv

Usage example:
python3 scripts/w1/flag_and_clean_canonical_articles.py \
  --input "data/pmc/output_canonical_articles/canonical_articles.csv" \
  --outdir "data/pmc/output_canonical_articles_cleaned"
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path
from typing import Optional

import pandas as pd


# ----------------------------
# Helpers
# ----------------------------
def clean_text(text: Optional[str]) -> Optional[str]:
    if text is None:
        return None
    text = re.sub(r"\s+", " ", str(text)).strip()
    if text == "":
        return None
    return text


def missing_mask(series: pd.Series) -> pd.Series:
    return (
        series.astype("string")
        .fillna("")
        .str.strip()
        .str.lower()
        .isin(["", "n/a", "na", "none", "null", "nan", "0"])
    )


def placeholder_mask(series: pd.Series) -> pd.Series:
    """
    Detect placeholder or obviously invalid abstract text.
    This is stricter than missing_mask and focuses on fake abstracts.
    """
    s = series.astype("string").fillna("").str.strip().str.lower()

    exact_placeholders = {
        "x",
        "xx",
        "xxx",
        "n/a",
        "na",
        "none",
        "null",
        "not available",
        "no abstract",
        "no abstract available",
        "abstract not available",
        "not applicable",
        "to be added",
        "tba",
    }

    exact_mask = s.isin(exact_placeholders)

    # very short repeated x-like placeholders
    repeated_x_mask = s.str.fullmatch(r"x{1,10}", na=False)

    # common unavailable patterns
    unavailable_mask = s.str.fullmatch(
        r"(no\s+abstract(\s+available)?|abstract\s+not\s+available|not\s+available)",
        na=False
    )

    return exact_mask | repeated_x_mask | unavailable_mask


# ----------------------------
# Main
# ----------------------------
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, help="Path to canonical_articles.csv")
    parser.add_argument("--outdir", required=True, help="Output directory")
    parser.add_argument(
        "--extreme-long-char-threshold",
        type=int,
        default=12000,
        help="Character length threshold for flagging extreme-long main abstracts. Default: 12000",
    )
    args = parser.parse_args()

    input_path = Path(args.input)
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    print("Loading canonical article table...")
    df = pd.read_csv(input_path)

    required_cols = ["main_abstract"]
    for col in required_cols:
        if col not in df.columns:
            raise ValueError(f"Input CSV must contain column: {col}")

    # normalize abstract text column lightly
    df["main_abstract"] = df["main_abstract"].apply(clean_text)

    print("Flagging missing abstracts...")
    df["abstract_missing"] = missing_mask(df["main_abstract"])

    print("Flagging placeholder / invalid abstracts...")
    df["abstract_placeholder_or_invalid"] = placeholder_mask(df["main_abstract"])

    # if char length column is absent, compute it
    if "main_abstract_char_len" not in df.columns:
        df["main_abstract_char_len"] = df["main_abstract"].fillna("").astype(str).str.len()

    print("Flagging extremely long abstracts by character length...")
    df["abstract_extreme_long_chars"] = df["main_abstract_char_len"] >= args.extreme_long_char_threshold

    # final validity flag
    df["is_valid_main_abstract"] = ~(
        df["abstract_missing"]
        | df["abstract_placeholder_or_invalid"]
        | df["abstract_extreme_long_chars"]
    )

    # Save flagged full table
    flagged_path = outdir / "canonical_articles_flagged.csv"
    df.to_csv(flagged_path, index=False)

    # Save cleaned main table
    cleaned_df = df[df["is_valid_main_abstract"]].copy()
    cleaned_path = outdir / "cleaned_articles.csv"
    cleaned_df.to_csv(cleaned_path, index=False)

    # Summary table
    total_n = len(df)
    valid_n = int(df["is_valid_main_abstract"].sum())
    missing_n = int(df["abstract_missing"].sum())
    placeholder_n = int(df["abstract_placeholder_or_invalid"].sum())
    extreme_long_n = int(df["abstract_extreme_long_chars"].sum())

    summary = pd.DataFrame([
        {"metric": "total_records", "value": total_n},
        {"metric": "valid_main_abstract_records", "value": valid_n},
        {"metric": "valid_main_abstract_pct", "value": round(valid_n / total_n * 100, 4) if total_n else 0.0},
        {"metric": "abstract_missing_records", "value": missing_n},
        {"metric": "abstract_missing_pct", "value": round(missing_n / total_n * 100, 4) if total_n else 0.0},
        {"metric": "abstract_placeholder_or_invalid_records", "value": placeholder_n},
        {"metric": "abstract_placeholder_or_invalid_pct", "value": round(placeholder_n / total_n * 100, 4) if total_n else 0.0},
        {"metric": "abstract_extreme_long_chars_records", "value": extreme_long_n},
        {"metric": "abstract_extreme_long_chars_pct", "value": round(extreme_long_n / total_n * 100, 4) if total_n else 0.0},
    ])
    summary_path = outdir / "abstract_flag_summary.csv"
    summary.to_csv(summary_path, index=False)

    print("Done.")
    print(f"Saved: {flagged_path}")
    print(f"Saved: {cleaned_path}")
    print(f"Saved: {summary_path}")


if __name__ == "__main__":
    main()
