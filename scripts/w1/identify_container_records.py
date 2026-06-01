#!/usr/bin/env python3
"""
Identify non-article container-like records from flagged canonical table.

Goal:
Find records that do not behave like single-paper title+abstract units,
but instead resemble container/listing pages such as:
- conference paper listings
- annual meeting abstracts
- proceedings / supplement collections
- paper index / collection pages

Input:
- canonical_articles_flagged.csv
- cleaned_articles.csv

Output:
- non_article_container_records.csv
- non_article_container_summary.csv

Usage:
python3 scripts/w1/identify_container_records.py \
  --flagged "data/pmc/output_canonical_articles_cleaned/canonical_articles_flagged.csv" \
  --cleaned "data/pmc/output_canonical_articles_cleaned/cleaned_articles.csv" \
  --outdir "data/pmc/output_container_records"
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path
from typing import List

import pandas as pd


def clean_text(text) -> str:
    if pd.isna(text):
        return ""
    text = str(text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def contains_any_pattern(text: str, patterns: List[str]) -> bool:
    text = text.lower()
    return any(re.search(p, text) for p in patterns)


def count_pattern_hits(text: str, patterns: List[str]) -> int:
    text = text.lower()
    return sum(1 for p in patterns if re.search(p, text))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--flagged", required=True, help="Path to canonical_articles_flagged.csv")
    parser.add_argument("--cleaned", required=True, help="Path to cleaned_articles.csv")
    parser.add_argument("--outdir", required=True, help="Output directory")
    args = parser.parse_args()

    flagged_path = Path(args.flagged)
    cleaned_path = Path(args.cleaned)
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    print("Loading flagged table...")
    flagged_df = pd.read_csv(flagged_path)

    print("Loading cleaned table...")
    cleaned_df = pd.read_csv(cleaned_path)

    for col in ["title", "main_abstract", "article_file"]:
        if col not in flagged_df.columns:
            raise ValueError(f"Flagged CSV must contain column: {col}")

    flagged_df = flagged_df.copy()
    flagged_df["title"] = flagged_df["title"].apply(clean_text)
    flagged_df["main_abstract"] = flagged_df["main_abstract"].apply(clean_text)

    # mark membership in cleaned set
    cleaned_keys = set(cleaned_df["article_file"].astype(str).tolist()) if "article_file" in cleaned_df.columns else set()
    flagged_df["in_cleaned_articles"] = flagged_df["article_file"].astype(str).isin(cleaned_keys)

    # only inspect records outside cleaned_articles
    candidate_df = flagged_df[~flagged_df["in_cleaned_articles"]].copy()

    print(f"Records outside cleaned_articles: {len(candidate_df):,}")

    # --------------------------------------------------
    # Heuristic rules for container/listing-like records
    # --------------------------------------------------
    title_patterns = [
        r"\bpapers\b",
        r"\babstracts\b",
        r"\bproceedings\b",
        r"\bconference\b",
        r"\bmeeting\b",
        r"\bannual meeting\b",
        r"\bsymposium\b",
        r"\bcongress\b",
        r"\bworkshop\b",
        r"\bsupplement\b",
        r"\bprogram\b",
        r"\bposter(s)?\b",
        r"\boral presentation(s)?\b",
        r"\bselected papers\b",
        r"\bbook of abstracts\b",
        r"\bcollection\b",
        r"\bissue\b",
    ]

    abstract_patterns = [
        r"\bthis issue contains\b",
        r"\bthis supplement contains\b",
        r"\bthe following abstracts\b",
        r"\bconference abstracts\b",
        r"\bmeeting abstracts\b",
        r"\bselected papers\b",
        r"\bposter presentations\b",
        r"\boral presentations\b",
        r"\bproceedings of\b",
        r"\babstracts of\b",
        r"\bbook of abstracts\b",
        r"\bannual meeting\b",
        r"\bconference\b",
        r"\bsymposium\b",
        r"\bcongress\b",
        r"\bworkshop\b",
    ]

    # feature flags
    candidate_df["title_container_signal"] = candidate_df["title"].apply(
        lambda x: contains_any_pattern(x, title_patterns)
    )
    candidate_df["abstract_container_signal"] = candidate_df["main_abstract"].apply(
        lambda x: contains_any_pattern(x, abstract_patterns)
    )

    candidate_df["title_pattern_hit_count"] = candidate_df["title"].apply(
        lambda x: count_pattern_hits(x, title_patterns)
    )
    candidate_df["abstract_pattern_hit_count"] = candidate_df["main_abstract"].apply(
        lambda x: count_pattern_hits(x, abstract_patterns)
    )

    # stronger suspicion if title or abstract looks like a container/list page
    candidate_df["container_record_suspect"] = (
        candidate_df["title_container_signal"]
        | candidate_df["abstract_container_signal"]
        | ((candidate_df["title_pattern_hit_count"] + candidate_df["abstract_pattern_hit_count"]) >= 2)
    )

    suspect_df = candidate_df[candidate_df["container_record_suspect"]].copy()

    out_cols = [c for c in [
        "pmc_block",
        "pmc_id",
        "source_package",
        "article_file",
        "pmid_manifest",
        "pmid_xml",
        "title",
        "main_abstract",
        "title_container_signal",
        "abstract_container_signal",
        "title_pattern_hit_count",
        "abstract_pattern_hit_count",
        "container_record_suspect",
    ] if c in suspect_df.columns]

    suspect_df = suspect_df[out_cols]
    suspect_df.to_csv(outdir / "non_article_container_records.csv", index=False)

    summary = pd.DataFrame([
        {"metric": "total_flagged_records", "value": int(len(flagged_df))},
        {"metric": "records_outside_cleaned_articles", "value": int(len(candidate_df))},
        {"metric": "container_record_suspects", "value": int(len(suspect_df))},
        {
            "metric": "container_record_suspects_pct_within_non_cleaned",
            "value": round(float(len(suspect_df) / len(candidate_df) * 100), 4) if len(candidate_df) else 0.0,
        },
    ])
    summary.to_csv(outdir / "non_article_container_summary.csv", index=False)

    print("Done.")
    print(f"Saved: {outdir / 'non_article_container_records.csv'}")
    print(f"Saved: {outdir / 'non_article_container_summary.csv'}")


if __name__ == "__main__":
    main()
