#!/usr/bin/env python3
"""
Block 2 final analysis: domain content understanding based on title + main abstract.

Input:
- cleaned_articles.csv

Output:
- block2_structure_keyword_stats.csv
- block2_top_abbreviations.csv
- block2_top_words.csv

Usage:
python3 scripts/w1/block2_global_text_analysis.py \
  --input "data/pmc/output_canonical_articles_cleaned/cleaned_articles.csv" \
  --outdir "data/pmc/output_block2_final"
"""

from __future__ import annotations

import argparse
import re
from collections import Counter
from pathlib import Path

import pandas as pd


def clean_text(text) -> str:
    if pd.isna(text):
        return ""
    text = str(text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def contains_keyword(text: str, keyword: str) -> bool:
    return bool(re.search(rf"\b{re.escape(keyword)}\b", text, flags=re.IGNORECASE))


def tokenize_words(text: str) -> list[str]:
    return re.findall(r"\b[a-zA-Z][a-zA-Z\-']*\b", text.lower())


def extract_abbreviations(text: str) -> list[str]:
    """
    Extract abbreviation-like tokens such as EGFR, PCI, COPD, MRI, DNA.
    """
    return re.findall(r"\b[A-Z][A-Z0-9\-]{1,}\b", text)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, help="Path to cleaned_articles.csv")
    parser.add_argument("--outdir", required=True, help="Output directory")
    parser.add_argument("--top-n-words", type=int, default=100, help="Top N high-frequency words to export")
    parser.add_argument("--top-n-abbr", type=int, default=100, help="Top N abbreviations to export")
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

    # Combined text for block 2 lexical analysis
    df["title_abstract_text"] = (
        df["title"].fillna("").astype(str).str.strip()
        + ". "
        + df["main_abstract"].fillna("").astype(str).str.strip()
    ).str.strip()

    print(f"Records in cleaned table: {len(df):,}")

    # --------------------------------
    # 1) Structure keyword statistics
    # --------------------------------
    print("Computing structure keyword statistics on main abstracts...")
    structure_keywords = [
        "background",
        "objective",
        "objectives",
        "aim",
        "aims",
        "introduction",
        "methods",
        "method",
        "results",
        "conclusion",
        "conclusions",
        "discussion",
        "patients",
        "design",
    ]

    structure_rows = []
    for kw in structure_keywords:
        hit_mask = df["main_abstract"].apply(lambda x: contains_keyword(x, kw))
        structure_rows.append({
            "keyword": kw,
            "record_count": int(hit_mask.sum()),
            "record_pct": round(float(hit_mask.mean() * 100), 4),
        })

    structure_df = pd.DataFrame(structure_rows).sort_values(
        by=["record_count", "keyword"], ascending=[False, True]
    )
    structure_df.to_csv(outdir / "block2_structure_keyword_stats.csv", index=False)

    # --------------------------------
    # 2) Abbreviation statistics
    # --------------------------------
    print("Computing abbreviation statistics on title + main abstract...")
    abbr_counter = Counter()

    for text in df["title_abstract_text"]:
        abbr_counter.update(extract_abbreviations(text))

    abbr_rows = [
        {"abbreviation": abbr, "count": count}
        for abbr, count in abbr_counter.most_common(args.top_n_abbr)
    ]
    abbr_df = pd.DataFrame(abbr_rows)
    abbr_df.to_csv(outdir / "block2_top_abbreviations.csv", index=False)

    # --------------------------------
    # 3) High-frequency word statistics
    # --------------------------------
    print("Computing high-frequency words on title + main abstract...")
    stopwords = {
        "the", "a", "an", "and", "or", "of", "to", "in", "on", "for", "with",
        "by", "at", "from", "is", "are", "was", "were", "be", "been", "being",
        "this", "that", "these", "those", "it", "its", "as", "we", "our", "they",
        "their", "them", "he", "she", "his", "her", "but", "if", "than", "then",
        "which", "who", "whom", "into", "about", "between", "among", "also",
        "can", "could", "may", "might", "would", "should", "using", "used",
        "use", "based", "study", "studies", "paper", "article"
    }

    word_counter = Counter()
    for text in df["title_abstract_text"]:
        words = tokenize_words(text)
        words = [w for w in words if w not in stopwords and len(w) >= 3]
        word_counter.update(words)

    word_rows = [
        {"word": word, "count": count}
        for word, count in word_counter.most_common(args.top_n_words)
    ]
    word_df = pd.DataFrame(word_rows)
    word_df.to_csv(outdir / "block2_top_words.csv", index=False)

    print("Done.")
    print(f"Saved: {outdir / 'block2_structure_keyword_stats.csv'}")
    print(f"Saved: {outdir / 'block2_top_abbreviations.csv'}")
    print(f"Saved: {outdir / 'block2_top_words.csv'}")


if __name__ == "__main__":
    main()
