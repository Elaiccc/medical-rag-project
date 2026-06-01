#!/usr/bin/env python3
"""
Block 1 final analysis script.

Input:
- canonical_articles_flagged.csv
- cleaned_articles.csv

Output:
- block1_field_completeness_summary.csv
- block1_metadata_summary.csv
- block1_cleaning_summary.csv
- block1_package_summary.csv
- block1_report.md

Usage:
python3 scripts/w1/block1_final_analysis.py \
  --flagged "data/pmc/output_canonical_articles_cleaned/canonical_articles_flagged.csv" \
  --cleaned "data/pmc/output_canonical_articles_cleaned/cleaned_articles.csv" \
  --outdir "data/pmc/output_block1_final"
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path
from typing import Optional, Tuple

import pandas as pd


def missing_mask(series: pd.Series) -> pd.Series:
    return (
        series.astype("string")
        .fillna("")
        .str.strip()
        .str.lower()
        .isin(["", "n/a", "na", "none", "null", "nan", "0"])
    )


def missing_count_and_pct(df: pd.DataFrame, col: str) -> Tuple[int, float]:
    mask = missing_mask(df[col])
    return int(mask.sum()), float(mask.mean() * 100)


def build_report(
    flagged_df: pd.DataFrame,
    cleaned_df: pd.DataFrame,
    field_summary: pd.DataFrame,
    metadata_summary: pd.DataFrame,
    cleaning_summary: pd.DataFrame,
    package_summary: pd.DataFrame,
) -> str:
    total_n = len(flagged_df)
    cleaned_n = len(cleaned_df)

    def get_metric(df: pd.DataFrame, metric: str) -> Optional[float]:
        sub = df[df["metric"] == metric]
        if sub.empty:
            return None
        return sub["value"].iloc[0]

    abstract_missing_pct = get_metric(cleaning_summary, "abstract_missing_pct")
    placeholder_pct = get_metric(cleaning_summary, "abstract_placeholder_or_invalid_pct")
    extreme_long_pct = get_metric(cleaning_summary, "abstract_extreme_long_chars_pct")
    valid_pct = get_metric(cleaning_summary, "valid_main_abstract_pct")

    lines = []
    lines.append("# Block 1 Final Report: Data Structure Analysis")
    lines.append("")
    lines.append("## 1) Dataset scope")
    lines.append(f"- Total records analyzed: **{total_n:,}**")
    lines.append(f"- Records retained as valid main abstracts: **{cleaned_n:,}**")
    if valid_pct is not None:
        lines.append(f"- Valid main abstract rate: **{valid_pct:.4f}%**")
    lines.append("")

    lines.append("## 2) Field completeness")
    for _, row in field_summary.iterrows():
        lines.append(
            f"- `{row['field']}`: missing **{int(row['missing_n']):,} / {int(row['total_n']):,} "
            f"({float(row['missing_pct']):.4f}%)**"
        )
    lines.append("")

    lines.append("## 3) Cleaning strategy")
    if abstract_missing_pct is not None:
        if abstract_missing_pct > 1.0:
            lines.append(
                f"- Main abstract missing rate is **{abstract_missing_pct:.4f}%**, which is well above the 1% threshold. "
                f"Therefore, records without a valid main abstract should be **dropped** rather than filled using the title."
            )
        else:
            lines.append(
                f"- Main abstract missing rate is **{abstract_missing_pct:.4f}%**, below the 1% threshold."
            )

    if placeholder_pct is not None:
        lines.append(
            f"- Placeholder or invalid abstracts account for **{placeholder_pct:.4f}%** of records and should also be excluded from downstream analysis."
        )

    if extreme_long_pct is not None:
        lines.append(
            f"- Extremely long abstracts account for **{extreme_long_pct:.4f}%** of records. These records should be isolated for further inspection rather than directly mixed into the main corpus."
        )
    lines.append("")

    lines.append("## 4) Metadata usability")
    journal_missing = field_summary[field_summary["field"] == "journal"]["missing_pct"].iloc[0]
    pub_date_missing = field_summary[field_summary["field"] == "pub_date"]["missing_pct"].iloc[0]
    pmid_manifest_missing = field_summary[field_summary["field"] == "pmid_manifest"]["missing_pct"].iloc[0]
    pmid_xml_missing = field_summary[field_summary["field"] == "pmid_xml"]["missing_pct"].iloc[0]

    lines.append(
        f"- `journal` missing rate is **{journal_missing:.4f}%**, indicating that it is highly suitable for future metadata filtering such as journal-based retrieval."
    )
    lines.append(
        f"- `pub_date` missing rate is **{pub_date_missing:.4f}%**, indicating that it is highly suitable for year-based or recent-year filtering."
    )
    lines.append(
        f"- `pmid_manifest` missing rate is **{pmid_manifest_missing:.4f}%**, and `pmid_xml` missing rate is **{pmid_xml_missing:.4f}%**. PMID remains useful for record trace-back, but it is not universally available."
    )
    lines.append("")

    lines.append("## 5) Package-level coverage")
    for _, row in package_summary.sort_values("pmc_block").iterrows():
        lines.append(
            f"- PMC{row['pmc_block']}: total **{int(row['total_records']):,}**, "
            f"valid **{int(row['valid_main_abstract_records']):,}**, "
            f"missing **{int(row['missing_main_abstract_records']):,}**"
        )
    lines.append("")

    lines.append("## 6) Final takeaway")
    lines.append(
        "- For subsequent analysis and corpus construction, the recommended practice is to retain only records with a valid main abstract and to exclude records that are missing, placeholder-like, or extremely abnormal in abstract length."
    )
    lines.append("")

    return "\n".join(lines)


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

    print("Loading flagged and cleaned tables...")
    flagged_df = pd.read_csv(flagged_path)
    cleaned_df = pd.read_csv(cleaned_path)

    # ----------------------------
    # 1) Field completeness summary
    # ----------------------------
    print("Computing field completeness summary...")
    fields = [
        "title",
        "main_abstract",
        "journal",
        "pub_date",
        "pmid_manifest",
        "pmid_xml",
    ]

    field_rows = []
    for col in fields:
        if col in flagged_df.columns:
            missing_n, missing_pct = missing_count_and_pct(flagged_df, col)
            field_rows.append({
                "field": col,
                "missing_n": missing_n,
                "total_n": len(flagged_df),
                "missing_pct": round(missing_pct, 4),
            })

    field_summary = pd.DataFrame(field_rows)
    field_summary.to_csv(outdir / "block1_field_completeness_summary.csv", index=False)

    # ----------------------------
    # 2) Metadata usability summary
    # ----------------------------
    print("Computing metadata summary...")
    metadata_rows = []

    if "journal" in flagged_df.columns:
        metadata_rows.append({
            "field": "journal",
            "usable_for_filtering": True,
            "note": "Suitable for future journal-based metadata filtering if normalization is needed."
        })

    if "pub_date" in flagged_df.columns:
        metadata_rows.append({
            "field": "pub_date",
            "usable_for_filtering": True,
            "note": "Suitable for future year-based or recent-year filtering."
        })

    if "pmid_manifest" in flagged_df.columns or "pmid_xml" in flagged_df.columns:
        metadata_rows.append({
            "field": "pmid",
            "usable_for_filtering": False,
            "note": "Useful for trace-back and record attribution, but not appropriate as a universal filter since it is not fully complete."
        })

    metadata_summary = pd.DataFrame(metadata_rows)
    metadata_summary.to_csv(outdir / "block1_metadata_summary.csv", index=False)

    # ----------------------------
    # 3) Cleaning summary
    # ----------------------------
    print("Computing cleaning summary...")
    total_n = len(flagged_df)

    def metric_row(metric: str, value):
        return {"metric": metric, "value": value}

    cleaning_rows = []

    valid_n = int(flagged_df["is_valid_main_abstract"].sum()) if "is_valid_main_abstract" in flagged_df.columns else len(cleaned_df)
    cleaning_rows.append(metric_row("total_records", total_n))
    cleaning_rows.append(metric_row("valid_main_abstract_records", valid_n))
    cleaning_rows.append(metric_row("valid_main_abstract_pct", round(valid_n / total_n * 100, 4) if total_n else 0.0))

    for col in [
        "abstract_missing",
        "abstract_placeholder_or_invalid",
        "abstract_extreme_long_chars",
    ]:
        if col in flagged_df.columns:
            n = int(flagged_df[col].sum())
            pct = round(n / total_n * 100, 4) if total_n else 0.0
            cleaning_rows.append(metric_row(f"{col}_records", n))
            cleaning_rows.append(metric_row(f"{col}_pct", pct))

    cleaning_summary = pd.DataFrame(cleaning_rows)
    cleaning_summary.to_csv(outdir / "block1_cleaning_summary.csv", index=False)

    # ----------------------------
    # 4) Package-level summary
    # ----------------------------
    print("Computing package-level summary...")
    package_rows = []
    if "pmc_block" in flagged_df.columns:
        for pmc_block, group in flagged_df.groupby("pmc_block"):
            total_records = len(group)
            valid_records = int(group["is_valid_main_abstract"].sum()) if "is_valid_main_abstract" in group.columns else total_records
            missing_records = int(group["abstract_missing"].sum()) if "abstract_missing" in group.columns else 0

            package_rows.append({
                "pmc_block": pmc_block,
                "total_records": total_records,
                "valid_main_abstract_records": valid_records,
                "missing_main_abstract_records": missing_records,
            })

    package_summary = pd.DataFrame(package_rows)
    package_summary.to_csv(outdir / "block1_package_summary.csv", index=False)

    # ----------------------------
    # 5) Report
    # ----------------------------
    print("Building block1 report...")
    report = build_report(
        flagged_df=flagged_df,
        cleaned_df=cleaned_df,
        field_summary=field_summary,
        metadata_summary=metadata_summary,
        cleaning_summary=cleaning_summary,
        package_summary=package_summary,
    )
    (outdir / "block1_report.md").write_text(report, encoding="utf-8")

    print("Done.")
    print(f"Saved: {outdir / 'block1_field_completeness_summary.csv'}")
    print(f"Saved: {outdir / 'block1_metadata_summary.csv'}")
    print(f"Saved: {outdir / 'block1_cleaning_summary.csv'}")
    print(f"Saved: {outdir / 'block1_package_summary.csv'}")
    print(f"Saved: {outdir / 'block1_report.md'}")


if __name__ == "__main__":
    main()
