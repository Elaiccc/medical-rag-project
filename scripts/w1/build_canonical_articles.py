#!/usr/bin/env python3
"""
Build canonical article table from PMC XML.

This script creates the ONLY trusted base table for later analysis.

Output:
- canonical_articles.csv
- canonical_extraction_errors.csv

Usage:
python3 scripts/w1/build_canonical_articles.py \
  --manifest "data/pmc/oa_comm_xml.PMC0-5.csv" \
  --pmc-root "data/pmc" \
  --outdir "data/pmc/output_canonical_articles"
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path
from typing import Dict, Optional, List
import xml.etree.ElementTree as ET

import pandas as pd


EXCLUDED_ABSTRACT_TYPES = {
    "author-summary",
    "authors-summary",
    "summary",
    "plain-language-summary",
    "plain-language",
    "teaser",
    "graphical",
    "graphical-abstract",
    "translated-abstract",
    "video-abstract",
    "editor-summary",
}


def clean_text(text: Optional[str]) -> Optional[str]:
    if text is None:
        return None
    text = re.sub(r"\s+", " ", str(text)).strip()
    low = text.lower()
    if low in {"", "n/a", "na", "none", "null", "nan", "0"}:
        return None
    return text or None


def normalize_month(month: Optional[str]) -> Optional[str]:
    if month is None:
        return None
    m = clean_text(month)
    if not m:
        return None

    month_map = {
        "1": "01", "01": "01", "jan": "01", "january": "01",
        "2": "02", "02": "02", "feb": "02", "february": "02",
        "3": "03", "03": "03", "mar": "03", "march": "03",
        "4": "04", "04": "04", "apr": "04", "april": "04",
        "5": "05", "05": "05", "may": "05",
        "6": "06", "06": "06", "jun": "06", "june": "06",
        "7": "07", "07": "07", "jul": "07", "july": "07",
        "8": "08", "08": "08", "aug": "08", "august": "08",
        "9": "09", "09": "09", "sep": "09", "sept": "09", "september": "09",
        "10": "10", "oct": "10", "october": "10",
        "11": "11", "nov": "11", "november": "11",
        "12": "12", "dec": "12", "december": "12",
    }

    key = m.strip().lower().rstrip(".")
    return month_map.get(key)


def strip_tag(tag: str) -> str:
    if "}" in tag:
        return tag.split("}", 1)[1]
    return tag


def infer_block_from_filename(article_file: str) -> Optional[str]:
    basename = Path(str(article_file)).name
    m = re.search(r"PMC(\d+)\.xml$", basename, re.IGNORECASE)
    if not m:
        return None
    pmc_num = int(m.group(1))
    return f"{pmc_num // 1_000_000:03d}"


def extract_pmc_id(article_file: str) -> Optional[str]:
    basename = Path(str(article_file)).name
    m = re.search(r"(PMC\d+)\.xml$", basename, re.IGNORECASE)
    if not m:
        return None
    return m.group(1)


def find_extracted_dirs(pmc_root: Path) -> Dict[str, Path]:
    mapping = {}
    for p in pmc_root.iterdir():
        if p.is_dir():
            m = re.match(r"PMC(\d{3})", p.name)
            if m:
                mapping[m.group(1)] = p
    return mapping


def get_direct_child(elem, name: str):
    for child in list(elem):
        if strip_tag(child.tag) == name:
            return child
    return None


def get_direct_children(elem, name: str):
    return [child for child in list(elem) if strip_tag(child.tag) == name]


def get_title(root) -> Optional[str]:
    front = get_direct_child(root, "front")
    if front is None:
        return None
    article_meta = get_direct_child(front, "article-meta")
    if article_meta is None:
        return None
    title_group = get_direct_child(article_meta, "title-group")
    if title_group is None:
        return None
    article_title = get_direct_child(title_group, "article-title")
    if article_title is None:
        return None
    return clean_text(" ".join(article_title.itertext()))


def get_main_abstract(root) -> Optional[str]:
    front = get_direct_child(root, "front")
    if front is None:
        return None

    article_meta = get_direct_child(front, "article-meta")
    if article_meta is None:
        return None

    abstract_nodes = []
    for child in get_direct_children(article_meta, "abstract"):
        abstract_type = str(child.attrib.get("abstract-type", "")).strip().lower()
        if abstract_type in EXCLUDED_ABSTRACT_TYPES:
            continue

        txt = clean_text(" ".join(child.itertext()))
        if txt:
            abstract_nodes.append(txt)

    if not abstract_nodes:
        return None

    return clean_text(" ".join(abstract_nodes))


def get_journal(root) -> Optional[str]:
    front = get_direct_child(root, "front")
    if front is None:
        return None

    journal_meta = get_direct_child(front, "journal-meta")
    if journal_meta is None:
        return None

    title_group = get_direct_child(journal_meta, "journal-title-group")
    if title_group is not None:
        journal_title = get_direct_child(title_group, "journal-title")
        if journal_title is not None:
            txt = clean_text(" ".join(journal_title.itertext()))
            if txt:
                return txt

    # fallback
    for child in journal_meta.iter():
        if strip_tag(child.tag) == "journal-title":
            txt = clean_text(" ".join(child.itertext()))
            if txt:
                return txt

    return None


def get_pub_date(root) -> Optional[str]:
    front = get_direct_child(root, "front")
    if front is None:
        return None

    article_meta = get_direct_child(front, "article-meta")
    if article_meta is None:
        return None

    pub_dates = get_direct_children(article_meta, "pub-date")
    if not pub_dates:
        return None

    preferred_types = ["epub", "ppub", "pub", "collection"]

    candidates = []
    for pd_tag in pub_dates:
        pub_type = str(pd_tag.attrib.get("pub-type", "") or pd_tag.attrib.get("publication-format", "")).lower()

        year = month = day = season = None
        for child in list(pd_tag):
            name = strip_tag(child.tag)
            txt = clean_text(" ".join(child.itertext()))
            if name == "year":
                year = txt
            elif name == "month":
                month = txt
            elif name == "day":
                day = txt
            elif name == "season":
                season = txt

        if year:
            parts = [year]
            norm_month = normalize_month(month)
            if norm_month:
                parts.append(norm_month)

            clean_day = clean_text(day)
            if clean_day:
                if clean_day.isdigit():
                    parts.append(clean_day.zfill(2))
                else:
                    parts.append(clean_day)

            date_str = "-".join(parts)
        elif season:
            date_str = season
        else:
            date_str = clean_text(" ".join(pd_tag.itertext()))

        if date_str:
            candidates.append((pub_type, date_str))

    if not candidates:
        return None

    for pref in preferred_types:
        for pub_type, date_str in candidates:
            if pref in pub_type:
                return date_str

    return candidates[0][1]


def get_pmid_xml(root) -> Optional[str]:
    for elem in root.iter():
        if strip_tag(elem.tag) == "article-id":
            if str(elem.attrib.get("pub-id-type", "")).lower() == "pmid":
                txt = clean_text(" ".join(elem.itertext()))
                if txt:
                    return txt
    return None


def parse_one_xml(xml_path: Path) -> Dict[str, Optional[str]]:
    tree = ET.parse(xml_path)
    root = tree.getroot()

    title = get_title(root)
    main_abstract = get_main_abstract(root)
    journal = get_journal(root)
    pub_date = get_pub_date(root)
    pmid_xml = get_pmid_xml(root)

    return {
        "title": title,
        "main_abstract": main_abstract,
        "journal": journal,
        "pub_date": pub_date,
        "pmid_xml": pmid_xml,
        "main_abstract_char_len": len(main_abstract) if main_abstract else 0,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", required=True, help="Path to merged manifest CSV")
    parser.add_argument("--pmc-root", required=True, help="Root folder containing extracted PMC directories")
    parser.add_argument("--outdir", required=True, help="Output directory")
    args = parser.parse_args()

    manifest_path = Path(args.manifest)
    pmc_root = Path(args.pmc_root)
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    print("Loading manifest...")
    df_manifest = pd.read_csv(manifest_path).copy()
    if "Article File" not in df_manifest.columns:
        raise ValueError("Manifest CSV must contain 'Article File'.")

    folder_map = find_extracted_dirs(pmc_root)
    if not folder_map:
        raise ValueError(f"No extracted PMC directories found under: {pmc_root}")

    df_manifest["pmc_block"] = df_manifest["Article File"].astype(str).apply(infer_block_from_filename)

    rows = []
    errors = []

    print("Parsing XML into canonical article table...")
    for _, row in df_manifest.iterrows():
        article_file = row.get("Article File")
        pmc_block = row.get("pmc_block")
        basename = Path(str(article_file)).name

        base = {
            "pmc_block": pmc_block,
            "pmc_id": extract_pmc_id(article_file),
            "source_package": f"PMC{pmc_block}xxxxxx" if pmc_block else None,
            "article_file": article_file,
            "pmid_manifest": clean_text(row.get("PMID")) if pd.notna(row.get("PMID")) else None,
            "accession_id": row.get("AccessionID"),
            "license": row.get("License"),
            "retracted": row.get("Retracted"),
            "last_updated": row.get("LastUpdated (YYYY-MM-DD HH:MM:SS)"),
        }

        if not pmc_block or pmc_block not in folder_map:
            errors.append({
                **base,
                "xml_path": None,
                "error_type": "missing_block_folder",
                "error_message": f"No extracted folder found for PMC block {pmc_block}",
            })
            continue

        xml_path = folder_map[pmc_block] / basename
        base["xml_path"] = str(xml_path)

        if not xml_path.exists():
            errors.append({
                **base,
                "error_type": "missing_file",
                "error_message": "XML file not found",
            })
            continue

        try:
            parsed = parse_one_xml(xml_path)
            rows.append({**base, **parsed})
        except Exception as e:
            errors.append({
                **base,
                "error_type": "parse_error",
                "error_message": str(e),
            })

    df_out = pd.DataFrame(rows)
    df_err = pd.DataFrame(errors)

    df_out.to_csv(outdir / "canonical_articles.csv", index=False)
    df_err.to_csv(outdir / "canonical_extraction_errors.csv", index=False)

    print("Done.")
    print(f"Saved: {outdir / 'canonical_articles.csv'}")
    print(f"Saved: {outdir / 'canonical_extraction_errors.csv'}")


if __name__ == "__main__":
    main()
