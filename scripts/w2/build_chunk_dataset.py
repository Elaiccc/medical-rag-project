#!/usr/bin/env python3
"""
Build final chunk dataset for vectorization and retrieval.

Strategy used in this version:
1) keep_as_single_unit: keep full "title + main_abstract" as one chunk if <= max_tokens
2) sliding_window_chunking: split abstract with title prepended to each chunk, ensuring final chunk stays within max_tokens
3) extreme_long_check_first: exclude from main chunk dataset and export for manual review

Inputs:
- cleaned_articles.csv
- block4_chunking_flags.csv

Outputs:
- chunks.parquet
- chunks.jsonl
- extreme_long_docs_for_manual_review.csv
- chunk_processing_stats.json
- chunk_processing_stats.csv

Usage:
python3 scripts/w2/build_chunk_dataset.py \
  --cleaned "data/pmc/output_canonical_articles_cleaned/cleaned_articles.csv" \
  --chunk-flags "data/pmc/output_block4_final/block4_chunking_flags.csv" \
  --outdir "data/pmc/output_chunk_dataset_v3" \
  --tokenizer "BAAI/bge-base-en-v1.5" \
  --max-tokens 512 \
  --chunk-overlap 80
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import List, Dict, Any

import pandas as pd
from transformers import AutoTokenizer


def clean_text(text) -> str:
    if pd.isna(text):
        return ""
    text = str(text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


class ChunkBuilder:
    def __init__(
        self,
        tokenizer_name: str,
        max_tokens: int = 512,
        chunk_overlap: int = 80,
        safety_margin: int = 16,
    ):
        self.tokenizer_name = tokenizer_name
        self.max_tokens = max_tokens
        self.chunk_overlap = chunk_overlap
        self.safety_margin = safety_margin
        self.tokenizer = AutoTokenizer.from_pretrained(tokenizer_name, trust_remote_code=True)

    def _count_tokens(self, text: str) -> int:
        return len(
            self.tokenizer(
                text,
                add_special_tokens=True,
                truncation=False,
                padding=False,
            )["input_ids"]
        )

    def _tokenize_no_special(self, text: str) -> List[int]:
        return self.tokenizer(
            text,
            add_special_tokens=False,
            truncation=False,
            padding=False,
        )["input_ids"]

    def _decode_tokens(self, token_ids: List[int]) -> str:
        return self.tokenizer.decode(token_ids, skip_special_tokens=True).strip()

    def _build_doc_id(self, row: pd.Series) -> str:
        pmid_xml = clean_text(row.get("pmid_xml"))
        pmid_manifest = clean_text(row.get("pmid_manifest"))
        pmc_id = clean_text(row.get("pmc_id"))
        article_file = clean_text(row.get("article_file"))

        def normalize_num(x: str) -> str:
            if not x:
                return ""
            x = str(x).strip()
            if x.endswith(".0"):
                x = x[:-2]
            return x

        pmid_xml = normalize_num(pmid_xml)
        pmid_manifest = normalize_num(pmid_manifest)

        if pmc_id and pmid_xml:
            return f"DOC_{pmc_id}_{pmid_xml}"
        if pmc_id and pmid_manifest:
            return f"DOC_{pmc_id}_{pmid_manifest}"
        if pmc_id:
            return f"DOC_{pmc_id}"
        if pmid_xml:
            return f"DOC_PMID_{pmid_xml}"
        if pmid_manifest:
            return f"DOC_PMID_{pmid_manifest}"
        return f"DOC_FILE_{article_file.replace('/', '_')}"

    def _compose_full_text(self, title: str, abstract: str) -> str:
        title = clean_text(title)
        abstract = clean_text(abstract)
        return f"Title: {title}\n\nAbstract: {abstract}".strip()

    def _build_prefix(self, title: str, compact: bool = False) -> str:
        title = clean_text(title)
        if compact:
            return "Abstract: "
        return f"Title: {title}\n\nAbstract: "

    def _split_abstract_with_title(self, title: str, abstract: str) -> List[str]:
        """
        Split abstract by token window, ensuring final chunk text stays within max_tokens.
        The title is prepended to each chunk when possible.
        If the title is too long, fall back to a shorter prefix.
        """
        title = clean_text(title)
        abstract = clean_text(abstract)

        target_limit = self.max_tokens - self.safety_margin
        if target_limit <= 64:
            raise ValueError(f"max_tokens too small: {self.max_tokens}")

        # Try normal prefix first
        prefix = self._build_prefix(title, compact=False)
        prefix_token_count = self._count_tokens(prefix)

        # If title is too long, switch to compact prefix
        if prefix_token_count > 200:
            prefix = self._build_prefix(title, compact=True)
            prefix_token_count = self._count_tokens(prefix)

        available_tokens_for_abstract = target_limit - prefix_token_count

        # Final safety check
        if available_tokens_for_abstract < 80:
            raise ValueError(
                f"Abstract window too small even after compact prefix. "
                f"target_limit={target_limit}, prefix_tokens={prefix_token_count}"
            )

        abstract_token_ids = self._tokenize_no_special(abstract)

        dynamic_overlap = min(self.chunk_overlap, max(available_tokens_for_abstract // 4, 20))
        stride = available_tokens_for_abstract - dynamic_overlap

        if stride <= 0:
            raise ValueError(
                f"Invalid chunk settings after dynamic adjustment: "
                f"available={available_tokens_for_abstract}, overlap={dynamic_overlap}, stride={stride}"
            )

        texts = []
        start = 0
        while start < len(abstract_token_ids):
            end = start + available_tokens_for_abstract
            chunk_token_ids = abstract_token_ids[start:end]
            chunk_text = self._decode_tokens(chunk_token_ids)
            full_chunk_text = f"{prefix}{chunk_text}".strip()

            # Extra safety: if decoding drift causes overflow, trim back
            while self._count_tokens(full_chunk_text) > self.max_tokens and len(chunk_token_ids) > 1:
                chunk_token_ids = chunk_token_ids[:-1]
                chunk_text = self._decode_tokens(chunk_token_ids)
                full_chunk_text = f"{prefix}{chunk_text}".strip()

            texts.append(full_chunk_text)

            if end >= len(abstract_token_ids):
                break
            start += stride

        return texts

    def build_chunks_for_document(self, row: pd.Series) -> List[Dict[str, Any]]:
        doc_id = self._build_doc_id(row)
        title = clean_text(row.get("title"))
        abstract = clean_text(row.get("main_abstract"))
        strategy = clean_text(row.get("recommended_strategy"))

        base_meta = {
            "doc_id": doc_id,
            "source_title": title,
            "pmc_id": clean_text(row.get("pmc_id")),
            "pmc_block": clean_text(row.get("pmc_block")),
            "pmid_manifest": clean_text(row.get("pmid_manifest")),
            "pmid_xml": clean_text(row.get("pmid_xml")),
            "article_file": clean_text(row.get("article_file")),
            "journal": clean_text(row.get("journal")),
            "pub_date": clean_text(row.get("pub_date")),
            "chunk_strategy": strategy,
        }

        if strategy == "keep_as_single_unit":
            full_text = self._compose_full_text(title, abstract)
            token_count = self._count_tokens(full_text)

            # If formatted text still exceeds model limit, fall back to sliding window
            if token_count <= self.max_tokens:
                return [{
                    "chunk_id": doc_id,
                    "text": full_text,
                    "doc_id": doc_id,
                    "chunk_index": 0,
                    "total_chunks": 1,
                    "source_title": title,
                    "token_count": token_count,
                    **base_meta,
                }]
            else:
                texts = self._split_abstract_with_title(title, abstract)
                total_chunks = len(texts)
                chunks = []
                for i, text in enumerate(texts):
                    chunks.append({
                        "chunk_id": f"{doc_id}_chunk_{i}",
                        "text": text,
                        "doc_id": doc_id,
                        "chunk_index": i,
                        "total_chunks": total_chunks,
                        "source_title": title,
                        "token_count": self._count_tokens(text),
                        **base_meta,
                        "chunk_strategy": "sliding_window_chunking_fallback",
                    })
                return chunks

        elif strategy == "sliding_window_chunking":
            texts = self._split_abstract_with_title(title, abstract)
            total_chunks = len(texts)
            chunks = []
            for i, text in enumerate(texts):
                chunks.append({
                    "chunk_id": f"{doc_id}_chunk_{i}",
                    "text": text,
                    "doc_id": doc_id,
                    "chunk_index": i,
                    "total_chunks": total_chunks,
                    "source_title": title,
                    "token_count": self._count_tokens(text),
                    **base_meta,
                })
            return chunks

        else:
            return []


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cleaned", required=True, help="Path to cleaned_articles.csv")
    parser.add_argument("--chunk-flags", required=True, help="Path to block4_chunking_flags.csv")
    parser.add_argument("--outdir", required=True, help="Output directory")
    parser.add_argument("--tokenizer", default="BAAI/bge-base-en-v1.5", help="Tokenizer name")
    parser.add_argument("--max-tokens", type=int, default=512, help="Embedding max tokens")
    parser.add_argument("--chunk-overlap", type=int, default=80, help="Chunk overlap")
    parser.add_argument("--safety-margin", type=int, default=16, help="Safety margin under max tokens")
    parser.add_argument("--data-split", default="full", help="Data split label for stats")
    args = parser.parse_args()

    cleaned_path = Path(args.cleaned)
    flags_path = Path(args.chunk_flags)
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    print("Loading cleaned articles...")
    cleaned_df = pd.read_csv(cleaned_path)

    print("Loading chunk flags...")
    flags_df = pd.read_csv(flags_path)

    join_keys = [c for c in ["pmc_block", "pmc_id", "article_file"] if c in cleaned_df.columns and c in flags_df.columns]
    if not join_keys:
        raise ValueError("No common join keys found between cleaned_articles and chunk_flags.")

    print(f"Joining on keys: {join_keys}")
    df = cleaned_df.merge(flags_df, on=join_keys, how="inner", suffixes=("", "_flag"))

    if "recommended_strategy" not in df.columns:
        raise ValueError("Joined table must contain 'recommended_strategy'.")

    builder = ChunkBuilder(
        tokenizer_name=args.tokenizer,
        max_tokens=args.max_tokens,
        chunk_overlap=args.chunk_overlap,
        safety_margin=args.safety_margin,
    )

    # Separate extreme-long docs first
    extreme_df = df[df["recommended_strategy"] == "extreme_long_check_first"].copy()
    extreme_out_cols = [c for c in [
        "pmc_block", "pmc_id", "article_file", "title", "main_abstract",
        "pmid_manifest", "pmid_xml", "journal", "pub_date",
        "text_token_len", "recommended_strategy"
    ] if c in extreme_df.columns]
    extreme_df[extreme_out_cols].to_csv(
        outdir / "extreme_long_docs_for_manual_review.csv",
        index=False
    )

    process_df = df[df["recommended_strategy"].isin(["keep_as_single_unit", "sliding_window_chunking"])].copy()

    print(f"Documents to process into chunks: {len(process_df):,}")
    print(f"Extreme-long documents excluded for review: {len(extreme_df):,}")

    chunk_rows: List[Dict[str, Any]] = []
    error_rows: List[Dict[str, Any]] = []

    for _, row in process_df.iterrows():
        try:
            chunk_rows.extend(builder.build_chunks_for_document(row))
        except Exception as e:
            error_rows.append({
                "pmc_block": clean_text(row.get("pmc_block")),
                "pmc_id": clean_text(row.get("pmc_id")),
                "article_file": clean_text(row.get("article_file")),
                "title": clean_text(row.get("title")),
                "recommended_strategy": clean_text(row.get("recommended_strategy")),
                "error_message": str(e),
            })

    chunks_df = pd.DataFrame(chunk_rows)

    if chunks_df.empty:
        raise ValueError("No chunks were generated.")

    # Save outputs
    parquet_path = outdir / "chunks.parquet"
    jsonl_path = outdir / "chunks.jsonl"

    chunks_df.to_parquet(parquet_path, index=False)

    with open(jsonl_path, "w", encoding="utf-8") as f:
        for record in chunks_df.to_dict(orient="records"):
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

    if error_rows:
        pd.DataFrame(error_rows).to_csv(outdir / "chunk_generation_errors.csv", index=False)

    # Stats
    total_docs = len(process_df)
    total_chunks = len(chunks_df)
    single_unit_docs = int((process_df["recommended_strategy"] == "keep_as_single_unit").sum())
    sliding_docs = int((process_df["recommended_strategy"] == "sliding_window_chunking").sum())
    excluded_extreme_long_docs = len(extreme_df)

    stats = {
        "processed_date": pd.Timestamp.now().isoformat(),
        "data_split": args.data_split,
        "original_documents": int(len(cleaned_df)),
        "documents_sent_to_chunking_pipeline": int(total_docs),
        "excluded_extreme_long_docs": int(excluded_extreme_long_docs),
        "chunk_generation_errors": int(len(error_rows)),
        "total_chunks": int(total_chunks),
        "chunks_per_doc": float(total_chunks / total_docs) if total_docs > 0 else 0.0,
        "single_unit_docs": int(single_unit_docs),
        "sliding_window_docs": int(sliding_docs),
        "embedding_model": "BGE",
        "tokenizer_name": args.tokenizer,
        "max_tokens": int(args.max_tokens),
        "chunk_overlap": int(args.chunk_overlap),
        "safety_margin": int(args.safety_margin),
        "avg_chunk_token_count": float(chunks_df["token_count"].mean()),
        "p95_chunk_token_count": float(chunks_df["token_count"].quantile(0.95)),
        "max_chunk_token_count": int(chunks_df["token_count"].max()),
        "output_parquet": str(parquet_path),
        "output_jsonl": str(jsonl_path),
    }

    with open(outdir / "chunk_processing_stats.json", "w", encoding="utf-8") as f:
        json.dump(stats, f, ensure_ascii=False, indent=2)

    pd.DataFrame([{"metric": k, "value": v} for k, v in stats.items()]).to_csv(
        outdir / "chunk_processing_stats.csv",
        index=False
    )

    print("Done.")
    print(f"Saved: {parquet_path}")
    print(f"Saved: {jsonl_path}")
    print(f"Saved: {outdir / 'extreme_long_docs_for_manual_review.csv'}")
    if error_rows:
        print(f"Saved: {outdir / 'chunk_generation_errors.csv'}")
    print(f"Saved: {outdir / 'chunk_processing_stats.json'}")
    print(f"Saved: {outdir / 'chunk_processing_stats.csv'}")


if __name__ == "__main__":
    main()
