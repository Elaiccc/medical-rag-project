#!/usr/bin/env python3
"""
Context assembler for medical RAG generation stage.

This script:
1. Defines DocumentChunk
2. Loads reranked retrieval results
3. Converts them into DocumentChunk objects
4. Deduplicates near-duplicate chunks with Jaccard similarity
5. Sorts by relevance while encouraging source diversity
6. Builds final context text under a token budget
7. Returns context text + metadata + selected chunks
"""

from __future__ import annotations

import argparse
import json
import re
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Dict, Any, List, Tuple

from transformers import AutoTokenizer


@dataclass
class DocumentChunk:
    text: str
    metadata: Dict[str, Any]
    relevance_score: float
    source: str
    chunk_id: str


class ContextAssembler:
    def __init__(
        self,
        tokenizer_name: str = "BAAI/bge-base-en-v1.5",
        max_context_tokens: int = 1800,
        max_chunks: int = 8,
        jaccard_threshold: float = 0.85,
        max_chunks_per_source: int = 2,
    ):
        self.tokenizer_name = tokenizer_name
        self.tokenizer = AutoTokenizer.from_pretrained(tokenizer_name)

        # Important:
        # We use this tokenizer only for approximate token budgeting,
        # not for actual embedding/model inference. Increasing the
        # model_max_length here avoids Hugging Face warnings about
        # texts exceeding the embedding model's standard input limit.
        self.tokenizer.model_max_length = 10**9

        self.max_context_tokens = max_context_tokens
        self.max_chunks = max_chunks
        self.jaccard_threshold = jaccard_threshold
        self.max_chunks_per_source = max_chunks_per_source

    # -----------------------------
    # Token estimation
    # -----------------------------
    def estimate_tokens(self, text: str) -> int:
        """
        Estimate token count for length control only.

        We intentionally use tokenizer.tokenize() instead of encode()
        to avoid Hugging Face's model_max_length warning when the text
        is longer than the embedding model's standard inference limit.
        Here we only need approximate token counts for budgeting, not
        actual model inference inputs.
        """
        if not text:
            return 0

        try:
            return len(self.tokenizer.tokenize(text))
        except Exception:
            return max(1, len(text.split()))

    # -----------------------------
    # Text normalization for dedup
    # -----------------------------
    def _normalize_text(self, text: str) -> str:
        text = str(text).lower().strip()
        text = re.sub(r"\s+", " ", text)
        return text

    def _text_to_token_set(self, text: str) -> set:
        norm = self._normalize_text(text)
        tokens = re.findall(r"[a-z0-9]+", norm)
        return set(tokens)

    def _jaccard_similarity(self, text_a: str, text_b: str) -> float:
        a = self._text_to_token_set(text_a)
        b = self._text_to_token_set(text_b)

        if not a and not b:
            return 1.0
        if not a or not b:
            return 0.0

        inter = len(a & b)
        union = len(a | b)
        return inter / union if union else 0.0

    # -----------------------------
    # Convert retrieval results
    # -----------------------------
    def to_document_chunks(self, retrieved_docs: List[Dict[str, Any]]) -> List[DocumentChunk]:
        chunks: List[DocumentChunk] = []

        for doc in retrieved_docs:
            text = doc.get("text", "") or ""
            metadata = {
                "doc_id": doc.get("doc_id"),
                "source_title": doc.get("source_title"),
                "journal": doc.get("journal"),
                "pub_date": doc.get("pub_date"),
                "pmc_id": doc.get("pmc_id"),
                "pmid_xml": doc.get("pmid_xml"),
                "chunk_index": doc.get("chunk_index"),
                "total_chunks": doc.get("total_chunks"),
                "fusion_rank": doc.get("fusion_rank"),
                "rerank_rank": doc.get("rerank_rank"),
                "authority_score": doc.get("authority_score"),
                "recency_score": doc.get("recency_score"),
            }

            relevance_score = float(doc.get("final_rerank_score", 0.0))
            source = doc.get("source_title") or doc.get("doc_id") or "unknown_source"
            chunk_id = doc.get("chunk_id") or "unknown_chunk"

            chunks.append(
                DocumentChunk(
                    text=text,
                    metadata=metadata,
                    relevance_score=relevance_score,
                    source=source,
                    chunk_id=chunk_id,
                )
            )

        return chunks

    # -----------------------------
    # Deduplication
    # -----------------------------
    def deduplicate_chunks(self, chunks: List[DocumentChunk]) -> List[DocumentChunk]:
        unique_chunks: List[DocumentChunk] = []

        for chunk in chunks:
            is_duplicate = False
            for kept in unique_chunks:
                sim = self._jaccard_similarity(chunk.text, kept.text)
                if sim >= self.jaccard_threshold:
                    is_duplicate = True
                    break
            if not is_duplicate:
                unique_chunks.append(chunk)

        return unique_chunks

    # -----------------------------
    # Source diversity
    # -----------------------------
    def _analyze_sources(self, selected_chunks: List[DocumentChunk]) -> Dict[str, int]:
        counts: Dict[str, int] = {}
        for chunk in selected_chunks:
            counts[chunk.source] = counts.get(chunk.source, 0) + 1
        return counts

    def diversify_and_select(self, chunks: List[DocumentChunk]) -> List[DocumentChunk]:
        ranked = sorted(chunks, key=lambda x: x.relevance_score, reverse=True)

        selected: List[DocumentChunk] = []
        source_counts: Dict[str, int] = {}

        for chunk in ranked:
            if len(selected) >= self.max_chunks:
                break

            current_count = source_counts.get(chunk.source, 0)
            if current_count >= self.max_chunks_per_source:
                continue

            selected.append(chunk)
            source_counts[chunk.source] = current_count + 1

        if len(selected) < self.max_chunks:
            selected_ids = {c.chunk_id for c in selected}
            for chunk in ranked:
                if len(selected) >= self.max_chunks:
                    break
                if chunk.chunk_id in selected_ids:
                    continue
                selected.append(chunk)
                selected_ids.add(chunk.chunk_id)

        return selected

    # -----------------------------
    # Truncation at natural boundary
    # -----------------------------
    def _truncate_at_sentence_boundary(self, text: str, target_chars: int) -> str:
        if len(text) <= target_chars:
            return text

        window_start = int(target_chars * 0.9)
        candidate = text[:target_chars]
        tail = candidate[window_start:]

        sentence_end_positions = [m.start() for m in re.finditer(r"[.!?]\s", tail)]
        if sentence_end_positions:
            last_pos = sentence_end_positions[-1]
            cut = window_start + last_pos + 1
            return text[:cut].strip()

        return candidate.strip()

    # -----------------------------
    # Chunk formatting
    # -----------------------------
    def _format_chunk(self, chunk: DocumentChunk) -> str:
        title = chunk.metadata.get("source_title") or "Unknown Title"
        journal = chunk.metadata.get("journal") or "Unknown Journal"
        pub_date = chunk.metadata.get("pub_date") or "Unknown Date"
        chunk_label = chunk.chunk_id

        return (
            f"[Source: {title} | Journal: {journal} | Date: {pub_date} | Chunk ID: {chunk_label}]\n"
            f"{chunk.text.strip()}\n"
        )

    # -----------------------------
    # Main assembly
    # -----------------------------
    def assemble_context(self, retrieved_docs: List[Dict[str, Any]]) -> Dict[str, Any]:
        all_chunks = self.to_document_chunks(retrieved_docs)
        unique_chunks = self.deduplicate_chunks(all_chunks)
        selected_chunks = self.diversify_and_select(unique_chunks)

        context_parts: List[str] = []
        current_context = ""

        for chunk in selected_chunks:
            formatted = self._format_chunk(chunk)
            candidate_context = current_context + ("\n\n" if current_context else "") + formatted
            token_count = self.estimate_tokens(candidate_context)

            if token_count <= self.max_context_tokens:
                context_parts.append(formatted)
                current_context = candidate_context
            else:
                remaining_budget = self.max_context_tokens - self.estimate_tokens(current_context)
                if remaining_budget <= 0:
                    break

                approx_chars = max(200, remaining_budget * 4)
                shortened = self._truncate_at_sentence_boundary(formatted, approx_chars)
                candidate_context = current_context + ("\n\n" if current_context else "") + shortened

                if self.estimate_tokens(candidate_context) <= self.max_context_tokens:
                    context_parts.append(shortened)
                    current_context = candidate_context
                break

        final_context = "\n\n".join(context_parts).strip()

        context_metadata = {
            "total_chunks_retrieved": len(retrieved_docs),
            "unique_chunks_after_dedup": len(unique_chunks),
            "chunks_selected": len(context_parts),
            "estimated_tokens": self.estimate_tokens(final_context),
            "chunk_sources": self._analyze_sources(selected_chunks[: len(context_parts)]),
        }

        return {
            "context_text": final_context,
            "metadata": context_metadata,
            "selected_chunks": [
                asdict(chunk) for chunk in selected_chunks[: len(context_parts)]
            ],
        }


def load_retrieval_results(input_json: Path) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    with open(input_json, "r", encoding="utf-8") as f:
        payload = json.load(f)

    query_info = payload.get("query_info", {})
    reranked_results = payload.get("reranked_results", [])

    return query_info, reranked_results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-json", required=True, help="Path to retrieval_pipeline_output.json")
    parser.add_argument("--tokenizer-name", default="BAAI/bge-base-en-v1.5")
    parser.add_argument("--max-context-tokens", type=int, default=1800)
    parser.add_argument("--max-chunks", type=int, default=8)
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()

    input_json = Path(args.input_json)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print("Loading retrieval results...")
    query_info, reranked_results = load_retrieval_results(input_json)

    print("Initializing context assembler...")
    assembler = ContextAssembler(
        tokenizer_name=args.tokenizer_name,
        max_context_tokens=args.max_context_tokens,
        max_chunks=args.max_chunks,
    )

    print("Assembling context...")
    assembled = assembler.assemble_context(reranked_results)

    output = {
        "query_info": query_info,
        "assembled_context": assembled,
    }

    with open(output_dir / "assembled_context.json", "w", encoding="utf-8") as f:
        json.dump(output, f, ensure_ascii=False, indent=2)

    with open(output_dir / "assembled_context.txt", "w", encoding="utf-8") as f:
        f.write(assembled["context_text"])

    summary = {
        "original_query": query_info.get("original_query"),
        "cleaned_query": query_info.get("cleaned_query"),
        "total_chunks_retrieved": assembled["metadata"]["total_chunks_retrieved"],
        "unique_chunks_after_dedup": assembled["metadata"]["unique_chunks_after_dedup"],
        "chunks_selected": assembled["metadata"]["chunks_selected"],
        "estimated_tokens": assembled["metadata"]["estimated_tokens"],
    }

    with open(output_dir / "assembled_context_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print("Done.")
    print(f"Saved: {output_dir / 'assembled_context.json'}")
    print(f"Saved: {output_dir / 'assembled_context.txt'}")
    print(f"Saved: {output_dir / 'assembled_context_summary.json'}")
    print("\nPreview metadata:")
    print(json.dumps(assembled["metadata"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()