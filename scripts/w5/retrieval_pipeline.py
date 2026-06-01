#!/usr/bin/env python3
"""
Full retrieval pipeline:
1. Query understanding
2. Vector retrieval
3. BM25 retrieval
4. Fusion
5. Reranking
6. Save final evidence list

Usage example:
python3 scripts/w5/retrieval_pipeline.py \
  --query "What is the effect of metformin on cardiovascular disease after 2020?" \
  --chroma-dir "data/pmc/chroma_index_bge_base" \
  --collection-name "pmc_chunks_bge_base" \
  --bm25-dir "data/pmc/bm25_index" \
  --embedding-model "BAAI/bge-base-en-v1.5" \
  --reranker-model "BAAI/bge-reranker-base" \
  --fusion-strategy "rrf" \
  --top-k-vector 5 \
  --top-k-keyword 5 \
  --top-k-final 8 \
  --outdir "data/pmc/output_retrieval_pipeline"
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from datetime import datetime
from pathlib import Path
from typing import Dict, Any, List, Optional

import pandas as pd
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from sentence_transformers import SentenceTransformer

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.w4.query_understanding import process_medical_query
from scripts.w5.multipath_retriever import vector_search, bm25_search, run_fusion


CRITERIA_WEIGHTS = {
    "relevance": 0.60,
    "recency": 0.25,
    "authority": 0.15,
}


JOURNAL_AUTHORITY = {
    "nature": 1.00,
    "the lancet": 1.00,
    "nejm": 1.00,
    "new england journal of medicine": 1.00,
    "jama": 0.98,
    "bmj": 0.97,
    "circulation": 0.95,
    "european heart journal": 0.95,
    "diabetes care": 0.93,
    "plos medicine": 0.90,
    "bmc medicine": 0.85,
    "journal of translational medicine": 0.78,
    "plos one": 0.72,
    "bmc cardiovascular disorders": 0.70,
}


def clean_text(text) -> str:
    if text is None:
        return ""
    return str(text).strip()


def normalize_journal(text: str) -> str:
    text = clean_text(text).lower()
    text = re.sub(r"\s+", " ", text)
    return text


def extract_year(pub_date: Optional[str]) -> Optional[int]:
    pub_date = clean_text(pub_date)
    if not pub_date:
        return None
    m = re.match(r"(\d{4})", pub_date)
    if m:
        return int(m.group(1))
    return None


def compute_recency_score(pub_date: Optional[str], min_year: int = 1990, max_year: Optional[int] = None) -> float:
    year = extract_year(pub_date)
    if year is None:
        return 0.5

    if max_year is None:
        max_year = datetime.now().year

    year = max(min_year, min(year, max_year))
    if max_year == min_year:
        return 1.0

    return (year - min_year) / (max_year - min_year)


def compute_authority_score(journal: Optional[str]) -> float:
    journal_norm = normalize_journal(journal)
    if not journal_norm:
        return 0.5
    return JOURNAL_AUTHORITY.get(journal_norm, 0.60)


class Reranker:
    def __init__(self, model_name: str = "BAAI/bge-reranker-base"):
        self.model_name = model_name
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_name)
        self.model.eval()

        if torch.cuda.is_available():
            self.model = self.model.cuda()
            self.device = "cuda"
        else:
            self.device = "cpu"

    def score_pairs(self, query: str, texts: List[str], batch_size: int = 8) -> List[float]:
        scores: List[float] = []

        for start in range(0, len(texts), batch_size):
            batch_texts = texts[start:start + batch_size]
            pairs = [[query, clean_text(t)] for t in batch_texts]

            inputs = self.tokenizer(
                pairs,
                padding=True,
                truncation=True,
                return_tensors="pt",
                max_length=512,
            )

            if self.device == "cuda":
                inputs = {k: v.cuda() for k, v in inputs.items()}

            with torch.no_grad():
                logits = self.model(**inputs).logits.view(-1)
                batch_scores = torch.sigmoid(logits).detach().cpu().tolist()

            scores.extend(batch_scores)

        return scores


def save_outputs(
    outdir: Path,
    query_info: Dict[str, Any],
    vector_results: List[Dict[str, Any]],
    bm25_results: List[Dict[str, Any]],
    fused_results: List[Dict[str, Any]],
    reranked_results: List[Dict[str, Any]],
    args_dict: Dict[str, Any],
) -> None:
    outdir.mkdir(parents=True, exist_ok=True)

    full_output = {
        "run_at": pd.Timestamp.now().isoformat(),
        "config": args_dict,
        "query_info": query_info,
        "vector_results": vector_results,
        "bm25_results": bm25_results,
        "fused_results": fused_results,
        "reranked_results": reranked_results,
        "criteria_weights": CRITERIA_WEIGHTS,
    }

    with open(outdir / "retrieval_pipeline_output.json", "w", encoding="utf-8") as f:
        json.dump(full_output, f, ensure_ascii=False, indent=2)

    # compact final evidence table
    final_rows = []
    for item in reranked_results:
        final_rows.append({
            "rerank_rank": item.get("rerank_rank"),
            "chunk_id": item.get("chunk_id"),
            "doc_id": item.get("doc_id"),
            "source_title": item.get("source_title"),
            "journal": item.get("journal"),
            "pub_date": item.get("pub_date"),
            "fusion_strategy": item.get("fusion_strategy"),
            "fusion_rank": item.get("fusion_rank"),
            "vector_rank": item.get("vector_rank"),
            "bm25_rank": item.get("bm25_rank"),
            "relevance_score": item.get("relevance_score"),
            "recency_score": item.get("recency_score"),
            "authority_score": item.get("authority_score"),
            "final_rerank_score": item.get("final_rerank_score"),
            "text_preview": clean_text(item.get("text"))[:500],
        })

    pd.DataFrame(final_rows).to_csv(
        outdir / "final_evidence_list.csv",
        index=False
    )

    summary = {
        "run_at": pd.Timestamp.now().isoformat(),
        "original_query": query_info.get("original_query"),
        "cleaned_query": query_info.get("cleaned_query"),
        "fusion_strategy": args_dict.get("fusion_strategy"),
        "top_k_vector": args_dict.get("top_k_vector"),
        "top_k_keyword": args_dict.get("top_k_keyword"),
        "top_k_final": args_dict.get("top_k_final"),
        "vector_result_count": len(vector_results),
        "bm25_result_count": len(bm25_results),
        "fused_result_count": len(fused_results),
        "reranked_result_count": len(reranked_results),
    }

    with open(outdir / "retrieval_pipeline_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    pd.DataFrame([{"metric": k, "value": v} for k, v in summary.items()]).to_csv(
        outdir / "retrieval_pipeline_summary.csv",
        index=False
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--query", required=True, help="User natural language query")
    parser.add_argument("--chroma-dir", required=True)
    parser.add_argument("--collection-name", required=True)
    parser.add_argument("--bm25-dir", required=True)
    parser.add_argument("--embedding-model", default="BAAI/bge-base-en-v1.5")
    parser.add_argument("--reranker-model", default="BAAI/bge-reranker-base")
    parser.add_argument("--fusion-strategy", choices=["simple", "rrf", "weighted"], default="rrf")
    parser.add_argument("--top-k-vector", type=int, default=5)
    parser.add_argument("--top-k-keyword", type=int, default=5)
    parser.add_argument("--top-k-final", type=int, default=8)
    parser.add_argument("--outdir", required=True)
    args = parser.parse_args()

    print("Step 1: Query understanding...")
    query_info = process_medical_query(args.query)

    print("Step 2: Load embedding model for vector retrieval...")
    embedding_model = SentenceTransformer(args.embedding_model)

    print("Step 3: Vector retrieval...")
    vector_results = vector_search(
        chroma_dir=Path(args.chroma_dir),
        collection_name=args.collection_name,
        model=embedding_model,
        query_text=query_info["vector_query"],
        top_k=args.top_k_vector,
    )

    print("Step 4: BM25 retrieval...")
    bm25_results = bm25_search(
        index_dir=Path(args.bm25_dir),
        query_text=query_info["keyword_query"],
        top_k=args.top_k_keyword,
    )

    print(f"Step 5: Fusion with strategy = {args.fusion_strategy} ...")
    fused_results = run_fusion(
        vector_results=vector_results,
        bm25_results=bm25_results,
        fusion_strategy=args.fusion_strategy,
        top_k_final=args.top_k_final,
    )

    print("Step 6: Load reranker model...")
    reranker = Reranker(args.reranker_model)

    print("Step 7: Rerank fused candidates...")
    candidate_texts = [clean_text(x.get("text")) for x in fused_results]
    relevance_scores = reranker.score_pairs(args.query, candidate_texts)

    reranked_results = []
    for item, relevance_score in zip(fused_results, relevance_scores):
        recency_score = compute_recency_score(item.get("pub_date"))
        authority_score = compute_authority_score(item.get("journal"))

        final_score = (
            CRITERIA_WEIGHTS["relevance"] * relevance_score
            + CRITERIA_WEIGHTS["recency"] * recency_score
            + CRITERIA_WEIGHTS["authority"] * authority_score
        )

        enriched = dict(item)
        enriched["relevance_score"] = float(relevance_score)
        enriched["recency_score"] = float(recency_score)
        enriched["authority_score"] = float(authority_score)
        enriched["final_rerank_score"] = float(final_score)
        reranked_results.append(enriched)

    reranked_results = sorted(
        reranked_results,
        key=lambda x: x["final_rerank_score"],
        reverse=True,
    )

    for i, item in enumerate(reranked_results, start=1):
        item["rerank_rank"] = i

    print("Step 8: Save outputs...")
    save_outputs(
        outdir=Path(args.outdir),
        query_info=query_info,
        vector_results=vector_results,
        bm25_results=bm25_results,
        fused_results=fused_results,
        reranked_results=reranked_results,
        args_dict=vars(args),
    )

    print("Done.")
    print(f"Saved: {Path(args.outdir) / 'retrieval_pipeline_output.json'}")
    print(f"Saved: {Path(args.outdir) / 'final_evidence_list.csv'}")
    print(f"Saved: {Path(args.outdir) / 'retrieval_pipeline_summary.json'}")
    print(f"Saved: {Path(args.outdir) / 'retrieval_pipeline_summary.csv'}")

    # also print a small preview to terminal
    preview = {
        "query_info": query_info,
        "top_3_final_results": reranked_results[:3],
    }
    print(json.dumps(preview, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()