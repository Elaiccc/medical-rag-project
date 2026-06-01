#!/usr/bin/env python3
"""
MultiPath retriever:
- vector retrieval from ChromaDB
- keyword retrieval from BM25
- fusion strategies: simple / rrf / weighted

Usage example:
python3 scripts/w5/multipath_retriever.py \
  --query "What is the effect of metformin on cardiovascular disease after 2020?" \
  --chroma-dir "data/pmc/chroma_index_bge_base" \
  --collection-name "pmc_chunks_bge_base" \
  --bm25-dir "data/pmc/bm25_index" \
  --embedding-model "BAAI/bge-base-en-v1.5" \
  --fusion-strategy "rrf" \
  --top-k-vector 5 \
  --top-k-keyword 5 \
  --top-k-final 8
"""

from __future__ import annotations

import argparse
import json
import pickle
import re
import sys
from pathlib import Path
from typing import Dict, Any, List

import chromadb
from sentence_transformers import SentenceTransformer

# Make project root importable when running this file directly
PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.w4.query_understanding import process_medical_query


def clean_text(text) -> str:
    if text is None:
        return ""
    return str(text).strip()


def normalize_keyword_token(text: str) -> str:
    text = clean_text(text).lower()
    text = re.sub(r"[^a-z0-9\s]+", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


# -------------------------------------------------
# Vector retrieval
# -------------------------------------------------
def embed_query(model: SentenceTransformer, query: str) -> List[float]:
    emb = model.encode(
        [query],
        normalize_embeddings=True,
        convert_to_numpy=True,
        show_progress_bar=False,
    )[0]
    return emb.tolist()


def vector_search(
    chroma_dir: Path,
    collection_name: str,
    model: SentenceTransformer,
    query_text: str,
    top_k: int,
) -> List[Dict[str, Any]]:
    client = chromadb.PersistentClient(path=str(chroma_dir))
    collection = client.get_collection(collection_name)

    query_embedding = embed_query(model, query_text)

    response = collection.query(
        query_embeddings=[query_embedding],
        n_results=top_k,
    )

    ids = response.get("ids", [[]])[0]
    docs = response.get("documents", [[]])[0]
    metas = response.get("metadatas", [[]])[0]
    dists = response.get("distances", [[]])[0]

    results = []
    for i in range(len(ids)):
        meta = metas[i] if i < len(metas) and metas[i] else {}
        results.append({
            "chunk_id": ids[i],
            "doc_id": meta.get("doc_id"),
            "chunk_index": meta.get("chunk_index"),
            "total_chunks": meta.get("total_chunks"),
            "source_title": meta.get("source_title"),
            "pmc_id": meta.get("pmc_id"),
            "pmc_block": meta.get("pmc_block"),
            "pmid_manifest": meta.get("pmid_manifest"),
            "pmid_xml": meta.get("pmid_xml"),
            "article_file": meta.get("article_file"),
            "journal": meta.get("journal"),
            "pub_date": meta.get("pub_date"),
            "chunk_strategy": meta.get("chunk_strategy"),
            "token_count": meta.get("token_count"),
            "text": docs[i] if i < len(docs) else None,
            "vector_score": float(-dists[i]) if i < len(dists) and dists[i] is not None else None,
            "vector_distance": float(dists[i]) if i < len(dists) and dists[i] is not None else None,
            "retrieval_source": "vector",
            "vector_rank": i + 1,
        })
    return results


# -------------------------------------------------
# BM25 retrieval
# -------------------------------------------------
def load_bm25_index(index_dir: Path):
    with open(index_dir / "bm25_index.pkl", "rb") as f:
        bm25 = pickle.load(f)
    with open(index_dir / "bm25_records.pkl", "rb") as f:
        records = pickle.load(f)
    return bm25, records


def bm25_search(index_dir: Path, query_text: str, top_k: int) -> List[Dict[str, Any]]:
    bm25, records = load_bm25_index(index_dir)

    query_tokens = normalize_keyword_token(query_text).split()
    if not query_tokens:
        return []

    scores = bm25.get_scores(query_tokens)
    top_indices = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:top_k]

    results = []
    for rank, idx in enumerate(top_indices, start=1):
        rec = dict(records[idx])
        rec["bm25_score"] = float(scores[idx])
        rec["retrieval_source"] = "bm25"
        rec["bm25_rank"] = rank
        results.append(rec)
    return results


# -------------------------------------------------
# Fusion helpers
# -------------------------------------------------
def merge_results(
    vector_results: List[Dict[str, Any]],
    bm25_results: List[Dict[str, Any]]
) -> Dict[str, Dict[str, Any]]:
    merged: Dict[str, Dict[str, Any]] = {}

    for item in vector_results:
        chunk_id = item["chunk_id"]
        merged[chunk_id] = dict(item)

    for item in bm25_results:
        chunk_id = item["chunk_id"]
        if chunk_id not in merged:
            merged[chunk_id] = dict(item)
        else:
            merged[chunk_id].update({
                "bm25_score": item.get("bm25_score"),
                "bm25_rank": item.get("bm25_rank"),
            })
            if not merged[chunk_id].get("text"):
                merged[chunk_id]["text"] = item.get("text")
            if not merged[chunk_id].get("source_title"):
                merged[chunk_id]["source_title"] = item.get("source_title")

    return merged


def simple_fusion(merged: Dict[str, Dict[str, Any]], top_k_final: int) -> List[Dict[str, Any]]:
    items = list(merged.values())

    def sort_key(x):
        both = int(("vector_rank" in x) and ("bm25_rank" in x))
        vr = x.get("vector_rank", 10**9)
        br = x.get("bm25_rank", 10**9)
        return (-both, vr, br)

    items = sorted(items, key=sort_key)

    for i, item in enumerate(items, start=1):
        item["fusion_score"] = None
        item["fusion_rank"] = i
        item["fusion_strategy"] = "simple"

    return items[:top_k_final]


def rrf_fusion(merged: Dict[str, Dict[str, Any]], top_k_final: int, k: int = 60) -> List[Dict[str, Any]]:
    items = []
    for item in merged.values():
        score = 0.0
        if "vector_rank" in item:
            score += 1.0 / (k + item["vector_rank"])
        if "bm25_rank" in item:
            score += 1.0 / (k + item["bm25_rank"])
        item["fusion_score"] = score
        item["fusion_strategy"] = "rrf"
        items.append(item)

    items = sorted(items, key=lambda x: x["fusion_score"], reverse=True)

    for i, item in enumerate(items, start=1):
        item["fusion_rank"] = i

    return items[:top_k_final]


def weighted_fusion(
    merged: Dict[str, Dict[str, Any]],
    top_k_final: int,
    vector_weight: float = 0.7,
    bm25_weight: float = 0.3,
) -> List[Dict[str, Any]]:
    items = []
    for item in merged.values():
        v_score = 0.0
        b_score = 0.0

        if "vector_rank" in item:
            v_score = 1.0 / item["vector_rank"]
        if "bm25_rank" in item:
            b_score = 1.0 / item["bm25_rank"]

        score = vector_weight * v_score + bm25_weight * b_score
        item["fusion_score"] = score
        item["fusion_strategy"] = "weighted"
        items.append(item)

    items = sorted(items, key=lambda x: x["fusion_score"], reverse=True)

    for i, item in enumerate(items, start=1):
        item["fusion_rank"] = i

    return items[:top_k_final]


def run_fusion(
    vector_results: List[Dict[str, Any]],
    bm25_results: List[Dict[str, Any]],
    fusion_strategy: str,
    top_k_final: int,
) -> List[Dict[str, Any]]:
    merged = merge_results(vector_results, bm25_results)

    if fusion_strategy == "simple":
        return simple_fusion(merged, top_k_final)
    if fusion_strategy == "rrf":
        return rrf_fusion(merged, top_k_final)
    if fusion_strategy == "weighted":
        return weighted_fusion(merged, top_k_final)

    raise ValueError(f"Unsupported fusion_strategy: {fusion_strategy}")


# -------------------------------------------------
# Main
# -------------------------------------------------
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--query", required=True, help="User natural language query")
    parser.add_argument("--chroma-dir", required=True, help="Chroma persistent directory")
    parser.add_argument("--collection-name", required=True, help="Chroma collection name")
    parser.add_argument("--bm25-dir", required=True, help="BM25 index directory")
    parser.add_argument("--embedding-model", default="BAAI/bge-base-en-v1.5", help="Embedding model")
    parser.add_argument("--fusion-strategy", choices=["simple", "rrf", "weighted"], default="rrf")
    parser.add_argument("--top-k-vector", type=int, default=5)
    parser.add_argument("--top-k-keyword", type=int, default=5)
    parser.add_argument("--top-k-final", type=int, default=8)
    args = parser.parse_args()

    print("Processing query with query understanding module...")
    query_info = process_medical_query(args.query)

    print("Loading embedding model...")
    model = SentenceTransformer(args.embedding_model)

    print("Running vector retrieval...")
    vector_results = vector_search(
        chroma_dir=Path(args.chroma-dir) if False else Path(args.chroma_dir),
        collection_name=args.collection_name,
        model=model,
        query_text=query_info["vector_query"],
        top_k=args.top_k_vector,
    )

    print("Running BM25 retrieval...")
    bm25_results = bm25_search(
        index_dir=Path(args.bm25_dir),
        query_text=query_info["keyword_query"],
        top_k=args.top_k_keyword,
    )

    print(f"Running fusion strategy: {args.fusion_strategy}")
    fused_results = run_fusion(
        vector_results=vector_results,
        bm25_results=bm25_results,
        fusion_strategy=args.fusion_strategy,
        top_k_final=args.top_k_final,
    )

    output = {
        "query_info": query_info,
        "vector_results": vector_results,
        "bm25_results": bm25_results,
        "fused_results": fused_results,
    }

    print(json.dumps(output, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()