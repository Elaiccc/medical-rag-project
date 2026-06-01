#!/usr/bin/env python3
"""
Test retrieval quality and edge cases on ChromaDB vector index.

Inputs:
- Chroma persistent directory
- Collection name
- chunks.parquet

Outputs:
- retrieval_test_results.json
- retrieval_test_results.csv
- self_similarity_samples.csv
- metadata_filter_test_results.csv

Usage:
python3 scripts/w3/test_vector_retrieval.py \
  --persist-dir "data/pmc/chroma_index_bge_base" \
  --collection-name "pmc_chunks_bge_base" \
  --chunks "data/pmc/output_chunk_dataset_v3/chunks.parquet" \
  --model-name "BAAI/bge-base-en-v1.5" \
  --outdir "data/pmc/output_retrieval_tests_bge_base" \
  --n-results 5
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Dict, Any, List

import chromadb
import pandas as pd
from sentence_transformers import SentenceTransformer


BGE_QUERY_INSTRUCTION = "Represent this sentence for searching relevant passages: "


def clean_text(text) -> str:
    if pd.isna(text):
        return ""
    return str(text).strip()


def make_query_text(query: str) -> str:
    query = clean_text(query)
    return f"{BGE_QUERY_INSTRUCTION}{query}"


def embed_query(model: SentenceTransformer, query: str) -> List[float]:
    query_text = make_query_text(query)
    emb = model.encode(
        [query_text],
        normalize_embeddings=True,
        convert_to_numpy=True,
        show_progress_bar=False,
    )[0]
    return emb.tolist()


def run_query(collection, model, query_text: str, n_results: int = 5, where_filter: Dict[str, Any] | None = None):
    if not clean_text(query_text):
        return {"status": "empty_query", "results": []}

    query_embedding = embed_query(model, query_text)

    response = collection.query(
        query_embeddings=[query_embedding],
        n_results=n_results,
        where=where_filter
    )

    results = []
    ids = response.get("ids", [[]])[0]
    docs = response.get("documents", [[]])[0]
    metas = response.get("metadatas", [[]])[0]
    dists = response.get("distances", [[]])[0]

    for i in range(len(ids)):
        results.append({
            "rank": i + 1,
            "chunk_id": ids[i],
            "distance": dists[i] if i < len(dists) else None,
            "doc_id": metas[i].get("doc_id") if i < len(metas) and metas[i] else None,
            "source_title": metas[i].get("source_title") if i < len(metas) and metas[i] else None,
            "journal": metas[i].get("journal") if i < len(metas) and metas[i] else None,
            "pmc_block": metas[i].get("pmc_block") if i < len(metas) and metas[i] else None,
            "text_preview": clean_text(docs[i])[:300] if i < len(docs) else None,
        })

    return {"status": "ok", "results": results}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--persist-dir", required=True, help="Chroma persistent directory")
    parser.add_argument("--collection-name", required=True, help="Chroma collection name")
    parser.add_argument("--chunks", required=True, help="Path to chunks.parquet")
    parser.add_argument("--model-name", default="BAAI/bge-base-en-v1.5", help="Embedding model name")
    parser.add_argument("--outdir", required=True, help="Output directory")
    parser.add_argument("--n-results", type=int, default=5, help="Top-k results")
    parser.add_argument("--random-seed", type=int, default=42)
    parser.add_argument("--self-sample-size", type=int, default=20)
    args = parser.parse_args()

    random.seed(args.random_seed)

    persist_dir = Path(args.persist_dir)
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    print("Loading chunks...")
    df = pd.read_parquet(args.chunks)

    print("Loading embedding model...")
    model = SentenceTransformer(args.model_name)

    print("Loading Chroma collection...")
    client = chromadb.PersistentClient(path=str(persist_dir))
    collection = client.get_collection(args.collection_name)

    # ----------------------------------
    # 1) Basic retrieval test queries
    # ----------------------------------
    basic_queries = [
        "malaria parasite gene regulation in blood cells",
        "effects of HIV infection on T cell function",
        "multiple sclerosis lesions on MRI",
        "type 2 diabetes candidate gene association study",
        "cholesterol reduction in hyperlipidemic rats",
    ]

    retrieval_test_results = []

    print("Running basic retrieval tests...")
    for q in basic_queries:
        result = run_query(collection, model, q, n_results=args.n_results)
        retrieval_test_results.append({
            "query": q,
            "status": result["status"],
            "results": result["results"],
        })

    with open(outdir / "retrieval_test_results.json", "w", encoding="utf-8") as f:
        json.dump(retrieval_test_results, f, ensure_ascii=False, indent=2)

    retrieval_rows = []
    for item in retrieval_test_results:
        query = item["query"]
        status = item["status"]
        if status != "ok":
            retrieval_rows.append({
                "query": query,
                "status": status,
                "rank": None,
                "chunk_id": None,
                "doc_id": None,
                "source_title": None,
                "journal": None,
                "pmc_block": None,
                "distance": None,
                "text_preview": None,
            })
        else:
            for r in item["results"]:
                retrieval_rows.append({
                    "query": query,
                    "status": status,
                    **r,
                })

    pd.DataFrame(retrieval_rows).to_csv(outdir / "retrieval_test_results.csv", index=False)

    # ----------------------------------
    # 2) Self-similarity retrieval test
    # ----------------------------------
    print("Running self-similarity tests...")
    self_df = df.sample(n=min(args.self_sample_size, len(df)), random_state=args.random_seed).copy()

    self_rows = []
    for _, row in self_df.iterrows():
        query_text = clean_text(row["text"])
        expected_chunk_id = clean_text(row["chunk_id"])
        expected_doc_id = clean_text(row["doc_id"])

        result = run_query(collection, model, query_text, n_results=args.n_results)

        top1_chunk_id = None
        top1_doc_id = None
        top1_match_chunk = False
        top1_match_doc = False

        if result["status"] == "ok" and result["results"]:
            top1 = result["results"][0]
            top1_chunk_id = top1["chunk_id"]
            top1_doc_id = top1["doc_id"]
            top1_match_chunk = (top1_chunk_id == expected_chunk_id)
            top1_match_doc = (top1_doc_id == expected_doc_id)

        self_rows.append({
            "expected_chunk_id": expected_chunk_id,
            "expected_doc_id": expected_doc_id,
            "top1_chunk_id": top1_chunk_id,
            "top1_doc_id": top1_doc_id,
            "top1_match_chunk": top1_match_chunk,
            "top1_match_doc": top1_match_doc,
            "query_text_preview": query_text[:250],
        })

    self_similarity_df = pd.DataFrame(self_rows)
    self_similarity_df.to_csv(outdir / "self_similarity_samples.csv", index=False)

    # ----------------------------------
    # 3) Edge case tests
    # ----------------------------------
    print("Running edge-case tests...")
    edge_case_results = []

    # Empty query
    empty_result = run_query(collection, model, "", n_results=args.n_results)
    edge_case_results.append({
        "query_type": "empty_query",
        "query_text": "",
        "status": empty_result["status"],
        "result_count": len(empty_result["results"]),
    })

    # Long query
    long_query_text = " ".join(df["text"].head(3).astype(str).tolist())
    long_result = run_query(collection, model, long_query_text, n_results=args.n_results)
    edge_case_results.append({
        "query_type": "long_query",
        "query_text": long_query_text[:300],
        "status": long_result["status"],
        "result_count": len(long_result["results"]),
    })

    # ----------------------------------
    # 4) Metadata filter tests
    # ----------------------------------
    print("Running metadata filter tests...")
    metadata_filter_rows = []

    # choose one journal and one pmc_block from the data
    sample_journal = None
    if "journal" in df.columns:
        journals = [clean_text(x) for x in df["journal"].dropna().unique().tolist() if clean_text(x)]
        if journals:
            sample_journal = journals[0]

    sample_pmc_block = None
    if "pmc_block" in df.columns:
        blocks = [str(x) for x in df["pmc_block"].dropna().unique().tolist()]
        if blocks:
            sample_pmc_block = blocks[0]

    filter_query = "gene expression analysis"

    if sample_journal:
        res = run_query(
            collection,
            model,
            filter_query,
            n_results=args.n_results,
            where_filter={"journal": sample_journal}
        )
        for r in res["results"]:
            metadata_filter_rows.append({
                "filter_type": "journal",
                "filter_value": sample_journal,
                "query": filter_query,
                **r,
            })

    if sample_pmc_block is not None:
        # Chroma metadata may store numeric-looking values as strings or numbers,
        # so use the same raw string that was saved from the chunk metadata.
        res = run_query(
            collection,
            model,
            filter_query,
            n_results=args.n_results,
            where_filter={"pmc_block": sample_pmc_block}
        )
        for r in res["results"]:
            metadata_filter_rows.append({
                "filter_type": "pmc_block",
                "filter_value": sample_pmc_block,
                "query": filter_query,
                **r,
            })

    pd.DataFrame(metadata_filter_rows).to_csv(
        outdir / "metadata_filter_test_results.csv",
        index=False
    )

    # ----------------------------------
    # Save a compact summary
    # ----------------------------------
    summary = {
        "tested_at": pd.Timestamp.now().isoformat(),
        "collection_name": args.collection_name,
        "embedding_model": args.model_name,
        "basic_query_count": len(basic_queries),
        "self_similarity_sample_size": len(self_similarity_df),
        "self_top1_exact_chunk_match_count": int(self_similarity_df["top1_match_chunk"].sum()) if not self_similarity_df.empty else 0,
        "self_top1_same_doc_match_count": int(self_similarity_df["top1_match_doc"].sum()) if not self_similarity_df.empty else 0,
        "edge_case_tests": edge_case_results,
        "metadata_filter_test_rows": int(len(metadata_filter_rows)),
    }

    with open(outdir / "retrieval_test_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print("Done.")
    print(f"Saved: {outdir / 'retrieval_test_results.json'}")
    print(f"Saved: {outdir / 'retrieval_test_results.csv'}")
    print(f"Saved: {outdir / 'self_similarity_samples.csv'}")
    print(f"Saved: {outdir / 'metadata_filter_test_results.csv'}")
    print(f"Saved: {outdir / 'retrieval_test_summary.json'}")


if __name__ == "__main__":
    main()