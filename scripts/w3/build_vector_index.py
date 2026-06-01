#!/usr/bin/env python3
"""
Build persistent ChromaDB vector index from chunk dataset.

Inputs:
- chunks.parquet

Outputs:
- ChromaDB persistent index directory
- index_stats.json
- index_stats.csv

Usage:
python3 scripts/w3/build_vector_index.py \
  --chunks "data/pmc/output_chunk_dataset_v3/chunks.parquet" \
  --persist-dir "data/pmc/chroma_index_bge_base" \
  --collection-name "pmc_chunks_bge_base" \
  --model-name "BAAI/bge-base-en-v1.5" \
  --batch-size 64
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import List, Dict, Any

import chromadb
import pandas as pd
from sentence_transformers import SentenceTransformer


def clean_text(text) -> str:
    if pd.isna(text):
        return ""
    return str(text).strip()


def to_metadata_value(value):
    """
    Chroma metadata supports str, int, float, bool, None-like omission.
    Convert unsupported values to strings.
    """
    if pd.isna(value):
        return None
    if isinstance(value, (str, int, float, bool)):
        return value
    return str(value)


def build_metadatas(df: pd.DataFrame) -> List[Dict[str, Any]]:
    metadata_fields = [
        "doc_id",
        "chunk_index",
        "total_chunks",
        "source_title",
        "pmc_id",
        "pmc_block",
        "pmid_manifest",
        "pmid_xml",
        "article_file",
        "journal",
        "pub_date",
        "chunk_strategy",
        "token_count",
    ]

    metadatas = []
    for _, row in df.iterrows():
        item = {}
        for field in metadata_fields:
            if field in df.columns:
                value = to_metadata_value(row[field])
                if value is not None:
                    item[field] = value
        metadatas.append(item)
    return metadatas


def get_embedding_dimension(model: SentenceTransformer) -> int:
    return model.get_sentence_embedding_dimension()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--chunks", required=True, help="Path to chunks.parquet")
    parser.add_argument("--persist-dir", required=True, help="Chroma persistent directory")
    parser.add_argument("--collection-name", required=True, help="Chroma collection name")
    parser.add_argument("--model-name", default="BAAI/bge-base-en-v1.5", help="Embedding model name")
    parser.add_argument("--batch-size", type=int, default=64, help="Embedding batch size")
    args = parser.parse_args()

    chunks_path = Path(args.chunks)
    persist_dir = Path(args.persist_dir)
    persist_dir.mkdir(parents=True, exist_ok=True)

    print("Loading chunks...")
    df = pd.read_parquet(chunks_path)

    required_cols = ["chunk_id", "text"]
    for col in required_cols:
        if col not in df.columns:
            raise ValueError(f"Chunk file must contain column: {col}")

    df = df.copy()
    df["chunk_id"] = df["chunk_id"].astype(str)
    df["text"] = df["text"].apply(clean_text)

    print(f"Total chunks loaded: {len(df):,}")

    print(f"Loading embedding model: {args.model_name}")
    model = SentenceTransformer(args.model_name)

    embedding_dimension = get_embedding_dimension(model)
    print(f"Embedding dimension: {embedding_dimension}")

    print("Initializing persistent ChromaDB client...")
    client = chromadb.PersistentClient(path=str(persist_dir))

    # If collection already exists, delete it to avoid duplicate build
    existing_names = [c.name for c in client.list_collections()]
    if args.collection_name in existing_names:
        print(f"Collection '{args.collection_name}' already exists. Deleting old collection...")
        client.delete_collection(name=args.collection_name)

    collection = client.create_collection(
        name=args.collection_name,
        metadata={"hnsw:space": "cosine"}
    )

    ids = df["chunk_id"].tolist()
    documents = df["text"].tolist()
    metadatas = build_metadatas(df)

    print("Building embeddings and writing to ChromaDB in batches...")
    for start in range(0, len(df), args.batch_size):
        end = min(start + args.batch_size, len(df))
        batch_ids = ids[start:end]
        batch_docs = documents[start:end]
        batch_metas = metadatas[start:end]

        batch_embeddings = model.encode(
            batch_docs,
            batch_size=args.batch_size,
            show_progress_bar=False,
            normalize_embeddings=True,
            convert_to_numpy=True,
        ).tolist()

        collection.add(
            ids=batch_ids,
            documents=batch_docs,
            metadatas=batch_metas,
            embeddings=batch_embeddings,
        )

        if start % (args.batch_size * 50) == 0:
            print(f"Processed {end:,} / {len(df):,} chunks")

    total_indexed = collection.count()
    print(f"Total indexed vectors: {total_indexed:,}")

    stats = {
        "collection_name": args.collection_name,
        "total_chunks": int(len(df)),
        "indexed_vectors": int(total_indexed),
        "embedding_model": args.model_name,
        "embedding_dimension": int(embedding_dimension),
        "index_built_at": pd.Timestamp.now().isoformat(),
        "chunk_size_stats": {
            "mean": float(df["token_count"].mean()) if "token_count" in df.columns else None,
            "max": int(df["token_count"].max()) if "token_count" in df.columns else None,
            "min": int(df["token_count"].min()) if "token_count" in df.columns else None,
        } if "token_count" in df.columns else {},
        "metadata_fields": [c for c in [
            "doc_id",
            "chunk_index",
            "total_chunks",
            "source_title",
            "pmc_id",
            "pmc_block",
            "pmid_manifest",
            "pmid_xml",
            "article_file",
            "journal",
            "pub_date",
            "chunk_strategy",
            "token_count",
        ] if c in df.columns],
        "persist_dir": str(persist_dir),
    }

    with open(persist_dir / "index_stats.json", "w", encoding="utf-8") as f:
        json.dump(stats, f, ensure_ascii=False, indent=2)

    pd.DataFrame([{"metric": k, "value": v} for k, v in stats.items()]).to_csv(
        persist_dir / "index_stats.csv",
        index=False
    )

    print("Done.")
    print(f"Saved index stats to: {persist_dir / 'index_stats.json'}")
    print(f"Saved index stats to: {persist_dir / 'index_stats.csv'}")


if __name__ == "__main__":
    main()