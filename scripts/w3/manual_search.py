#!/usr/bin/env python3
"""
Interactive manual search against the local Chroma vector index.

Requires a previously built Chroma index at PERSIST_DIR.
"""

from sentence_transformers import SentenceTransformer
import chromadb

BGE_QUERY_INSTRUCTION = "Represent this sentence for searching relevant passages: "

PERSIST_DIR = "data/pmc/chroma_index_bge_base"
COLLECTION_NAME = "pmc_chunks_bge_base"
MODEL_NAME = "BAAI/bge-base-en-v1.5"

def main():
    model = SentenceTransformer(MODEL_NAME)
    client = chromadb.PersistentClient(path=PERSIST_DIR)
    collection = client.get_collection(COLLECTION_NAME)

    while True:
        query = input("\nEnter query (or type exit): ").strip()
        if query.lower() == "exit":
            break
        if not query:
            print("Empty query. Please type something.")
            continue

        query_text = BGE_QUERY_INSTRUCTION + query
        query_embedding = model.encode(
            [query_text],
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )[0].tolist()

        results = collection.query(
            query_embeddings=[query_embedding],
            n_results=5
        )

        ids = results["ids"][0]
        docs = results["documents"][0]
        metas = results["metadatas"][0]
        dists = results["distances"][0]

        for i in range(len(ids)):
            print(f"\n--- Rank {i+1} ---")
            print("chunk_id:", ids[i])
            print("distance:", dists[i])
            print("title:", metas[i].get("source_title"))
            print("journal:", metas[i].get("journal"))
            print("pmc_block:", metas[i].get("pmc_block"))
            print("text preview:", docs[i][:500])

if __name__ == "__main__":
    main()
