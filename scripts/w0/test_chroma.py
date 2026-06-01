import chromadb

client = chromadb.PersistentClient(path="chroma_db")
collection = client.get_or_create_collection(name="test_collection")

collection.add(
    documents=["Hypertension is high blood pressure."],
    ids=["doc1"],
    metadatas=[{"source": "manual_test", "section": "definition"}]
)

results = collection.query(
    query_texts=["What is hypertension?"],
    n_results=1
)

print(results)
