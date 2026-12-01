import chromadb

client = chromadb.PersistentClient(path="./chroma_db")

collection = client.get_collection(
    name="industrial_documents"
)

query = input("Ask about the document: ")

results = collection.query(
    query_texts=[query],
    n_results=1
)

print("\nRetrieved information:")
print(results["documents"][0][0])
