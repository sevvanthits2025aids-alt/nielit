import chromadb

client = chromadb.PersistentClient(path="./chroma_db")
collection = client.get_collection("industrial_documents")

data = collection.get(include=["metadatas"])

sources = {}

for metadata in data["metadatas"]:
    source = metadata.get("source", "Unknown")
    sources[source] = sources.get(source, 0) + 1

print("TOTAL DOCUMENTS:", len(sources))
print("TOTAL CHUNKS:", collection.count())

print("\nDOCUMENT-WISE CHUNK COUNT:")

for name, count in sources.items():
    print(name, "->", count, "chunks")