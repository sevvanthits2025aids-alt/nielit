import chromadb
from chromadb.utils.embedding_functions import SentenceTransformerEmbeddingFunction

client = chromadb.PersistentClient(path="./chroma_db")

embedding_function = SentenceTransformerEmbeddingFunction(
    model_name="all-MiniLM-L6-v2"
)

collection = client.get_or_create_collection(
    name="industrial_documents",
    embedding_function=embedding_function
)

documents = [
    {
        "id": "maintenance_guide",
        "path": "documents/machine_maintenance.txt"
    },
    {
        "id": "safety_guidelines",
        "path": "documents/safety_guidelines.txt"
    }
]

for doc in documents:

    with open(
        doc["path"],
        "r",
        encoding="utf-8"
    ) as file:
        content = file.read()

    collection.upsert(
        ids=[doc["id"]],
        documents=[content],
        metadatas=[{
            "source": doc["id"],
            "document_type": "text"
        }]
    )

print("All documents stored successfully!")