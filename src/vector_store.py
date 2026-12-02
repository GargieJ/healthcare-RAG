
from pathlib import Path
import json
import chromadb


# --------------------------------------------------
# 1. Define project paths
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent

JSON_PATH = BASE_DIR / "data" / "slide_embeddings.json"
CHROMA_PATH = BASE_DIR / "data" / "chroma_db"


# --------------------------------------------------
# 2. Load existing embedding records
# --------------------------------------------------

with open(JSON_PATH, "r", encoding="utf-8") as file:
    records = json.load(file)

print("Records loaded from JSON:", len(records))


# --------------------------------------------------
# 3. Initialize persistent ChromaDB client
# --------------------------------------------------

client = chromadb.PersistentClient(
    path=str(CHROMA_PATH)
)


# --------------------------------------------------
# 4. Create or access a collection
# --------------------------------------------------

collection = client.get_or_create_collection(
    name="philips_annual_report",
    metadata={"hnsw:space": "cosine"}
)


# --------------------------------------------------
# 5. Prepare records for ChromaDB
# --------------------------------------------------

ids = []
documents = []
embeddings = []
metadatas = []

for index, record in enumerate(records):

    ids.append(f"slide_{index + 1}")

    documents.append(record["text"])

    embeddings.append(record["embedding"])

    # ChromaDB metadata supports scalar values.
    # Convert the original metadata into a compatible format.
    metadata = {
        key: value
        for key, value in record["metadata"].items()
        if isinstance(value, (str, int, float, bool))
    }

    metadatas.append(metadata)


# --------------------------------------------------
# 6. Insert existing embeddings into ChromaDB
# --------------------------------------------------

if collection.count() == 0:

    collection.add(
        ids=ids,
        documents=documents,
        embeddings=embeddings,
        metadatas=metadatas
    )

    print("Embeddings successfully inserted!")

else:
    print("Collection already contains records.")
    print("Skipping insertion to avoid duplicate IDs.")


# --------------------------------------------------
# 7. Verify storage
# --------------------------------------------------

print("\n-----------------------------")
print("CHROMADB MIGRATION COMPLETED")
print("-----------------------------")

print("Collection:", collection.name)
print("Total records:", collection.count())
print("Vector dimensions:", collection.peek()["embeddings"][0].shape[0]
      if hasattr(collection.peek()["embeddings"][0], "shape")
      else len(collection.peek()["embeddings"][0]))
print("Database location:", CHROMA_PATH)
