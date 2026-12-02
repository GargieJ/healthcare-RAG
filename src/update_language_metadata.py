from pathlib import Path

import chromadb
from langdetect import detect, DetectorFactory, LangDetectException

# Make language detection reproducible
DetectorFactory.seed = 0

BASE_DIR = Path(__file__).resolve().parent.parent
CHROMA_PATH = BASE_DIR / "data" / "chroma_db"

client = chromadb.PersistentClient(path=str(CHROMA_PATH))

collection = client.get_collection(name="philips_manuals")

print("Total manual chunks:", collection.count())

BATCH_SIZE = 100
offset = 0

updated = 0
skipped = 0
failed = 0

while True:
    records = collection.get(
        limit=BATCH_SIZE,
        offset=offset,
        include=["documents", "metadatas"]
    )

    documents = records["documents"]
    metadatas = records["metadatas"]
    ids = records["ids"]

    if not ids:
        break

    for chunk_id, document, metadata in zip(ids, documents, metadatas):

        try:
            # Very short chunks are unreliable for language detection
            if len(document.strip()) < 30:
                skipped += 1
                continue

            detected_language = detect(document)

            metadata["detected_language"] = detected_language

            collection.update(
                ids=[chunk_id],
                metadatas=[metadata]
            )

            updated += 1

        except LangDetectException:
            failed += 1

    offset += len(ids)

    print(
        f"Processed: {min(offset, collection.count())}/"
        f"{collection.count()} | Updated: {updated}"
    )

print("\n========== SUMMARY ==========")
print("Updated chunks:", updated)
print("Skipped short chunks:", skipped)
print("Failed detections:", failed)
print("Final collection count:", collection.count())