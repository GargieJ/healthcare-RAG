
from pathlib import Path
import time
import json

from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain_google_genai import GoogleGenerativeAIEmbeddings


# 1. Load environment variables

BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env")

PDF_PATH = BASE_DIR / "data" / "PhilipsDoc.pdf"
OUTPUT_PATH = BASE_DIR / "data" / "slide_embeddings.json"


# 2. Load first 100 slides

loader = PyPDFLoader(str(PDF_PATH))

slides = []

for page in loader.lazy_load():
    if len(slides) == 100:
        break

    slides.append(page)

print("Total slides loaded:", len(slides))


# 3. Initialize embedding model

embedding_model = GoogleGenerativeAIEmbeddings(
    model="gemini-embedding-001",
    task_type="RETRIEVAL_DOCUMENT",
    output_dimensionality=768
)


# 4. Prepare storage

all_records = []
batch_size = 5

# 5. Generate embeddings batch by batch

for i in range(0, len(slides), batch_size):

    batch_slides = slides[i:i + batch_size]

    batch_texts = [
        slide.page_content for slide in batch_slides
    ]

    print(
        f"\nProcessing slides {i + 1} "
        f"to {i + len(batch_slides)}..."
    )

    batch_vectors = embedding_model.embed_documents(batch_texts)

    # Associate each vector with its original slide
    for slide, vector in zip(batch_slides, batch_vectors):

        record = {
            "text": slide.page_content,
            "metadata": slide.metadata,
            "embedding": vector
        }

        all_records.append(record)

    # Save after every successful batch
    with open(OUTPUT_PATH, "w", encoding="utf-8") as file:
        json.dump(all_records, file, ensure_ascii=False)

    print(f"Saved {len(all_records)}/{len(slides)} embeddings")

    # Wait between batches
    if i + batch_size < len(slides):
        print("Waiting 60 seconds...")
        time.sleep(60)


# 6. Final verification

print("\n-----------------------------")
print("EMBEDDING STORAGE COMPLETED")
print("-----------------------------")

print("Total records saved:", len(all_records))
print("Vector dimensions:", len(all_records[0]["embedding"]))
print("Saved file:", OUTPUT_PATH)
