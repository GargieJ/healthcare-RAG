
from pathlib import Path
import time

import chromadb
from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_google_genai import GoogleGenerativeAIEmbeddings


# ==================================================
# 1. PROJECT CONFIGURATION
# ==================================================

BASE_DIR = Path(__file__).resolve().parent.parent

MANUALS_DIR = BASE_DIR / "data" / "manuals"
CHROMA_PATH = BASE_DIR / "data" / "chroma_db"

load_dotenv(BASE_DIR / ".env")

BATCH_SIZE = 20
BATCH_DELAY = 2
MAX_RETRIES = 5


# ==================================================
# 2. DOCUMENT METADATA
# ==================================================

DOCUMENT_INFO = {
    "Philips1.pdf": {
        "product_name": "IntraSight Plus",
        "product_family": "IntraSight",
        "document_type": "customer_release_notes",
    },
    "Philips2.pdf": {
        "product_name": "Pegasys",
        "product_family": "Pegasys",
        "document_type": "dicom_conformance_statement",
    },
    "Philips3.pdf": {
        "product_name": "IntraSight Plus",
        "product_family": "IntraSight",
        "document_type": "instructions_for_use",
    },
    "Philips4.pdf": {
        "product_name": "Pinnacle3",
        "product_family": "Pinnacle3",
        "document_type": "dicom_conformance_statement",
    },
    "Philips5.pdf": {
        "product_name": "Philips Ultrasound Products",
        "product_family": "Ultrasound",
        "document_type": "regulatory_notice",
    },
    "Philips6.pdf": {
        "product_name": "DreamWear Full Face Mask",
        "product_family": "DreamWear",
        "document_type": "instructions_for_use",
    },
    "Philips7.pdf": {
        "product_name": "DreamWear Silicone Pillows Mask",
        "product_family": "DreamWear",
        "document_type": "instructions_for_use",
    },
    "Philips8.pdf": {
        "product_name": "Wisp Nasal Mask and Wisp Youth Nasal Mask",
        "product_family": "Wisp",
        "document_type": "instructions_for_use",
    },
    "Philips9.pdf": {
        "product_name": "Wisp Pediatric Nasal Mask",
        "product_family": "Wisp",
        "document_type": "instructions_for_use",
    },
    "Philips10.pdf": {
        "product_name": "DreamStation Cellular Modem",
        "product_family": "DreamStation",
        "document_type": "installation_and_operation_guide",
    },
}


# ==================================================
# 3. DOCUMENT SPLITTER
# ==================================================

splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=150,
    add_start_index=True,
)


# ==================================================
# 4. LOAD AND SPLIT PDF DOCUMENTS
# ==================================================

def load_manual_chunks():

    all_chunks = []

    pdf_files = sorted(
        MANUALS_DIR.glob("*.pdf"),
        key=lambda path: int(
            path.stem.replace("Philips", "")
        )
    )

    if not pdf_files:
        raise FileNotFoundError(
            f"No PDF files found in {MANUALS_DIR}"
        )

    for pdf_path in pdf_files:

        if pdf_path.name not in DOCUMENT_INFO:
            print("Skipping unregistered file:", pdf_path.name)
            continue

        print(f"\nLoading {pdf_path.name}...")

        pages = PyPDFLoader(str(pdf_path)).load()

        document_info = DOCUMENT_INFO[pdf_path.name]

        non_empty_pages = []

        for page in pages:

            if not page.page_content.strip():
                continue

            page.metadata.update({
                "source_file": pdf_path.name,
                "product_name": document_info["product_name"],
                "product_family": document_info["product_family"],
                "document_type": document_info["document_type"],
                "language": "English",
            })

            non_empty_pages.append(page)

        chunks = splitter.split_documents(non_empty_pages)

        all_chunks.extend(chunks)

        print("Total pages:", len(pages))
        print("Indexable pages:", len(non_empty_pages))
        print("Generated chunks:", len(chunks))

    print("\n================================")
    print("DOCUMENT LOADING COMPLETED")
    print("================================")
    print("Total chunks:", len(all_chunks))

    return all_chunks


# ==================================================
# 5. INITIALIZE GEMINI EMBEDDING MODEL
# ==================================================

embedding_model = GoogleGenerativeAIEmbeddings(
    model="gemini-embedding-001",
    task_type="RETRIEVAL_DOCUMENT",
    output_dimensionality=768,
)


# ==================================================
# 6. INITIALIZE CHROMADB
# ==================================================

client = chromadb.PersistentClient(
    path=str(CHROMA_PATH)
)

collection = client.get_or_create_collection(
    name="philips_manuals",
    metadata={"hnsw:space": "cosine"},
)


# ==================================================
# 7. GENERATE DETERMINISTIC CHUNK IDS
# ==================================================

def generate_chunk_id(chunk):

    metadata = chunk.metadata

    source = metadata["source_file"]
    page = metadata["page"]
    start_index = metadata["start_index"]

    return (
        f"{source}_page_{page}_start_{start_index}"
    )


# ==================================================
# 8. EMBED AND STORE CHUNKS
# ==================================================

def ingest_chunks(chunks):

    total_chunks = len(chunks)

    print("\n================================")
    print("STARTING MANUAL INGESTION")
    print("================================")

    print("Total chunks:", total_chunks)
    print("Existing collection records:", collection.count())

    skipped_chunks = 0
    newly_stored_chunks = 0

    for start in range(0, total_chunks, BATCH_SIZE):

        batch = chunks[start:start + BATCH_SIZE]

        batch_number = start // BATCH_SIZE + 1

        ids = [
            generate_chunk_id(chunk)
            for chunk in batch
        ]

        # ------------------------------------------
        # Check which chunks already exist
        # ------------------------------------------

        existing_ids = set(
            collection.get(ids=ids)["ids"]
        )

        new_items = [
            chunk
            for chunk, chunk_id in zip(batch, ids)
            if chunk_id not in existing_ids
        ]

        skipped_count = len(batch) - len(new_items)

        skipped_chunks += skipped_count

        if not new_items:

            print(
                f"\nBatch {batch_number}: "
                "All chunks already stored. Skipping."
            )

            continue

        print(
            f"\nBatch {batch_number}: "
            f"Embedding {len(new_items)} new chunks..."
        )

        # ------------------------------------------
        # Prepare batch data
        # ------------------------------------------

        texts = [
            chunk.page_content
            for chunk in new_items
        ]

        new_ids = [
            generate_chunk_id(chunk)
            for chunk in new_items
        ]

        metadatas = [
            {
                key: value
                for key, value in chunk.metadata.items()
                if isinstance(value, (str, int, float, bool))
            }
            for chunk in new_items
        ]

        # ------------------------------------------
        # Generate embeddings with retry handling
        # ------------------------------------------

        vectors = None

        for attempt in range(MAX_RETRIES):

            try:

                vectors = embedding_model.embed_documents(
                    texts
                )

                break

            except Exception as error:

                error_message = str(error)

                is_rate_limit = (
                    "429" in error_message
                    or "RESOURCE_EXHAUSTED" in error_message
                )

                if not is_rate_limit:
                    raise

                if attempt == MAX_RETRIES - 1:

                    print(
                        "\nMaximum retry attempts reached."
                    )

                    raise

                wait_time = 45 * (attempt + 1)

                print(
                    "\nGemini API rate limit reached."
                )

                print(
                    f"Waiting {wait_time} seconds. "
                    f"Retry {attempt + 1}/{MAX_RETRIES - 1}"
                )

                time.sleep(wait_time)

        # ------------------------------------------
        # Store embeddings in ChromaDB
        # ------------------------------------------

        collection.upsert(
            ids=new_ids,
            documents=texts,
            embeddings=vectors,
            metadatas=metadatas,
        )

        newly_stored_chunks += len(new_items)

        print("Batch stored successfully.")

        print(
            "New chunks stored:",
            newly_stored_chunks
        )

        print(
            "Current collection count:",
            collection.count()
        )

        # Delay between successful batches
        time.sleep(BATCH_DELAY)

    # ==================================================
    # 9. FINAL VERIFICATION
    # ==================================================

    print("\n================================")
    print("MANUAL INGESTION COMPLETED")
    print("================================")

    print("Collection:", collection.name)

    print("New chunks stored:", newly_stored_chunks)

    print("Already existing chunks skipped:", skipped_chunks)

    print("Final collection count:", collection.count())

    print("Database location:", CHROMA_PATH)


# ==================================================
# 10. MAIN EXECUTION
# ==================================================

if __name__ == "__main__":

    chunks = load_manual_chunks()

    if chunks:

        ingest_chunks(chunks)

    else:

        print("No valid document chunks found.")
