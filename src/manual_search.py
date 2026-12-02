
from pathlib import Path

import chromadb
from dotenv import load_dotenv
from langchain_google_genai import GoogleGenerativeAIEmbeddings


# --------------------------------------------------
# 1. PROJECT CONFIGURATION
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent
CHROMA_PATH = BASE_DIR / "data" / "chroma_db"

load_dotenv(BASE_DIR / ".env")


# --------------------------------------------------
# 2. CONNECT TO CHROMADB
# --------------------------------------------------

client = chromadb.PersistentClient(
    path=str(CHROMA_PATH)
)

collection = client.get_collection(
    name="philips_manuals"
)

print("Manual collection records:", collection.count())


# --------------------------------------------------
# 3. INITIALIZE QUERY EMBEDDING MODEL
# --------------------------------------------------

embedding_model = GoogleGenerativeAIEmbeddings(
    model="gemini-embedding-001",
    task_type="RETRIEVAL_QUERY",
    output_dimensionality=768
)


# --------------------------------------------------
# 4. SEARCH FUNCTION
# --------------------------------------------------

def search_manuals(query, top_k=5, product_name=None):

    # Convert user query into an embedding
    query_vector = embedding_model.embed_query(query)

    # English-only filter
    if product_name:
        query_filters = {
            "$and": [
                {"detected_language": "en"},
                {"product_name": product_name}
            ]
        }
    else:
        query_filters = {
            "detected_language": "en"
        }

    # Perform semantic search
    results = collection.query(
        query_embeddings=[query_vector],
        n_results=top_k,
        where=query_filters,
        include=[
            "documents",
            "metadatas",
            "distances"
        ]
    )

    retrieved_chunks = []

    documents = results["documents"][0]
    metadatas = results["metadatas"][0]
    distances = results["distances"][0]

    for text, metadata, distance in zip(
        documents,
        metadatas,
        distances
    ):

        retrieved_chunks.append({
            "source_file": metadata.get("source_file"),
            "product_name": metadata.get("product_name"),
            "document_type": metadata.get("document_type"),
            "page_number": metadata.get("page_label"),
            "language": metadata.get("detected_language"),
            "text": text,
            "similarity_score": float(1 - distance)
        })

        # Filter out weak semantic matches
    MIN_SIMILARITY = 0.65

    filtered_chunks = [
        chunk
        for chunk in retrieved_chunks
        if chunk["similarity_score"] >= MIN_SIMILARITY
    ]

    return filtered_chunks


# --------------------------------------------------
# 5. DISPLAY SEARCH RESULTS
# --------------------------------------------------

def display_results(retrieved_chunks):

    print("\n========== SEARCH RESULTS ==========")

    if not retrieved_chunks:
        print("No relevant English results found.")
        return

    for index, chunk in enumerate(
        retrieved_chunks,
        start=1
    ):

        print(f"\nResult {index}")

        print("Source:", chunk["source_file"])
        print("Product:", chunk["product_name"])
        print("Document type:", chunk["document_type"])
        print("Page:", chunk["page_number"])
        print("Language:", chunk["language"])

        print(
            "Similarity:",
            f"{chunk['similarity_score']:.4f}"
        )

        print("Content:", chunk["text"][:500])

        print("-" * 60)


# --------------------------------------------------
# 6. INTERACTIVE SEARCH
# --------------------------------------------------

if __name__ == "__main__":

    while True:

        user_query = input(
            "\nAsk something about Philips products "
            "(or type 'exit'): "
        )

        if user_query.lower().strip() == "exit":
            print("Exiting manual search.")
            break

        if not user_query.strip():
            continue

        try:

            retrieved_chunks = search_manuals(
                query=user_query,
                top_k=5,
                product_name="DreamWear Full Face Mask"
            )

            display_results(retrieved_chunks)

        except Exception as error:

            print("\nSearch failed:", error)
