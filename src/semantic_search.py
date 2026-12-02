
from pathlib import Path

from dotenv import load_dotenv
import chromadb

from langchain_google_genai import GoogleGenerativeAIEmbeddings


# --------------------------------------------------
# 1. Load environment variables
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent

load_dotenv(BASE_DIR / ".env")


# --------------------------------------------------
# 2. Connect to persistent ChromaDB
# --------------------------------------------------

CHROMA_PATH = BASE_DIR / "data" / "chroma_db"

client = chromadb.PersistentClient(
    path=str(CHROMA_PATH)
)

collection = client.get_collection(
    name="philips_annual_report"
)

print("ChromaDB records available:", collection.count())


# --------------------------------------------------
# 3. Initialize Gemini query embedding model
# --------------------------------------------------

embedding_model = GoogleGenerativeAIEmbeddings(
    model="gemini-embedding-001",
    task_type="RETRIEVAL_QUERY",
    output_dimensionality=768
)


# --------------------------------------------------
# 4. Search function
# --------------------------------------------------

def search_slides(query, top_k=5):

    # Convert the user's question into a vector
    query_vector = embedding_model.embed_query(query)

    # Search ChromaDB for the most similar slides
    results = collection.query(
        query_embeddings=[query_vector],
        n_results=min(top_k, collection.count()),
        include=[
            "documents",
            "metadatas",
            "distances"
        ]
    )

    retrieved_slides = []

    documents = results["documents"][0]
    metadatas = results["metadatas"][0]
    distances = results["distances"][0]

    for text, metadata, distance in zip(
        documents,
        metadatas,
        distances
    ):

        page_number = metadata.get("page_label")

        if page_number is None:
            page_number = metadata.get("page", 0) + 1

        # ChromaDB returns cosine distance.
        # Convert it into cosine similarity.
        similarity_score = 1 - distance

        retrieved_slides.append({
            "slide_number": page_number,
            "text": text,
            "similarity_score": float(similarity_score)
        })

    return retrieved_slides


# --------------------------------------------------
# 5. Interactive search loop
# --------------------------------------------------

if __name__ == "__main__":

    while True:

        user_query = input(
            "\nAsk something about Philips (or type 'exit'): "
        )

        if user_query.lower().strip() == "exit":
            break

        if not user_query.strip():
            continue

        results = search_slides(user_query)

        print("\nRetrieved slides:")

        for result in results:

            print(
                f"\nSlide: {result['slide_number']}"
                f"\nSimilarity: {result['similarity_score']:.4f}"
                f"\nContent: {result['text'][:300]}"
            )
