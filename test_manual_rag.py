from src.manual_rag import (
    retrieve_manual_chunks,
    generate_answer_from_chunks
)

chunks = retrieve_manual_chunks(
    question="How do I clean the mask?",
    product_name="DreamWear Full Face Mask"
)

print("\nRetrieved chunks:", len(chunks))

for chunk in chunks:
    print(
        chunk["product_name"],
        chunk["page_number"],
        chunk["similarity_score"]
    )

result = generate_answer_from_chunks(
    question="How do I clean the mask?",
    retrieved_chunks=chunks,
    product_name="DreamWear Full Face Mask"
)

print("\nGenerated Answer:")
print(result["answer"])