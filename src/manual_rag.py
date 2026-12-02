
import re
from pathlib import Path

from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_google_genai.chat_models import (
    GoogleAPIError,
    GoogleRateLimitError
)

from manual_search import search_manuals


# ==========================================
# 1. LOAD ENVIRONMENT VARIABLES
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env")


# ==========================================
# 2. INITIALIZE GEMINI MODELS
# ==========================================

primary_llm = ChatGoogleGenerativeAI(
    model="gemini-3.8-flash",
    temperature=0
)

fallback_llm = ChatGoogleGenerativeAI(
    model="gemini-3.5-flash-lite",
    temperature=0
)


# ==========================================
# 3. EXTRACT TEXT FROM LLM RESPONSE
# ==========================================

def extract_answer(response):

    content = response.content

    if isinstance(content, str):
        return content

    if isinstance(content, list):

        return "\n".join(
            block["text"]
            for block in content
            if isinstance(block, dict)
            and block.get("type") == "text"
        )

    return str(content)


# ==========================================
# 4. VERIFY GENERATED CITATIONS
# ==========================================

def verify_citations(answer, retrieved_chunks):

    valid_sources = {
        (
            chunk["source_file"],
            str(chunk["page_number"])
        )
        for chunk in retrieved_chunks
    }

    citation_pattern = (
        r"\[Source:\s*([^,\]]+),\s*Page\s*(\d+)\]"
    )

    citations = re.findall(
        citation_pattern,
        answer
    )

    verified = []
    unverified = []

    for source, page in citations:

        citation = (
            source.strip(),
            page.strip()
        )

        if citation in valid_sources:
            verified.append(citation)
        else:
            unverified.append(citation)

    return {
        "total_citations": len(citations),
        "verified_citations": verified,
        "unverified_citations": unverified,
        "all_citations_valid": (
            len(citations) > 0
            and len(unverified) == 0
        )
    }


# ==========================================
# 5. GENERATE MANUAL ANSWER
# ==========================================

def generate_manual_answer(question, product_name=None):

    # Step 1: Retrieve relevant manual chunks

    retrieved_chunks = search_manuals(
        query=question,
        top_k=5,
        product_name=product_name
    )

    # Step 2: Handle empty retrieval

    if not retrieved_chunks:

        return {
            "question": question,
            "answer": (
                "I could not find relevant English information "
                "in the available Philips manuals."
            ),
            "model_used": None,
            "retrieved_chunks": [],
            "citation_verification": {
                "total_citations": 0,
                "verified_citations": [],
                "unverified_citations": [],
                "all_citations_valid": False
            }
        }

    # Step 3: Prepare context

    context = ""

    for chunk in retrieved_chunks:

        context += f"""
Source: {chunk['source_file']}
Product: {chunk['product_name']}
Document Type: {chunk['document_type']}
Page Number: {chunk['page_number']}

Content:
{chunk['text']}

--------------------------------
"""

    # Step 4: Create prompt

    prompt = f"""
You are a Philips product manual assistant.

Answer the user's question using ONLY the information
provided in the retrieved manual context.

RULES:

1. Do not invent facts, instructions, warnings, or figures.
2. If the answer is not available in the context,
   clearly state that the available manual excerpts
   do not provide enough information.
3. Explain instructions in simple, clear language.
4. Use numbered steps when explaining a procedure.
5. Preserve important warnings and cautions.
6. Do not contradict the manufacturer's instructions.
7. Cite every important instruction using the source
   filename and page number.
8. Do not cite information from outside the context.

CITATION FORMAT:

[Source: Philips6.pdf, Page 9]

RETRIEVED MANUAL CONTEXT:

{context}

USER QUESTION:

{question}

ANSWER:
"""

    # Step 5: Try primary model, then fallback

    models = [
        ("Gemini 3.8 Flash", primary_llm),
        ("Gemini 3.5 Flash-Lite", fallback_llm)
    ]

    answer = None
    successful_model = None

    for model_name, model in models:

        try:

            print(f"\nTrying {model_name}...")

            response = model.invoke(prompt)

            answer = extract_answer(response)
            successful_model = model_name

            print(
                f"Successfully generated using {model_name}"
            )

            break

        except GoogleRateLimitError as error:

            print(
                f"\n{model_name} quota/rate limit error: {error}"
            )

            print("Switching to the next model...")

        except GoogleAPIError as error:

            print(f"\n{model_name} API error: {error}")

            print("Switching to the next model...")

    # Step 6: Handle model failures

    if answer is None:

        answer = (
            "Both Gemini models are currently unavailable. "
            "Please try again later."
        )

    # Step 7: Verify citations

    citation_verification = verify_citations(
        answer,
        retrieved_chunks
    )

    # Step 8: Return complete result

    return {
        "question": question,
        "answer": answer,
        "model_used": successful_model,
        "retrieved_chunks": retrieved_chunks,
        "citation_verification": citation_verification
    }


# ==========================================
# 6. DISPLAY RESULTS
# ==========================================

def display_result(result):

    print("\n" + "=" * 60)
    print("GENERATED ANSWER")
    print("=" * 60)

    print(result["answer"])

    print("\nModel used:", result["model_used"] or "None")

    # Citation verification

    verification = result["citation_verification"]

    print("\nCitation Verification:")
    print("Total citations:", verification["total_citations"])
    print("Verified citations:", verification["verified_citations"])
    print("Unverified citations:", verification["unverified_citations"])
    print("All citations valid:", verification["all_citations_valid"])

    # Retrieved chunks

    print("\n" + "=" * 60)
    print("RETRIEVED CHUNKS")
    print("=" * 60)

    if not result["retrieved_chunks"]:
        print("No relevant chunks retrieved.")
        return

    for index, chunk in enumerate(
        result["retrieved_chunks"],
        start=1
    ):

        print(f"\nChunk {index}")
        print("-" * 40)

        print("Source:", chunk["source_file"])
        print("Product:", chunk["product_name"])
        print("Document type:", chunk["document_type"])
        print("Page:", chunk["page_number"])

        print(
            "Similarity:",
            round(chunk["similarity_score"], 4)
        )

        print("\nContent:")
        print(chunk["text"])


# ==========================================
# 7. MAIN INTERACTION LOOP
# ==========================================

if __name__ == "__main__":

    print("\nPHILIPS MANUAL RAG ASSISTANT")
    print("=" * 60)

    while True:

        question = input(
            "\nAsk something about Philips manuals "
            "(or type 'exit'): "
        )

        if question.lower().strip() == "exit":

            print("Exiting Philips Manual RAG assistant.")
            break

        if not question.strip():
            continue

        # Dynamic product selection

        product_name = input(
            "\nEnter product name "
            "(or press Enter to search all products): "
        ).strip()

        if not product_name:
            product_name = None

        # Generate answer

        try:

            result = generate_manual_answer(
                question,
                product_name=product_name
            )

            display_result(result)

        except Exception as error:

            print("\nAn unexpected error occurred:", error)
