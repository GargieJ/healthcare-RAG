
import re
from pathlib import Path

from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_google_genai.chat_models import (
    GoogleAPIError,
    GoogleRateLimitError
)

from src.manual_search import search_manuals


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
# 5. RETRIEVE MANUAL CHUNKS
# ==========================================

def retrieve_manual_chunks(
    question,
    product_name=None,
    product_names=None,
    top_k=5
):

    if product_names:
        selected_products = list(
            dict.fromkeys(product_names)
        )

    elif product_name:
        selected_products = [product_name]

    else:
        selected_products = None

    retrieved_chunks = search_manuals(
        query=question,
        top_k=top_k,
        product_name=product_name,
        product_names=selected_products
    )

    return retrieved_chunks


# ==========================================
# 6. GENERATE ANSWER FROM APPROVED CHUNKS
# ==========================================

def generate_answer_from_chunks(
    question,
    retrieved_chunks,
    product_name=None,
    product_names=None
):

    # Step 1: Resolve product filters

    if product_names:
        selected_products = list(
            dict.fromkeys(product_names)
        )

    elif product_name:
        selected_products = [product_name]

    else:
        selected_products = None

    is_comparison = (
        selected_products is not None
        and len(selected_products) > 1
    )

    # Step 2: Check comparison evidence

    if is_comparison:

        retrieved_products = {
            chunk["product_name"]
            for chunk in retrieved_chunks
        }

        missing_products = [
            product
            for product in selected_products
            if product not in retrieved_products
        ]

        if missing_products:

            missing_text = ", ".join(missing_products)

            answer = (
                "I could not find sufficient relevant information "
                "in the retrieved manual excerpts for: "
                f"{missing_text}. Therefore, I cannot provide "
                "a reliable comparison of all the requested products."
            )

            return {
                "question": question,
                "answer": answer,
                "model_used": None,
                "retrieved_chunks": retrieved_chunks,
                "citation_verification": {
                    "total_citations": 0,
                    "verified_citations": [],
                    "unverified_citations": [],
                    "all_citations_valid": False
                }
            }

    # Step 3: Handle empty retrieval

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

    # Step 4: Prepare retrieved context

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

    # Step 5: Select task instructions

    if is_comparison:

        task_instructions = f"""
The user is asking for a comparison between these products:

{", ".join(selected_products)}

COMPARISON RULES:

1. Compare products using ONLY their respective retrieved excerpts.
2. Identify which product each piece of evidence belongs to.
3. Do not transfer instructions, features, or intended uses
   from one product to another.
4. Compare only the aspect requested by the user.
5. Explain similarities and differences where supported.
6. If a comparison detail is unavailable for one product,
   explicitly state that the manual does not provide it.
7. Do not assume missing information means the products
   have the same feature or usage.
8. Do not invent facts to make the comparison complete.
9. Cite every important claim using the source filename
   and page number.
10. Keep citations separate. Never combine multiple sources
    or page numbers into one citation.
"""

    else:

        task_instructions = """
Answer the user's question about the relevant Philips product.

1. Use ONLY the retrieved manual excerpts.
2. Do not invent facts, instructions, warnings, or figures.
3. If the answer is unavailable, clearly state that the
   retrieved excerpts do not provide enough information.
4. Explain instructions in simple, clear language.
5. Use numbered steps when explaining a procedure.
6. Preserve important warnings and cautions.
7. Do not contradict the manufacturer's instructions.
8. Cite every important instruction using the source
   filename and page number.
"""

    # Step 6: Create prompt

    prompt = f"""
You are a Philips product manual assistant.

Your task is to answer the user's question accurately
using ONLY the retrieved manual context.

GENERAL RULES:

- Do not use external knowledge.
- Do not invent facts or instructions.
- Preserve important warnings and limitations.
- Clearly communicate when the available evidence is insufficient.

{task_instructions}

CITATION FORMAT:

[Source: Philips6.pdf, Page 9]

Use one citation per source and page.
Do not combine multiple pages or sources inside one citation.

RETRIEVED MANUAL CONTEXT:

{context}

USER QUESTION:

{question}

ANSWER:
"""

    # Step 7: Try primary model, then fallback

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

    # Step 8: Handle model failures

    if answer is None:

        answer = (
            "Both Gemini models are currently unavailable. "
            "Please try again later."
        )

    # Step 9: Verify citations against approved chunks

    citation_verification = verify_citations(
        answer,
        retrieved_chunks
    )

    # Step 10: Return complete result

    return {
        "question": question,
        "answer": answer,
        "model_used": successful_model,
        "retrieved_chunks": retrieved_chunks,
        "citation_verification": citation_verification
    }


# ==========================================
# 7. BACKWARD-COMPATIBLE GENERATION FUNCTION
# ==========================================

def generate_manual_answer(
    question,
    product_name=None,
    product_names=None
):

    retrieved_chunks = retrieve_manual_chunks(
        question=question,
        product_name=product_name,
        product_names=product_names
    )

    return generate_answer_from_chunks(
        question=question,
        retrieved_chunks=retrieved_chunks,
        product_name=product_name,
        product_names=product_names
    )


# ==========================================
# 8. DISPLAY RESULTS
# ==========================================

def display_result(result):

    print("\n" + "=" * 60)
    print("GENERATED ANSWER")
    print("=" * 60)

    print(result["answer"])

    print("\nModel used:", result["model_used"] or "None")

    verification = result["citation_verification"]

    print("\nCitation Verification:")
    print("Total citations:", verification["total_citations"])
    print("Verified citations:", verification["verified_citations"])
    print("Unverified citations:", verification["unverified_citations"])
    print("All citations valid:", verification["all_citations_valid"])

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
        print("Similarity:", round(chunk["similarity_score"], 4))

        print("\nContent:")
        print(chunk["text"])


# ==========================================
# 9. MAIN INTERACTION LOOP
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

        product_name = input(
            "\nEnter product name "
            "(or press Enter to search all products): "
        ).strip()

        if not product_name:
            product_name = None

        try:

            result = generate_manual_answer(
                question,
                product_name=product_name
            )

            display_result(result)

        except Exception as error:

            print("\nAn unexpected error occurred:", error)
