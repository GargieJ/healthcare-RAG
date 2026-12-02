
from pathlib import Path

from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_google_genai.chat_models import (
    GoogleAPIError,
    GoogleRateLimitError
)

from semantic_search import search_slides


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
# 4. GENERATE ANSWER
# ==========================================

def generate_answer(question):

    # Step 1: Retrieve relevant slides

    retrieved_slides = search_slides(
        question,
        top_k=5
    )

    # Step 2: Prepare context

    context = ""

    for slide in retrieved_slides:

        context += f"""
Slide Number: {slide['slide_number']}

Content:
{slide['text']}

-------------------------
"""

    # Step 3: Create prompt

    prompt = f"""
You are an assistant answering questions about
Philips' 2025 annual report.

Answer the user's question using ONLY the information
provided in the context below.

Rules:
1. Do not invent facts or figures.
2. If the answer is not available in the context,
   clearly say that.
3. Give a clear and concise answer.
4. Cite the slide numbers supporting your answer.
5. Distinguish reported facts from your own interpretation.

CONTEXT:
{context}

USER QUESTION:
{question}

ANSWER:
"""

    # Step 4: Try primary model, then fallback model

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

            print(f"Successfully generated using {model_name}")

            break

        except GoogleRateLimitError as error:

            print(f"\n{model_name} quota/rate limit error: {error}")
            print("Switching to the next model...")

        except GoogleAPIError as error:

            print(f"\n{model_name} API error: {error}")
            print("Switching to the next model...")

    # Step 5: Prepare final output

    if answer is None:

        answer = (
            "Both Gemini models are currently unavailable. "
            "Please try again later."
        )

    result = {
        "question": question,
        "answer": answer,
        "model_used": successful_model,
        "retrieved_chunks": retrieved_slides
    }

    return result


# ==========================================
# 5. MAIN INTERACTION LOOP
# ==========================================

if __name__ == "__main__":

    while True:

        question = input(
            "\nAsk something about Philips (or type 'exit'): "
        )

        if question.lower().strip() == "exit":

            print("Exiting Philips RAG assistant.")
            break

        if not question.strip():
            continue

        result = generate_answer(question)

        # Display generated answer

        print("\n" + "=" * 60)
        print("GENERATED ANSWER")
        print("=" * 60)

        print(result["answer"])

        print("\nModel used:", result["model_used"] or "None")

        # Display retrieved chunks

        print("\n" + "=" * 60)
        print("RETRIEVED CHUNKS")
        print("=" * 60)

        for index, slide in enumerate(
            result["retrieved_chunks"],
            start=1
        ):

            print(f"\nChunk {index}")
            print("-" * 40)

            print("Slide Number:", slide["slide_number"])

            print(
                "Similarity Score:",
                round(slide["similarity_score"], 4)
            )

            print("\nContent:")
            print(slide["text"])

        print("\n" + "=" * 60)
