
import json
import re

from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_google_genai.chat_models import (
    GoogleAPIError,
    GoogleRateLimitError
)


# ==========================================
# 1. INITIALIZE EVALUATION MODELS
# ==========================================

primary_judge = ChatGoogleGenerativeAI(
    model="gemini-3.8-flash",
    temperature=0
)

fallback_judge = ChatGoogleGenerativeAI(
    model="gemini-3.5-flash-lite",
    temperature=0
)


# ==========================================
# 2. EXTRACT JSON FROM MODEL RESPONSE
# ==========================================

def extract_json(response):

    content = response.content

    if isinstance(content, list):
        content = "\n".join(
            block["text"]
            for block in content
            if isinstance(block, dict)
            and block.get("type") == "text"
        )

    content = str(content).strip()

    # Handle JSON inside Markdown code fences
    content = re.sub(
        r"^```(?:json)?\s*|\s*```$",
        "",
        content,
        flags=re.IGNORECASE
    )

    # Extract the JSON object
    match = re.search(r"\{.*\}", content, re.DOTALL)

    if not match:
        raise ValueError("No valid JSON object found.")

    return json.loads(match.group())


# ==========================================
# 3. EVALUATE ANSWER FAITHFULNESS
# ==========================================

def evaluate_faithfulness(question, answer, retrieved_chunks):

    if not retrieved_chunks:
        return {
            "faithfulness_score": None,
            "supported_claims": [],
            "unsupported_claims": [],
            "total_claims": 0,
            "faithfulness_pass": False,
            "error": "No retrieved context available."
        }

    context = "\n\n".join(
        f"""
Source: {chunk['source_file']}
Page: {chunk['page_number']}
Content: {chunk['text']}
"""
        for chunk in retrieved_chunks
    )

    prompt = f"""
You are an independent evaluator for a healthcare manual RAG system.

Your task is to evaluate whether the generated answer is FACTUALLY
SUPPORTED by the retrieved context.

QUESTION:
{question}

RETRIEVED CONTEXT:
{context}

GENERATED ANSWER:
{answer}

INSTRUCTIONS:

1. Identify every distinct factual claim in the answer.
2. Check each claim against the retrieved context.
3. Mark a claim supported ONLY if the context directly supports it.
4. Mark unsupported claims as false, even if they sound plausible.
5. Do not use external knowledge.
6. Ignore conversational phrases that contain no factual information.
7. Treat medical instructions, warnings, measurements and
   device-related details especially strictly.
8. Do not treat a citation's presence as proof that its claim
   is supported.

Return ONLY valid JSON in this exact structure:

{{
    "claims": [
        {{
            "claim": "A factual statement from the answer",
            "supported": true,
            "evidence": "Relevant supporting text from context",
            "reason": "Why this claim is supported or unsupported"
        }}
    ]
}}

If there are no factual claims, return an empty claims array.
"""

    models = [
        primary_judge,
        fallback_judge
    ]

    for model in models:

        try:
            response = model.invoke(prompt)
            evaluation = extract_json(response)

            claims = evaluation.get("claims", [])

            supported = [
                claim for claim in claims
                if claim.get("supported") is True
            ]

            unsupported = [
                claim for claim in claims
                if claim.get("supported") is not True
            ]

            total = len(claims)

            score = (
                len(supported) / total
                if total > 0
                else None
            )

            return {
                "faithfulness_score": (
                    round(score, 4)
                    if score is not None
                    else None
                ),
                "supported_claims": supported,
                "unsupported_claims": unsupported,
                "total_claims": total,
                "faithfulness_pass": (
                    total > 0 and len(unsupported) == 0
                ),
                "error": None
            }

        except (GoogleRateLimitError, GoogleAPIError) as error:
            print(f"Faithfulness evaluator API error: {error}")
            continue

        except (ValueError, json.JSONDecodeError) as error:
            print(f"Could not parse evaluator response: {error}")
            continue

    return {
        "faithfulness_score": None,
        "supported_claims": [],
        "unsupported_claims": [],
        "total_claims": 0,
        "faithfulness_pass": False,
        "error": "Both evaluation models failed."
    }
