
import sys
import asyncio
import json
import re
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
SRC_DIR = BASE_DIR / "src"

sys.path.insert(0, str(SRC_DIR))

from google.adk.events import Event
from google.adk.runners import Runner
from google.adk.sessions import InMemorySessionService
from google.genai import types

from src.philips_agent.agent import root_agent
from src.manual_rag import generate_manual_answer


# -----------------------------------------
# CONFIGURATION
# -----------------------------------------

APP_NAME = "philips_healthcare_rag"
USER_ID = "test_user"

session_service = InMemorySessionService()

runner = Runner(
    agent=root_agent,
    app_name=APP_NAME,
    session_service=session_service
)


# -----------------------------------------
# HELPER: EXTRACT EVENT TEXT
# -----------------------------------------

def extract_text(event):
    if not event.content or not event.content.parts:
        return ""

    return "\n".join(
        part.text
        for part in event.content.parts
        if part.text
    )


# -----------------------------------------
# HELPER: PARSE REWRITER JSON
# -----------------------------------------

def parse_rewriter_output(raw_output):

    cleaned = raw_output.strip()

    cleaned = re.sub(
        r"^```(?:json)?\s*|\s*```$",
        "",
        cleaned,
        flags=re.IGNORECASE
    )

    try:
        result = json.loads(cleaned)
    except json.JSONDecodeError as error:
        raise ValueError(
            f"Query rewriter returned invalid JSON:\n{raw_output}"
        ) from error

    required_fields = [
        "standalone_query",
        "product_name",
        "topic",
        "needs_clarification",
        "clarification_question"
    ]

    for field in required_fields:
        if field not in result:
            raise ValueError(
                f"Missing field in rewriter output: {field}"
            )

    return result


# -----------------------------------------
# HELPER: SAVE MESSAGE TO ADK SESSION
# -----------------------------------------

async def save_session_message(
    session_id,
    author,
    message,
    role
):

    session = await session_service.get_session(
        app_name=APP_NAME,
        user_id=USER_ID,
        session_id=session_id
    )

    event = Event(
        author=author,
        content=types.Content(
            role=role,
            parts=[
                types.Part.from_text(text=message)
            ]
        )
    )

    await session_service.append_event(
        session,
        event
    )


# -----------------------------------------
# PROCESS ONE USER QUESTION
# -----------------------------------------

async def ask_agent(session_id, question):

    # Check whether this session already has
    # a previous user question.

    session = await session_service.get_session(
        app_name=APP_NAME,
        user_id=USER_ID,
        session_id=session_id
    )

    has_history = any(
        event.author == "user"
        for event in session.events
    )

    standalone_query = question
    product_name = None

    # -------------------------------------
    # STEP 1: CONTEXTUAL QUERY REWRITING
    # -------------------------------------

    if has_history:

        print(
            "\n[1/2] ADK is understanding "
            "your question using conversation history...\n"
        )

        user_message = types.Content(
            role="user",
            parts=[
                types.Part.from_text(text=question)
            ]
        )

        rewritten_output = None

        async for event in runner.run_async(
            user_id=USER_ID,
            session_id=session_id,
            new_message=user_message
        ):

            if event.is_final_response():
                rewritten_output = extract_text(event)

        if not rewritten_output:
            print("ADK did not return a query rewrite.")
            return

        try:
            rewrite = parse_rewriter_output(
                rewritten_output
            )
        except ValueError as error:
            print(error)
            return

        if rewrite["needs_clarification"]:

            clarification = (
                rewrite["clarification_question"]
                or "Could you clarify your question?"
            )

            print("\nPHILIPS ASSISTANT:")
            print(clarification)

            await save_session_message(
                session_id,
                root_agent.name,
                clarification,
                "model"
            )

            return

        standalone_query = rewrite["standalone_query"]
        product_name = rewrite["product_name"]

        if not standalone_query:
            print(
                "The query rewriter did not produce "
                "a standalone query."
            )
            return

        print("Rewritten query:", standalone_query)
        print("Detected product:", product_name or "Not specified")
        print("Detected topic:", rewrite["topic"] or "Not specified")

    else:

        print(
            "\n[1/2] First question detected. "
            "Skipping ADK query rewriting.\n"
        )

        # Since Runner is bypassed, manually save
        # the first user question in the session.

        await save_session_message(
            session_id,
            "user",
            question,
            "user"
        )

    # -------------------------------------
    # STEP 2: EXISTING RAG PIPELINE
    # -------------------------------------

    print(
        "\n[2/2] Retrieving manual content "
        "and generating answer...\n"
    )

    result = generate_manual_answer(
        question=standalone_query,
        product_name=product_name
    )

    answer = result["answer"]

    print("\nPHILIPS ASSISTANT:")
    print(answer)

    verification = result["citation_verification"]

    print("\nCITATION VERIFICATION:")
    print(
        f"Total: {verification['total_citations']} | "
        f"Verified: {len(verification['verified_citations'])} | "
        f"Unverified: {len(verification['unverified_citations'])}"
    )

    # -------------------------------------
    # SAVE RAG ANSWER IN ADK SESSION
    # -------------------------------------

    await save_session_message(
        session_id,
        root_agent.name,
        answer,
        "model"
    )

    print("\n" + "-" * 60)


# -----------------------------------------
# MAIN CONVERSATION
# -----------------------------------------

async def main():

    session = await session_service.create_session(
        app_name=APP_NAME,
        user_id=USER_ID
    )

    print("\nPHILIPS CONVERSATIONAL RAG")
    print("Session ID:", session.id)
    print("Type 'exit' to end the conversation.")
    print("-" * 60)

    while True:

        question = input("\nYou: ").strip()

        if question.lower() in ["exit", "quit"]:
            print("\nConversation ended.")
            break

        if not question:
            continue

        try:
            await ask_agent(
                session_id=session.id,
                question=question
            )

        except Exception as error:
            print(f"\nAn error occurred: {error}")


if __name__ == "__main__":
    asyncio.run(main())
