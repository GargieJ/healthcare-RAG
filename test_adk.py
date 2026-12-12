
import sys
import asyncio
import json
import re
from pathlib import Path


# -----------------------------------------
# PROJECT PATHS
# -----------------------------------------

BASE_DIR = Path(__file__).resolve().parent
SRC_DIR = BASE_DIR / "src"

sys.path.insert(0, str(SRC_DIR))


# -----------------------------------------
# IMPORTS
# -----------------------------------------

from google.adk.events import Event
from google.adk.runners import Runner
from google.adk.sessions import InMemorySessionService
from google.genai import types

from src.philips_agent.agent import root_agent
from src.philips_agent.guardrail_agent import guardrail_agent
from src.philips_agent.chat import structure_response
from src.manual_rag import generate_manual_answer


# -----------------------------------------
# CONFIGURATION
# -----------------------------------------

APP_NAME = "philips_healthcare_rag"
USER_ID = "test_user"

GUARDRAIL_APP_NAME = "philips_guardrail_app"

session_service = InMemorySessionService()

guardrail_session_service = InMemorySessionService()


# Query Rewriter Runner
runner = Runner(
    agent=root_agent,
    app_name=APP_NAME,
    session_service=session_service
)


# Query Guardrail Runner
guardrail_runner = Runner(
    agent=guardrail_agent,
    app_name=GUARDRAIL_APP_NAME,
    session_service=guardrail_session_service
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
# HELPER: PARSE JSON OUTPUT
# -----------------------------------------

def parse_json_output(raw_output):

    cleaned = raw_output.strip()

    cleaned = re.sub(
        r"^```(?:json)?\s*|\s*```$",
        "",
        cleaned,
        flags=re.IGNORECASE
    )

    try:
        return json.loads(cleaned)

    except json.JSONDecodeError as error:

        raise ValueError(
            f"Agent returned invalid JSON:\n{raw_output}"
        ) from error


# -----------------------------------------
# HELPER: PARSE REWRITER OUTPUT
# -----------------------------------------

def parse_rewriter_output(raw_output):

    result = parse_json_output(raw_output)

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

    # Backward compatibility
    if "product_names" not in result:

        if result["product_name"]:
            result["product_names"] = [result["product_name"]]
        else:
            result["product_names"] = []

    if not isinstance(result["product_names"], list):

        raise ValueError(
            "product_names must be a JSON list."
        )

    return result


# -----------------------------------------
# HELPER: PARSE GUARDRAIL OUTPUT
# -----------------------------------------

def parse_guardrail_output(raw_output):

    result = parse_json_output(raw_output)

    required_fields = [
        "decision",
        "reason",
        "response"
    ]

    for field in required_fields:

        if field not in result:

            raise ValueError(
                f"Missing field in guardrail output: {field}"
            )

    decision = result["decision"]

    if decision not in ["ALLOW", "CLARIFY", "REJECT"]:

        raise ValueError(
            f"Invalid guardrail decision: {decision}"
        )

    if decision in ["CLARIFY", "REJECT"]:

        if not result["response"]:

            raise ValueError(
                "Guardrail must provide a response for "
                "CLARIFY or REJECT decisions."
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
# HELPER: RUN QUERY GUARDRAIL
# -----------------------------------------

async def run_query_guardrail(
    standalone_query,
    product_names,
    topic
):

    # Use an isolated session for the guardrail.
    # This prevents its internal evaluation messages
    # from interfering with query rewriter history.

    session = await guardrail_session_service.create_session(
        app_name=GUARDRAIL_APP_NAME,
        user_id=USER_ID
    )

    guardrail_input = {
        "standalone_query": standalone_query,
        "product_names": product_names,
        "topic": topic
    }

    message = types.Content(
        role="user",
        parts=[
            types.Part.from_text(
                text=json.dumps(
                    guardrail_input,
                    ensure_ascii=False
                )
            )
        ]
    )

    raw_output = None

    async for event in guardrail_runner.run_async(
        user_id=USER_ID,
        session_id=session.id,
        new_message=message
    ):

        if event.is_final_response():
            raw_output = extract_text(event)

    if not raw_output:

        raise ValueError(
            "Guardrail did not return a decision."
        )

    return parse_guardrail_output(raw_output)


# -----------------------------------------
# PROCESS ONE USER QUESTION
# -----------------------------------------

async def ask_agent(session_id, question):

    # -------------------------------------
    # STEP 1: QUERY REWRITING
    # -------------------------------------

    print(
        "\n[1/4] ADK is understanding your question "
        "and identifying the relevant products...\n"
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

    # Handle rewriter clarification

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

    # Extract rewritten query and products

    standalone_query = rewrite["standalone_query"]

    product_names = rewrite["product_names"]

    product_name = rewrite["product_name"]

    if not standalone_query:

        print(
            "The query rewriter did not produce "
            "a standalone query."
        )
        return

    # Normalize product list

    product_names = list(dict.fromkeys(product_names))

    if len(product_names) == 1:
        product_name = product_names[0]

    elif len(product_names) > 1:
        product_name = None

    else:
        product_name = None

    print("Rewritten query:", standalone_query)

    print(
        "Detected products:",
        ", ".join(product_names) if product_names
        else "Not specified"
    )

    print(
        "Detected topic:",
        rewrite["topic"] or "Not specified"
    )

    # -------------------------------------
    # STEP 2: QUERY GUARDRAIL
    # -------------------------------------

    print(
        "\n[2/4] Checking query relevance and scope...\n"
    )

    guardrail_result = await run_query_guardrail(
        standalone_query=standalone_query,
        product_names=product_names,
        topic=rewrite["topic"]
    )

    decision = guardrail_result["decision"]

    print("Guardrail decision:", decision)

    print("Reason:", guardrail_result["reason"])

    # Stop if clarification or rejection is needed

    if decision in ["CLARIFY", "REJECT"]:

        guardrail_response = guardrail_result["response"]

        print("\nPHILIPS ASSISTANT:")
        print(guardrail_response)

        await save_session_message(
            session_id,
            root_agent.name,
            guardrail_response,
            "model"
        )

        print("\n" + "-" * 60)

        return

    # -------------------------------------
    # STEP 3: RAG RETRIEVAL + GENERATION
    # -------------------------------------

    print(
        "\n[3/4] Retrieving manual content "
        "and generating answer...\n"
    )

    result = generate_manual_answer(
        question=standalone_query,
        product_name=product_name,
        product_names=product_names or None
    )

    answer = result["answer"]

    verification = result["citation_verification"]

    print("\nRAW RAG ANSWER:")
    print(answer)

    print("\nCITATION VERIFICATION:")

    print(
        f"Total: {verification['total_citations']} | "
        f"Verified: {len(verification['verified_citations'])} | "
        f"Unverified: {len(verification['unverified_citations'])}"
    )

    # -------------------------------------
    # STEP 4: RESPONSE STRUCTURING
    # -------------------------------------

    print(
        "\n[4/4] Structuring the generated answer...\n"
    )

    structured_answer = await structure_response(answer)

    print("\nPHILIPS ASSISTANT:")
    print(structured_answer)

    # -------------------------------------
    # SAVE FINAL ANSWER IN ADK SESSION
    # -------------------------------------

    await save_session_message(
        session_id,
        root_agent.name,
        structured_answer,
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
