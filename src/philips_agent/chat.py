
import os
import logging
from pathlib import Path

from dotenv import load_dotenv

from google.adk.runners import Runner
from google.adk.sessions import InMemorySessionService
from google.genai import types

from src.philips_agent.structuring_agent import (
    response_agent_primary,
    response_agent_fallback,
)


# =====================================
# CONFIGURATION
# =====================================

logger = logging.getLogger(__name__)

BASE_DIR = Path(__file__).resolve().parents[2]
load_dotenv(BASE_DIR / ".env")

if not os.getenv("GOOGLE_API_KEY"):
    raise EnvironmentError(
        "GOOGLE_API_KEY was not found in the project .env file."
    )


APP_NAME = "philips_response_structuring"
USER_ID = "response_structurer"

session_service = InMemorySessionService()


# =====================================
# PRIMARY RUNNER
# =====================================

primary_runner = Runner(
    agent=response_agent_primary,
    app_name=APP_NAME,
    session_service=session_service
)


# =====================================
# FALLBACK RUNNER
# =====================================

fallback_runner = Runner(
    agent=response_agent_fallback,
    app_name=APP_NAME,
    session_service=session_service
)


# =====================================
# STRUCTURING EXECUTION
# =====================================

async def run_structuring_agent(runner, rag_answer: str) -> str:

    session = await session_service.create_session(
        app_name=APP_NAME,
        user_id=USER_ID
    )

    message = types.Content(
        role="user",
        parts=[
            types.Part.from_text(
                text=(
                    "Structure the following RAG-generated answer. "
                    "Preserve all information and citations.\n\n"
                    f"{rag_answer}"
                )
            )
        ]
    )

    structured_answer = None

    async for event in runner.run_async(
        user_id=USER_ID,
        session_id=session.id,
        new_message=message
    ):

        if event.is_final_response():

            if event.content and event.content.parts:

                structured_answer = "\n".join(
                    part.text
                    for part in event.content.parts
                    if part.text
                )

    if not structured_answer or not structured_answer.strip():
        raise RuntimeError(
            "Response Structuring Agent returned an empty response."
        )

    return structured_answer.strip()


# =====================================
# PRIMARY + FALLBACK MECHANISM
# =====================================

async def structure_response(rag_answer: str) -> str:

    # ---------------------------------
    # ATTEMPT 1: PRIMARY MODEL
    # ---------------------------------

    logger.info(
        "RESPONSE STRUCTURING | PRIMARY MODEL | Gemini 3.8 Flash | STARTED"
    )

    try:

        structured_answer = await run_structuring_agent(
            primary_runner,
            rag_answer
        )

        logger.info(
            "RESPONSE STRUCTURING | PRIMARY MODEL | SUCCESS"
        )

        return structured_answer

    except Exception:

        logger.exception(
            "RESPONSE STRUCTURING | PRIMARY MODEL | FAILED"
        )

    # ---------------------------------
    # ATTEMPT 2: FALLBACK MODEL
    # ---------------------------------

    logger.warning(
        "RESPONSE STRUCTURING | FALLBACK MODEL | "
        "Gemini 3.5 Flash Lite | STARTED"
    )

    try:

        structured_answer = await run_structuring_agent(
            fallback_runner,
            rag_answer
        )

        logger.info(
            "RESPONSE STRUCTURING | FALLBACK MODEL | SUCCESS"
        )

        return structured_answer

    except Exception as fallback_error:

        logger.exception(
            "RESPONSE STRUCTURING | FALLBACK MODEL | FAILED"
        )

        raise RuntimeError(
            "Both primary and fallback response structuring models failed."
        ) from fallback_error
