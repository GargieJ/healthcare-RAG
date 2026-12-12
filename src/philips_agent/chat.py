
import os
from pathlib import Path

from dotenv import load_dotenv

from google.adk.runners import Runner
from google.adk.sessions import InMemorySessionService
from google.genai import types

from src.philips_agent.structuring_agent import response_agent


# Load project environment variables
BASE_DIR = Path(__file__).resolve().parents[2]
load_dotenv(BASE_DIR / ".env")

if not os.getenv("GOOGLE_API_KEY"):
    raise EnvironmentError(
        "GOOGLE_API_KEY was not found in the project .env file."
    )


APP_NAME = "philips_response_structuring"
USER_ID = "response_structurer"

session_service = InMemorySessionService()

runner = Runner(
    agent=response_agent,
    app_name=APP_NAME,
    session_service=session_service
)


async def structure_response(rag_answer: str) -> str:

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

    if not structured_answer:
        raise RuntimeError(
            "Response Structuring Agent returned an empty response."
        )

    return structured_answer
