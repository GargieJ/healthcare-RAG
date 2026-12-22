
import asyncio

from src.pipeline import PhilipsRAGPipeline


async def main():

    pipeline = PhilipsRAGPipeline()

    session_id = await pipeline.create_session()

    question = (
        "How do I clean the DreamWear Full Face Mask?"
    )

    result = await pipeline.ask(
        session_id=session_id,
        question=question
    )

    print("\nSTATUS:", result["status"])

    print("\nANSWER:")
    print(result["answer"])

    if result.get("retrieval"):

        print("\nRETRIEVAL ATTEMPTS:")
        print(result["retrieval"]["attempts"])

        for attempt in result["retrieval"]["retrieval_history"]:

            print(
                f"\nAttempt {attempt['attempt']}: "
                f"{attempt['query']}"
            )

            print(
                "Relevant:",
                attempt["evaluation"]["is_relevant"]
            )

            print(
                "Reason:",
                attempt["evaluation"]["reason"]
            )

            print(
                "Approved indices:",
                attempt["evaluation"]["relevant_chunk_indices"]
            )


if __name__ == "__main__":
    asyncio.run(main())
