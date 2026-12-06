
import sys
import json
from pathlib import Path
from datetime import datetime

BASE_DIR = Path(__file__).resolve().parent.parent
SRC_DIR = BASE_DIR / "src"

sys.path.insert(0, str(SRC_DIR))

from manual_rag import generate_manual_answer
from faithfulness_evaluator import evaluate_faithfulness


# Use one known answerable question for the initial test.
TEST_QUESTION = (
    "How should I clean the DreamWear Full Face Mask?"
)

PRODUCT_NAME = "DreamWear Full Face Mask"


def run_faithfulness_test():

    print("\nRAG FAITHFULNESS EVALUATION")
    print("=" * 60)

    # Generate one answer and retrieve its supporting context.
    result = generate_manual_answer(
        TEST_QUESTION,
        product_name=PRODUCT_NAME
    )

    print("\nGenerated answer:")
    print(result["answer"])

    if not result["retrieved_chunks"]:
        print("\nNo context retrieved. Cannot evaluate faithfulness.")
        return

    # Evaluate answer against the retrieved context.
    evaluation = evaluate_faithfulness(
        question=result["question"],
        answer=result["answer"],
        retrieved_chunks=result["retrieved_chunks"]
    )

    print("\nFAITHFULNESS RESULTS")
    print("=" * 60)

    print("Score:", evaluation["faithfulness_score"])
    print("Total claims:", evaluation["total_claims"])
    print("Supported claims:", len(evaluation["supported_claims"]))
    print("Unsupported claims:", len(evaluation["unsupported_claims"]))
    print("Faithfulness pass:", evaluation["faithfulness_pass"])

    if evaluation["error"]:
        print("Evaluation error:", evaluation["error"])

    report = {
        "project": "Philips Healthcare Manual RAG",
        "evaluation_timestamp": datetime.now().astimezone().isoformat(),
        "question": TEST_QUESTION,
        "product_name": PRODUCT_NAME,
        "answer": result["answer"],
        "model_used": result["model_used"],
        "citation_verification": result["citation_verification"],
        "faithfulness_evaluation": evaluation
    }

    reports_dir = BASE_DIR / "reports"
    reports_dir.mkdir(exist_ok=True)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    report_path = (
        reports_dir /
        f"faithfulness_evaluation_{timestamp}.json"
    )

    with open(report_path, "w", encoding="utf-8") as file:
        json.dump(report, file, indent=4, ensure_ascii=False)

    print("\nReport saved:", report_path)


if __name__ == "__main__":
    run_faithfulness_test()
