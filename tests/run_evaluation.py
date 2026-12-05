
import sys
import time
import json
from pathlib import Path
from datetime import datetime

# Add project src directory to Python path
BASE_DIR = Path(__file__).resolve().parent.parent
SRC_DIR = BASE_DIR / "src"

sys.path.insert(0, str(SRC_DIR))

from manual_rag import generate_manual_answer
from evaluation_dataset import EVALUATION_DATASET


def run_evaluation():

    total = len(EVALUATION_DATASET)
    passed = 0
    failed = 0
    results = []

    print("\nPHILIPS MANUAL RAG EVALUATION")
    print("=" * 65)

    for index, test_case in enumerate(EVALUATION_DATASET, start=1):

        question = test_case["question"]
        product_name = test_case["product_name"]
        expected_product = test_case["expected_product"]
        should_answer = test_case["should_answer"]

        print(f"\nTest {index}/{total}")
        print("-" * 65)
        print("Question:", question)

        try:

            start_time = time.perf_counter()

            result = generate_manual_answer(
                question,
                product_name=product_name
            )

            latency_seconds = round(
                time.perf_counter() - start_time, 3
            )

            chunks = result["retrieved_chunks"]
            citations = result["citation_verification"]

            # Retrieval check
            retrieval_success = len(chunks) > 0

            # Product filtering check
            if expected_product:
                product_match = all(
                    chunk["product_name"] == expected_product
                    for chunk in chunks
                )
            else:
                product_match = True

            # Answerability check
            if should_answer:
                answerability_success = retrieval_success
            else:
                answerability_success = not retrieval_success

            # Citation check
            if should_answer and retrieval_success:
                citation_success = citations["all_citations_valid"]
            else:
                citation_success = True

            # Overall test status
            test_passed = (
                answerability_success
                and product_match
                and citation_success
            )

            if test_passed:
                passed += 1
                status = "PASS"
            else:
                failed += 1
                status = "FAIL"

            model_used = result["model_used"]

            print("Status:", status)
            print("Retrieved chunks:", len(chunks))
            print("Product match:", product_match)
            print("Answerability:", answerability_success)
            print("Citation validity:", citation_success)
            print("Response latency:", latency_seconds, "seconds")
            print("Model used:", model_used)

            results.append({
                "question": question,
                "status": status,
                "retrieved_chunks": len(chunks),
                "product_match": product_match,
                "answerability": answerability_success,
                "citation_validity": citation_success,
                "latency_seconds": latency_seconds,
                "model_used": model_used
            })

        except Exception as error:

            failed += 1

            print("Status: ERROR")
            print("Error:", error)

            results.append({
                "question": question,
                "status": "ERROR",
                "error": str(error),
                "latency_seconds": None
            })

    # Calculate summary metrics
    accuracy = round(
        (passed / total) * 100, 2
    ) if total else 0

    latencies = [
        item["latency_seconds"]
        for item in results
        if item.get("latency_seconds") is not None
    ]

    average_latency = (
        round(sum(latencies) / len(latencies), 3)
        if latencies else None
    )

    # Build evaluation report
    report = {
        "project": "Philips Healthcare Manual RAG",
        "evaluation_timestamp": datetime.now().astimezone().isoformat(),
        "summary": {
            "total_tests": total,
            "passed": passed,
            "failed": failed,
            "pass_rate_percent": accuracy,
            "average_latency_seconds": average_latency
        },
        "test_results": results
    }

    # Create reports directory if it doesn't exist
    reports_dir = BASE_DIR / "reports"
    reports_dir.mkdir(exist_ok=True)

    # Generate timestamped filename
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    report_path = reports_dir / f"evaluation_{timestamp}.json"

    # Save JSON report
    with open(report_path, "w", encoding="utf-8") as file:
        json.dump(report, file, indent=4, ensure_ascii=False)

    # Print final summary
    print("\n" + "=" * 65)
    print("EVALUATION SUMMARY")
    print("=" * 65)

    print("Total test cases:", total)
    print("Passed:", passed)
    print("Failed:", failed)
    print("Overall test pass rate:", accuracy, "%")
    print("Average response latency:", average_latency, "seconds")
    print("JSON report saved to:", report_path)


if __name__ == "__main__":
    run_evaluation()
