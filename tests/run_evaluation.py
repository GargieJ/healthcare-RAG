
import sys
import time
import json
from pathlib import Path
from datetime import datetime

BASE_DIR = Path(__file__).resolve().parent.parent
SRC_DIR = BASE_DIR / "src"
TEST_DIR = BASE_DIR / "tests"

sys.path.insert(0, str(SRC_DIR))
sys.path.insert(0, str(TEST_DIR))

from manual_rag import generate_manual_answer
from manual_search import search_manuals
from faithfulness_evaluator import evaluate_faithfulness
from evaluation_dataset import EVALUATION_DATASET
from retrieval_dataset import RETRIEVAL_DATASET


def evaluate_retrieval():

    results = []

    for test_case in RETRIEVAL_DATASET:

        question = test_case["question"]
        product_name = test_case["product_name"]
        relevant_sources = set(test_case["relevant_sources"])

        try:
            chunks = search_manuals(
                query=question,
                top_k=5,
                product_name=product_name
            )

            retrieved_sources = {
                chunk["source_file"] for chunk in chunks
            }

            relevant_retrieved = retrieved_sources & relevant_sources

            source_precision = (
                len(relevant_retrieved) / len(retrieved_sources)
                if retrieved_sources else 0
            )

            source_recall = (
                len(relevant_retrieved) / len(relevant_sources)
                if relevant_sources else 0
            )

            product_match = (
                bool(chunks)
                and all(
                    chunk["product_name"] == product_name
                    for chunk in chunks
                )
            )

            results.append({
                "question": question,
                "product_name": product_name,
                "retrieved_chunks": len(chunks),
                "retrieved_sources": sorted(retrieved_sources),
                "source_precision_at_5": round(source_precision, 3),
                "source_recall_at_5": round(source_recall, 3),
                "product_match": product_match
            })

        except Exception as error:
            results.append({
                "question": question,
                "error": str(error)
            })

    successful = [
        result for result in results
        if "source_precision_at_5" in result
    ]

    average_precision = (
        round(
            sum(r["source_precision_at_5"] for r in successful)
            / len(successful), 3
        ) if successful else 0
    )

    average_recall = (
        round(
            sum(r["source_recall_at_5"] for r in successful)
            / len(successful), 3
        ) if successful else 0
    )

    return {
        "evaluation_type": "source_level_retrieval",
        "total_tests": len(RETRIEVAL_DATASET),
        "successful_tests": len(successful),
        "average_source_precision_at_5": average_precision,
        "average_source_recall_at_5": average_recall,
        "test_results": results
    }


def run_evaluation():

    total = len(EVALUATION_DATASET)
    passed = 0
    failed = 0
    results = []

    faithfulness_scores = []
    faithfulness_passed = 0
    faithfulness_failed = 0
    faithfulness_errors = 0

    print("\nPHILIPS MANUAL RAG EVALUATION")
    print("=" * 65)

    # 1. Answer generation, citations and faithfulness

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
            answer = result["answer"]

            retrieval_success = len(chunks) > 0

            if expected_product:
                product_match = (
                    bool(chunks)
                    and all(
                        chunk["product_name"] == expected_product
                        for chunk in chunks
                    )
                )
            else:
                product_match = True

            answerability_success = (
                retrieval_success if should_answer
                else not retrieval_success
            )

            citation_success = (
                citations["all_citations_valid"]
                if should_answer and retrieval_success
                else True
            )

            # Faithfulness evaluation
            faithfulness_result = None
            faithfulness_success = True

            if should_answer and retrieval_success:

                print("\nEvaluating answer faithfulness...")

                faithfulness_result = evaluate_faithfulness(
                    question=question,
                    answer=answer,
                    retrieved_chunks=chunks
                )

                faithfulness_success = (
                    faithfulness_result["faithfulness_pass"]
                )

                score = faithfulness_result["faithfulness_score"]

                if score is not None:
                    faithfulness_scores.append(score)

                if faithfulness_success:
                    faithfulness_passed += 1
                elif faithfulness_result.get("error"):
                    faithfulness_errors += 1
                else:
                    faithfulness_failed += 1

                print("Faithfulness score:", score)
                print("Supported claims:",
                      len(faithfulness_result["supported_claims"]))
                print("Unsupported claims:",
                      len(faithfulness_result["unsupported_claims"]))
                print("Faithfulness:", faithfulness_success)

            # Overall test result
            test_passed = (
                answerability_success
                and product_match
                and citation_success
                and faithfulness_success
            )

            if test_passed:
                passed += 1
                status = "PASS"
            else:
                failed += 1
                status = "FAIL"

            print("\nStatus:", status)
            print("Retrieved chunks:", len(chunks))
            print("Product match:", product_match)
            print("Answerability:", answerability_success)
            print("Citation validity:", citation_success)
            print("Response latency:", latency_seconds, "seconds")
            print("Model used:", result["model_used"])

            results.append({
                "question": question,
                "status": status,
                "answer": answer,
                "retrieved_chunks": len(chunks),

                # Save context for future evaluation without
                # regenerating the answer or re-embedding documents.
                "retrieved_context": [
                    {
                        "source_file": chunk["source_file"],
                        "page_number": chunk["page_number"],
                        "text": chunk["text"]
                    }
                    for chunk in chunks
                ],

                "product_match": product_match,
                "answerability": answerability_success,
                "citation_validity": citation_success,
                "citation_verification": citations,
                "faithfulness_evaluation": faithfulness_result,
                "latency_seconds": latency_seconds,
                "model_used": result["model_used"]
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

    # 2. Source-level retrieval evaluation

    print("\n" + "=" * 65)
    print("RUNNING SOURCE-LEVEL RETRIEVAL EVALUATION")
    print("=" * 65)

    retrieval_report = evaluate_retrieval()

    print(
        "Average Source Precision@5:",
        retrieval_report["average_source_precision_at_5"]
    )

    print(
        "Average Source Recall@5:",
        retrieval_report["average_source_recall_at_5"]
    )

    # 3. Summaries

    accuracy = round((passed / total) * 100, 2) if total else 0

    latencies = [
        item["latency_seconds"]
        for item in results
        if item.get("latency_seconds") is not None
    ]

    average_latency = (
        round(sum(latencies) / len(latencies), 3)
        if latencies else None
    )

    average_faithfulness = (
        round(
            sum(faithfulness_scores) / len(faithfulness_scores), 4
        )
        if faithfulness_scores else None
    )

    faithfulness_summary = {
        "evaluated_answers": (
            faithfulness_passed
            + faithfulness_failed
            + faithfulness_errors
        ),
        "passed": faithfulness_passed,
        "failed": faithfulness_failed,
        "evaluation_errors": faithfulness_errors,
        "average_faithfulness_score": average_faithfulness
    }

    # 4. Consolidated JSON report

    report = {
        "project": "Philips Healthcare Manual RAG",
        "evaluation_timestamp": datetime.now().astimezone().isoformat(),

        "answer_evaluation": {
            "total_tests": total,
            "passed": passed,
            "failed": failed,
            "pass_rate_percent": accuracy,
            "average_latency_seconds": average_latency,
            "test_results": results
        },

        "faithfulness_summary": faithfulness_summary,
        "retrieval_evaluation": retrieval_report
    }

    reports_dir = BASE_DIR / "reports"
    reports_dir.mkdir(exist_ok=True)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    report_path = reports_dir / f"complete_evaluation_{timestamp}.json"

    with open(report_path, "w", encoding="utf-8") as file:
        json.dump(report, file, indent=4, ensure_ascii=False)

    # 5. Final summary

    print("\n" + "=" * 65)
    print("COMPLETE RAG EVALUATION SUMMARY")
    print("=" * 65)

    print("\nANSWER EVALUATION")
    print("Total tests:", total)
    print("Passed:", passed)
    print("Failed:", failed)
    print("Pass rate:", accuracy, "%")
    print("Average latency:", average_latency, "seconds")

    print("\nFAITHFULNESS EVALUATION")
    print("Evaluated answers:", faithfulness_summary["evaluated_answers"])
    print("Passed:", faithfulness_passed)
    print("Failed:", faithfulness_failed)
    print("Evaluation errors:", faithfulness_errors)
    print("Average faithfulness:", average_faithfulness)

    print("\nRETRIEVAL EVALUATION")
    print("Total tests:", retrieval_report["total_tests"])
    print(
        "Average source precision@5:",
        retrieval_report["average_source_precision_at_5"]
    )
    print(
        "Average source recall@5:",
        retrieval_report["average_source_recall_at_5"]
    )

    print("\nComplete JSON report:", report_path)


if __name__ == "__main__":
    run_evaluation()
