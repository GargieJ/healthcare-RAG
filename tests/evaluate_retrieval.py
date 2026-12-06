
import sys
import json
from pathlib import Path
from datetime import datetime

BASE_DIR = Path(__file__).resolve().parent.parent
SRC_DIR = BASE_DIR / "src"

sys.path.insert(0, str(SRC_DIR))

from manual_search import search_manuals
from retrieval_dataset import RETRIEVAL_DATASET


def evaluate_retrieval():

    results = []

    print("\nPHILIPS RAG RETRIEVAL EVALUATION")
    print("=" * 65)

    for index, test_case in enumerate(RETRIEVAL_DATASET, start=1):

        question = test_case["question"]
        product_name = test_case["product_name"]
        relevant_sources = set(test_case["relevant_sources"])

        print(f"\nTest {index}/{len(RETRIEVAL_DATASET)}")
        print("Question:", question)

        try:
            retrieved_chunks = search_manuals(
                query=question,
                top_k=5,
                product_name=product_name
            )

            retrieved_sources = [
                chunk["source_file"]
                for chunk in retrieved_chunks
            ]

            # Evaluate using unique source files
            unique_retrieved_sources = set(retrieved_sources)

            relevant_retrieved = (
                unique_retrieved_sources & relevant_sources
            )

            source_precision = (
                len(relevant_retrieved) / len(unique_retrieved_sources)
                if unique_retrieved_sources else 0
            )

            source_recall = (
                len(relevant_retrieved) / len(relevant_sources)
                if relevant_sources else 0
            )

            # Product filtering check
            product_match = (
                bool(retrieved_chunks)
                and all(
                    chunk["product_name"] == product_name
                    for chunk in retrieved_chunks
                )
            )

            print("Retrieved chunks:", len(retrieved_chunks))
            print("Retrieved sources:", retrieved_sources)
            print("Source Precision@5:", round(source_precision, 3))
            print("Source Recall@5:", round(source_recall, 3))
            print("Product match:", product_match)

            results.append({
                "question": question,
                "product_name": product_name,
                "retrieved_chunks": len(retrieved_chunks),
                "retrieved_sources": retrieved_sources,
                "unique_retrieved_sources": sorted(
                    unique_retrieved_sources
                ),
                "source_precision_at_5": round(source_precision, 3),
                "source_recall_at_5": round(source_recall, 3),
                "product_match": product_match
            })

        except Exception as error:

            print("Evaluation error:", error)

            results.append({
                "question": question,
                "error": str(error)
            })

    # Calculate average source-level metrics
    successful_results = [
        result for result in results
        if "source_precision_at_5" in result
    ]

    if successful_results:

        average_source_precision = round(
            sum(
                r["source_precision_at_5"]
                for r in successful_results
            ) / len(successful_results), 3
        )

        average_source_recall = round(
            sum(
                r["source_recall_at_5"]
                for r in successful_results
            ) / len(successful_results), 3
        )

    else:
        average_source_precision = 0
        average_source_recall = 0

    report = {
        "evaluation_timestamp": datetime.now().astimezone().isoformat(),
        "evaluation_type": "source_level_retrieval",
        "total_questions": len(RETRIEVAL_DATASET),
        "successful_evaluations": len(successful_results),
        "average_source_precision_at_5": average_source_precision,
        "average_source_recall_at_5": average_source_recall,
        "results": results
    }

    reports_dir = BASE_DIR / "reports"
    reports_dir.mkdir(exist_ok=True)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    report_path = reports_dir / (
        f"retrieval_evaluation_{timestamp}.json"
    )

    with open(report_path, "w", encoding="utf-8") as file:
        json.dump(report, file, indent=4)

    print("\n" + "=" * 65)
    print("RETRIEVAL EVALUATION SUMMARY")
    print("=" * 65)

    print("Questions:", len(RETRIEVAL_DATASET))
    print("Average Source Precision@5:", average_source_precision)
    print("Average Source Recall@5:", average_source_recall)
    print("Report saved:", report_path)


if __name__ == "__main__":
    evaluate_retrieval()
