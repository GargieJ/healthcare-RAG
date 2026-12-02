
import sys
from pathlib import Path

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

    for index, test_case in enumerate(
        EVALUATION_DATASET,
        start=1
    ):

        question = test_case["question"]
        product_name = test_case["product_name"]
        expected_product = test_case["expected_product"]
        should_answer = test_case["should_answer"]

        print(f"\nTest {index}/{total}")
        print("-" * 65)
        print("Question:", question)

        try:

            result = generate_manual_answer(
                question,
                product_name=product_name
            )

            chunks = result["retrieved_chunks"]
            answer = result["answer"]
            citations = result["citation_verification"]

            # Check whether retrieval returned results
            retrieval_success = len(chunks) > 0

            # Check product filtering
            if expected_product:

                product_match = all(
                    chunk["product_name"] == expected_product
                    for chunk in chunks
                )

            else:
                product_match = True

            # Check expected answerability
            if should_answer:

                answerability_success = retrieval_success

            else:

                answerability_success = not retrieval_success

            # Check citations for answerable questions
            if should_answer and retrieval_success:

                citation_success = (
                    citations["all_citations_valid"]
                )

            else:
                citation_success = True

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

            print("Status:", status)
            print("Retrieved chunks:", len(chunks))
            print("Product match:", product_match)
            print("Answerability:", answerability_success)
            print("Citation validity:", citation_success)
            print("Model used:", result["model_used"])

            results.append({
                "question": question,
                "status": status,
                "retrieved_chunks": len(chunks),
                "product_match": product_match,
                "answerability": answerability_success,
                "citation_validity": citation_success
            })

        except Exception as error:

            failed += 1

            print("Status: ERROR")
            print("Error:", error)

            results.append({
                "question": question,
                "status": "ERROR",
                "error": str(error)
            })

    # Final evaluation summary

    print("\n" + "=" * 65)
    print("EVALUATION SUMMARY")
    print("=" * 65)

    print("Total test cases:", total)
    print("Passed:", passed)
    print("Failed:", failed)

    accuracy = (passed / total) * 100 if total else 0

    print(f"Overall test pass rate: {accuracy:.2f}%")

    print("\nIndividual Results:")

    for index, result in enumerate(results, start=1):

        print(
            f"{index}. {result['status']} - "
            f"{result['question']}"
        )


if __name__ == "__main__":
    run_evaluation()
