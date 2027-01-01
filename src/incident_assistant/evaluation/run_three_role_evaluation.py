
import argparse
from pathlib import Path

from openai import OpenAI

from incident_assistant.evaluation.three_role_end_to_end_pipeline import (
    execute_and_save_three_role_evaluation,
)


DEFAULT_OUTPUT_DIR = Path("evals/results")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Run the Three-Role incident verification "
            "pipeline and save a successful evaluation."
        )
    )

    parser.add_argument(
        "--architecture",
        required=True,
        choices=("single_agent", "multi_agent"),
    )

    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
    )

    args = parser.parse_args(argv)

    target = args.output_dir / (
        f"{args.architecture}_three_role_evaluation.json"
    )

    print("=== THREE-ROLE INCIDENT EVALUATION ===")
    print("Architecture:", args.architecture)
    print("Output:", target)

    # Mevcut başarılı çalışma dosyasını koru.
    # Bu kontrol normal yerel çalışma için koruma
    # sağlar; eşzamanlı proseslere karşı atomik
    # bir kilitleme mekanizması değildir.
    if target.exists():
        print(
            "\nEvaluation not started: "
            "a snapshot already exists."
        )
        print("Existing file:", target)
        print(
            "Previous results will not be overwritten."
        )
        return 1

    try:
        client = OpenAI()

        result, saved_path = (
            execute_and_save_three_role_evaluation(
                client,
                args.architecture,
                output_dir=args.output_dir,
            )
        )

    except Exception as error:
        # CLI sınırında hata mesajını gösteriyoruz.
        # Başarı durumu veya dosya yolu uydurmuyoruz.
        print("\n=== EVALUATION FAILED ===")
        print("Error type:", type(error).__name__)
        print("Reason:", error)
        print(
            "No successful evaluation was produced "
            "by this run."
        )
        return 1

    print("\n=== VERIFICATION SUMMARY ===")
    print("Architecture:", result.architecture)
    print("Original findings:", len(result.parents))
    print("Atomic claims:", len(result.atoms))

    print(
        "Factual:",
        result.semantic_result.execution.preflight
        .factual_atoms.__len__(),
    )
    print(
        "Epistemic:",
        result.semantic_result.execution.preflight
        .epistemic_atoms.__len__(),
    )
    print(
        "Evidence absence:",
        result.semantic_result.execution.preflight
        .absence_atoms.__len__(),
    )

    print("Verified atoms:", result.total_verified)

    print("\n=== TOKEN ACCOUNTING ===")
    print("Decomposition:", result.decomposition_tokens)
    print("Classification:", result.classification_tokens)
    print(
        "Epistemic verification:",
        result.semantic_result.runners.metrics
        .epistemic_tokens,
    )
    print(
        "Semantic verification:",
        result.semantic_result.semantic_tokens,
    )
    print(
        "Known token subtotal:",
        result.known_tokens,
    )
    print(
        "Factual verification tokens: not yet accounted"
    )
    print(
        "Complete pipeline total: not yet available"
    )

    print("\n=== PERSISTENT EVALUATION ===")
    print("Status:", result.status)
    print("Evaluation saved:", saved_path)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
