
import argparse
from pathlib import Path

from incident_assistant.evaluation.compare_role_aware_evaluations import (
    RoleAwareComparison,
    load_role_aware_comparison,
)


def format_repair_rate(rate: float | None) -> str:
    """Factual atomların kaynak onarımı oranını gösterir."""

    if rate is None:
        return "N/A"

    return f"{rate * 100:.1f}%"


def format_token_change(
    percentage: float | None,
) -> str:
    """Single-Agent bazına göre token değişimini gösterir."""

    if percentage is None:
        return "N/A"

    return f"{percentage:+.1f}%"


def print_role_aware_comparison(
    result: RoleAwareComparison,
) -> None:
    """İki doğrulanmış mimarinin karşılaştırmasını yazdırır."""

    single = result.single
    multi = result.multi

    print("\n=== ROLE-AWARE BENCHMARK ===")
    print("Model:", single.model)
    print("Schema version:", single.schema_version)

    print("\n=== VERIFICATION STATUS ===")
    print("Single-Agent:", single.status)
    print("Multi-Agent:", multi.status)

    print("\n=== ATOMIC CLAIM METRICS ===")

    print(
        f"{'Metric':<24}"
        f"{'Single-Agent':>16}"
        f"{'Multi-Agent':>16}"
        f"{'Delta':>12}"
    )

    print("-" * 68)

    metrics = [
        (
            "Original findings",
            single.original_findings,
            multi.original_findings,
            multi.original_findings - single.original_findings,
        ),
        (
            "Atomic claims",
            single.atomic_claims,
            multi.atomic_claims,
            result.atomic_claim_delta,
        ),
        (
            "Factual atoms",
            single.factual_count,
            multi.factual_count,
            result.factual_delta,
        ),
        (
            "Epistemic atoms",
            single.epistemic_count,
            multi.epistemic_count,
            result.epistemic_delta,
        ),
        (
            "Repaired atoms",
            single.repaired_atoms,
            multi.repaired_atoms,
            result.repair_delta,
        ),
    ]

    for name, single_value, multi_value, delta in metrics:
        print(
            f"{name:<24}"
            f"{single_value:>16}"
            f"{multi_value:>16}"
            f"{delta:>+12}"
        )

    print("\n=== TOKEN METRICS ===")

    token_metrics = [
        (
            "Decomposition",
            single.decomposition_tokens,
            multi.decomposition_tokens,
        ),
        (
            "Role classification",
            single.classification_tokens,
            multi.classification_tokens,
        ),
        (
            "Factual verification",
            single.factual_verification_tokens,
            multi.factual_verification_tokens,
        ),
        (
            "Epistemic verification",
            single.epistemic_tokens,
            multi.epistemic_tokens,
        ),
        (
            "Semantic verification",
            single.semantic_tokens,
            multi.semantic_tokens,
        ),
        (
            "Total",
            single.total_tokens,
            multi.total_tokens,
        ),
    ]

    for name, single_value, multi_value in token_metrics:
        delta = multi_value - single_value

        print(
            f"{name:<24}"
            f"{single_value:>16}"
            f"{multi_value:>16}"
            f"{delta:>+12}"
        )

    print("\n=== NORMALIZED METRICS ===")

    print(
        "Single tokens/atom:",
        f"{result.single_tokens_per_atom:.2f}",
    )
    print(
        "Multi tokens/atom:",
        f"{result.multi_tokens_per_atom:.2f}",
    )

    print(
        "Single repair frequency:",
        format_repair_rate(result.single_repair_rate),
    )
    print(
        "Multi repair frequency:",
        format_repair_rate(result.multi_repair_rate),
    )

    print("\n=== TOKEN COMPARISON ===")

    print(
        "Token delta (Multi - Single):",
        result.token_delta,
    )

    print(
        "Relative token change:",
        format_token_change(result.token_change_percent),
    )

    if result.token_delta < 0:
        print(
            "Lower-token architecture in this run: Multi-Agent"
        )
    elif result.token_delta > 0:
        print(
            "Lower-token architecture in this run: Single-Agent"
        )
    else:
        print("Both architectures used equal tokens.")

    print(
        "\nNote: These metrics describe the saved runs, "
        "not statistical performance or causal superiority."
    )


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description="Compare Role-Aware evaluation snapshots"
    )

    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("evals/results"),
    )

    args = parser.parse_args(argv)

    try:
        result = load_role_aware_comparison(
            args.output_dir
        )
    except FileNotFoundError as error:
        print(
            "Missing Role-Aware evaluation snapshot:",
            error.filename or str(error),
        )
        return 1
    except (ValueError, OSError) as error:
        print(
            "Role-Aware comparison failed:",
            error,
        )
        return 1

    print_role_aware_comparison(result)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
