
import argparse
from pathlib import Path

from incident_assistant.evaluation.dual_evaluation_store import (
    load_dual_evaluation,
)
from incident_assistant.evaluation.compare_dual_evaluations import (
    compare_dual_evaluations,
)


def format_percentage(value: float) -> str:
    """0-1 aralığındaki oranı yüzde olarak biçimlendirir."""
    return f"{value * 100:.2f}%"


def format_rate(value: float | None) -> str:
    """Tanımsız oranları N/A olarak gösterir."""
    if value is None:
        return "N/A"
    return format_percentage(value)


def format_delta(value: float | None) -> str:
    """İki oran arasındaki farkı yüzde puanıyla gösterir."""
    if value is None:
        return "N/A"
    return f"{value * 100:+.2f} pp"


def load_comparison(
    output_dir: Path | None = None,
):
    """Kaydedilmiş iki değerlendirmeyi karşılaştırır."""

    single = load_dual_evaluation(
        "single_agent",
        output_dir,
    )
    multi = load_dual_evaluation(
        "multi_agent",
        output_dir,
    )

    return compare_dual_evaluations(single, multi)


def print_comparison(comparison) -> None:
    """İki mimarinin metriklerini terminalde gösterir."""

    single = comparison.single
    multi = comparison.multi

    print("=== DUAL VERIFICATION BENCHMARK ===")
    print("Delta = Multi-Agent - Single-Agent")

    print("\n=== ARCHITECTURE METRICS ===")

    rows = [
        (
            "Original findings",
            single.original_findings,
            multi.original_findings,
        ),
        (
            "Atomic claims",
            single.atomic_claims,
            multi.atomic_claims,
        ),
        (
            "Initially failed",
            single.initially_failed,
            multi.initially_failed,
        ),
        (
            "Repaired atoms",
            single.repaired_atoms,
            multi.repaired_atoms,
        ),
        (
            "Semantic passed",
            single.semantic_passed,
            multi.semantic_passed,
        ),
        (
            "Initial failure rate",
            format_percentage(single.initial_failure_rate),
            format_percentage(multi.initial_failure_rate),
        ),
        (
            "Repair rate",
            format_rate(single.repair_rate),
            format_rate(multi.repair_rate),
        ),
        (
            "Decomposition tokens",
            single.decomposition_tokens,
            multi.decomposition_tokens,
        ),
        (
            "Evidence tokens",
            single.evidence_tokens,
            multi.evidence_tokens,
        ),
        (
            "Semantic tokens",
            single.semantic_tokens,
            multi.semantic_tokens,
        ),
        (
            "Total tokens",
            single.total_tokens,
            multi.total_tokens,
        ),
    ]

    print(
        f"{'Metric':<26}"
        f"{'Single-Agent':>16}"
        f"{'Multi-Agent':>16}"
    )
    print("-" * 58)

    for name, single_value, multi_value in rows:
        print(
            f"{name:<26}"
            f"{str(single_value):>16}"
            f"{str(multi_value):>16}"
        )

    print("\n=== ARCHITECTURE DELTAS ===")
    print(
        "Atomic claim delta:",
        f"{comparison.atomic_claim_delta:+d}",
    )
    print(
        "Initial failure rate delta:",
        format_delta(
            comparison.initial_failure_rate_delta
        ),
    )
    print(
        "Repair rate delta:",
        format_delta(comparison.repair_rate_delta),
    )
    print(
        "Total token delta:",
        f"{comparison.total_token_delta:+d}",
    )

    print("\n=== INTERPRETATION NOTES ===")
    print(
        "N/A = repair rate is undefined because "
        "no initial failures occurred."
    )
    print(
        "A positive delta does not necessarily "
        "indicate better quality."
    )
    print(
        "Token totals cover the dual-verification "
        "pipeline, not original agent generation."
    )
    print(
        "All compared snapshots represent successful "
        "dual-verification runs."
    )
    print(
        "One run per architecture is not sufficient "
        "to establish overall superiority."
    )


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description="Compare saved dual-verification evaluations"
    )

    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Directory containing dual evaluation JSON files",
    )

    args = parser.parse_args(argv)

    try:
        comparison = load_comparison(args.output_dir)

    except FileNotFoundError as exc:
        print("=== DUAL VERIFICATION BENCHMARK ===")
        print("Evaluation file not found:", exc.filename)
        print(
            "Run dual verification for both architectures "
            "to generate the required JSON snapshots."
        )
        return 1

    print_comparison(comparison)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
