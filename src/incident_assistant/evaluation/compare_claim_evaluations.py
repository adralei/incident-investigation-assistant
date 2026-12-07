
from pathlib import Path

from pydantic import BaseModel, ConfigDict

from incident_assistant.evaluation.evaluation_store import (
    SavedClaimEvaluation,
    load_claim_evaluation,
)


class QualityComparison(BaseModel):
    """İki agent'ın değerlendirme metrikleri arasındaki farklar."""

    model_config = ConfigDict(
        extra="forbid",
        strict=True,
    )

    single_claims: int
    multi_claims: int

    support_rate_delta: float | None
    contradiction_rate_delta: float | None
    insufficient_rate_delta: float | None

    single_judge_tokens: int
    multi_judge_tokens: int
    judge_token_delta: int


def compare_evaluations(
    single: SavedClaimEvaluation,
    multi: SavedClaimEvaluation,
) -> QualityComparison:
    """Multi-Agent metriklerinden Single-Agent metriklerini çıkarır."""

    if single.architecture != "single_agent":
        raise ValueError("Invalid single-agent evaluation")

    if multi.architecture != "multi_agent":
        raise ValueError("Invalid multi-agent evaluation")

    a = single.scorecard
    b = multi.scorecard

    # Değerlendirilmiş iddia yoksa oran farkı hesaplanamaz.
    has_claims = (
        a.total_claims > 0
        and b.total_claims > 0
    )

    def delta(single_rate: float, multi_rate: float):
        if not has_claims:
            return None
        return multi_rate - single_rate

    single_tokens = a.input_tokens + a.output_tokens
    multi_tokens = b.input_tokens + b.output_tokens

    return QualityComparison(
        single_claims=a.total_claims,
        multi_claims=b.total_claims,
        support_rate_delta=delta(
            a.support_rate,
            b.support_rate,
        ),
        contradiction_rate_delta=delta(
            a.contradiction_rate,
            b.contradiction_rate,
        ),
        insufficient_rate_delta=delta(
            a.insufficient_rate,
            b.insufficient_rate,
        ),
        single_judge_tokens=single_tokens,
        multi_judge_tokens=multi_tokens,
        judge_token_delta=multi_tokens - single_tokens,
    )


def compare_saved_evaluations(
    output_dir: Path | None = None,
) -> QualityComparison:
    """İki kayıtlı değerlendirmeyi yükler ve karşılaştırır."""

    single = load_claim_evaluation(
        "single_agent",
        output_dir,
    )

    multi = load_claim_evaluation(
        "multi_agent",
        output_dir,
    )

    return compare_evaluations(single, multi)


def format_delta(value: float | None) -> str:
    """Oran farkını yüzde puan cinsinden gösterir."""

    if value is None:
        return "N/A"

    return f"{value * 100:+.2f} percentage points"


def main() -> None:
    print("=== AGENT CLAIM QUALITY COMPARISON ===")

    try:
        comparison = compare_saved_evaluations()
    except FileNotFoundError as exc:
        print("Evaluation file not found:", exc.filename)
        print("Run the report claim judge to create evaluations.")
        return

    print("\n=== CLAIM COUNTS ===")
    print("Single-Agent:", comparison.single_claims)
    print("Multi-Agent:", comparison.multi_claims)

    print("\n=== QUALITY RATE DIFFERENCES ===")
    print(
        "Support rate delta:",
        format_delta(comparison.support_rate_delta),
    )
    print(
        "Contradiction rate delta:",
        format_delta(comparison.contradiction_rate_delta),
    )
    print(
        "Insufficient rate delta:",
        format_delta(comparison.insufficient_rate_delta),
    )

    print("\n=== JUDGE TOKEN USAGE ===")
    print("Single-Agent:", comparison.single_judge_tokens)
    print("Multi-Agent:", comparison.multi_judge_tokens)
    print("Token delta:", comparison.judge_token_delta)

    print("\nDelta = Multi-Agent - Single-Agent")
    print("Rates describe evaluated claims, not overall accuracy.")


if __name__ == "__main__":
    main()
