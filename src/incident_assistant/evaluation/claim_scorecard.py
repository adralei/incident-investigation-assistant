
from collections import Counter

from pydantic import BaseModel, ConfigDict, Field

from incident_assistant.evaluation.report_claim_judge import (
    ReportClaimResult,
)


class ClaimScorecard(BaseModel):
    """Bir agent raporunun iddia değerlendirme özeti."""

    model_config = ConfigDict(
        extra="forbid",
        strict=True,
    )

    total_claims: int = Field(ge=0)
    supported: int = Field(ge=0)
    contradicted: int = Field(ge=0)
    insufficient_evidence: int = Field(ge=0)

    support_rate: float = Field(ge=0, le=1)
    contradiction_rate: float = Field(ge=0, le=1)
    insufficient_rate: float = Field(ge=0, le=1)

    input_tokens: int = Field(ge=0)
    output_tokens: int = Field(ge=0)


def build_claim_scorecard(
    results: list[ReportClaimResult],
) -> ClaimScorecard:
    """LLM judge sonuçlarından kalite metrikleri hesaplar."""

    # Tekrar eden iddia kimliklerini reddet.
    claim_ids = [result.claim_id for result in results]

    if len(claim_ids) != len(set(claim_ids)):
        raise ValueError("Duplicate claim IDs")

    counts = Counter(
        result.judgment.label
        for result in results
    )

    total = len(results)

    def rate(count: int) -> float:
        if total == 0:
            return 0.0
        return count / total

    supported = counts["supported"]
    contradicted = counts["contradicted"]
    insufficient = counts["insufficient_evidence"]

    return ClaimScorecard(
        total_claims=total,
        supported=supported,
        contradicted=contradicted,
        insufficient_evidence=insufficient,
        support_rate=rate(supported),
        contradiction_rate=rate(contradicted),
        insufficient_rate=rate(insufficient),
        input_tokens=sum(
            result.input_tokens for result in results
        ),
        output_tokens=sum(
            result.output_tokens for result in results
        ),
    )
