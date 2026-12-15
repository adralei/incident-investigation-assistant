
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from incident_assistant.evaluation.atomic_claims import (
    AtomicClaim,
    validate_atomic_claims,
)
from incident_assistant.evaluation.claim_extractor import (
    ExtractedClaim,
)


class SemanticPreservationError(ValueError):
    """Atomik ayrıştırma anlam bütünlüğünü koruyamadı."""


class SemanticPreservationJudgment(BaseModel):
    """Bir parent bulgunun semantik değerlendirme sonucu."""

    model_config = ConfigDict(
        extra="forbid",
        strict=True,
    )

    parent_claim_id: str = Field(min_length=1)

    verdict: Literal["preserved", "not_preserved"]

    no_hallucination: bool
    no_omission: bool
    no_meaning_drift: bool

    explanation: str = Field(min_length=1)


class SemanticPreservationBatch(BaseModel):
    """Bütün parent bulguların değerlendirmeleri."""

    model_config = ConfigDict(
        extra="forbid",
        strict=True,
    )

    judgments: list[SemanticPreservationJudgment]


def validate_semantic_preservation(
    parents: list[ExtractedClaim],
    atoms: list[AtomicClaim],
    batch: SemanticPreservationBatch,
) -> None:
    """Semantik sonuçların kapsamını ve tutarlılığını denetler.

    Bu fonksiyon semantik karar üretmez.
    Dışarıdan gelen kararların sözleşmeye uygunluğunu
    ve tüm bulguların korunmuş olarak onaylanıp
    onaylanmadığını kontrol eder.
    """

    validate_atomic_claims(parents, atoms)

    parent_ids = [parent.claim_id for parent in parents]
    judgment_ids = [
        judgment.parent_claim_id
        for judgment in batch.judgments
    ]

    if len(judgment_ids) != len(set(judgment_ids)):
        raise SemanticPreservationError(
            "Duplicate semantic judgments"
        )

    if set(judgment_ids) != set(parent_ids):
        missing = set(parent_ids) - set(judgment_ids)
        unknown = set(judgment_ids) - set(parent_ids)

        raise SemanticPreservationError(
            "Semantic evaluation coverage mismatch: "
            f"missing={sorted(missing)}, "
            f"unknown={sorted(unknown)}"
        )

    for judgment in batch.judgments:
        checks = (
            judgment.no_hallucination,
            judgment.no_omission,
            judgment.no_meaning_drift,
        )

        expected_verdict = (
            "preserved"
            if all(checks)
            else "not_preserved"
        )

        if judgment.verdict != expected_verdict:
            raise SemanticPreservationError(
                "Inconsistent semantic verdict: "
                f"{judgment.parent_claim_id}"
            )

    failures = [
        judgment
        for judgment in batch.judgments
        if judgment.verdict != "preserved"
    ]

    if failures:
        details = [
            (
                f"{judgment.parent_claim_id}: "
                f"{judgment.explanation}"
            )
            for judgment in failures
        ]

        raise SemanticPreservationError(
            "Semantic preservation failed for "
            f"{len(failures)}/{len(batch.judgments)} "
            "parent claims:\n"
            + "\n".join(details)
        )
