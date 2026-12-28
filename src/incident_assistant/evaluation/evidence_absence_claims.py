
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from incident_assistant.evaluation.evidence_scope import (
    EvidenceScopeError,
    ScopedEvidenceAssessment,
    assess_record_scoped_diagnostics,
    require_structured_diagnostics_absent,
)


class EvidenceAbsenceClaimError(ValueError):
    """Bilgi yokluğu iddiasının kapsamı geçersiz."""


class EvidenceAbsenceClaim(BaseModel):
    """Belirli kanıtlarda bilgi bulunmadığına dair iddia.

    Bu sözleşme, atomun metninin gerçekten belirtilen
    kapsamı ifade ettiğini otomatik olarak kanıtlamaz.
    """

    model_config = ConfigDict(
        extra="forbid",
        strict=True,
    )

    atom_id: str = Field(min_length=1)
    parent_claim_id: str = Field(min_length=1)
    claim: str = Field(min_length=1)

    claim_kind: Literal[
        "evidence_absence_claim"
    ] = "evidence_absence_claim"

    evidence_scope: Literal[
        "provided_records",
        "global",
        "ambiguous",
    ]

    absence_target: Literal[
        "structured_diagnostics"
    ]

    source_ids: list[str] = Field(min_length=1)

    scope_explanation: str = Field(min_length=1)


class EvidenceAbsenceResult(BaseModel):
    """Kapsamı doğrulanmış deterministik sonuç."""

    model_config = ConfigDict(
        extra="forbid",
        strict=True,
    )

    atom_id: str
    parent_claim_id: str
    claim: str

    status: Literal["scoped_absence_verified"]
    scope: Literal["provided_records"]

    source_ids: list[str]
    records_checked: int = Field(ge=1)
    checked_fields: list[str]

    structured_diagnostics_absent: Literal[True]


def verify_evidence_absence_claim(
    claim: EvidenceAbsenceClaim,
    *,
    parent_source_ids: list[str],
    sources: dict[str, dict],
) -> EvidenceAbsenceResult:
    """Yalnızca açıkça sınırlandırılmış iddiayı doğrular.

    Global ve belirsiz kapsamları reddeder.
    Kaynakların parent bulgunun izin verdiği
    sınırlar içinde olmasını zorunlu kılar.
    """

    if claim.evidence_scope != "provided_records":
        raise EvidenceAbsenceClaimError(
            "Evidence absence scope is not verifiable: "
            f"{claim.evidence_scope}"
        )

    if (
        not parent_source_ids
        or len(parent_source_ids)
        != len(set(parent_source_ids))
    ):
        raise EvidenceAbsenceClaimError(
            "Invalid parent source scope"
        )

    if not set(claim.source_ids).issubset(
        set(parent_source_ids)
    ):
        raise EvidenceAbsenceClaimError(
            "Evidence source outside parent scope"
        )

    try:
        assessment: ScopedEvidenceAssessment = (
            assess_record_scoped_diagnostics(
                sources,
                claim.source_ids,
                scope="provided_records",
            )
        )

        require_structured_diagnostics_absent(
            assessment
        )

    except EvidenceScopeError as error:
        raise EvidenceAbsenceClaimError(
            f"Evidence absence verification failed: {error}"
        ) from error

    return EvidenceAbsenceResult(
        atom_id=claim.atom_id,
        parent_claim_id=claim.parent_claim_id,
        claim=claim.claim,
        status="scoped_absence_verified",
        scope=assessment.scope,
        source_ids=list(assessment.source_ids),
        records_checked=assessment.records_checked,
        checked_fields=list(assessment.checked_fields),
        structured_diagnostics_absent=True,
    )
