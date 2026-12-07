
from pydantic import BaseModel, ConfigDict, Field

from incident_assistant.evaluation.atomic_claims import (
    AtomicClaim,
    create_atomic_claims,
    validate_atomic_claims,
)
from incident_assistant.evaluation.claim_extractor import (
    ExtractedClaim,
)


class AtomicPart(BaseModel):
    """Bir bulgunun tek bir olgusal parçası."""

    model_config = ConfigDict(
        extra="forbid",
        strict=True,
    )

    claim: str = Field(min_length=1)
    source_ids: list[str] = Field(min_length=1)


class DecompositionPlan(BaseModel):
    """Belirli bir bulgu için onaylanmış ayrıştırma planı."""

    model_config = ConfigDict(
        extra="forbid",
        strict=True,
    )

    expected_claim: str = Field(min_length=1)
    parts: list[AtomicPart] = Field(min_length=1)


def decompose_report_claims(
    parents: list[ExtractedClaim],
    plans: dict[str, DecompositionPlan],
) -> list[AtomicClaim]:
    """Rapor bulgularını doğrulanmış atomik iddialara dönüştürür."""

    parent_ids = {parent.claim_id for parent in parents}

    if len(parent_ids) != len(parents):
        raise ValueError("Duplicate parent claim IDs")

    unknown_plans = set(plans) - parent_ids

    if unknown_plans:
        raise ValueError(
            f"Unknown decomposition plans: {sorted(unknown_plans)}"
        )

    atoms = []

    for parent in parents:
        plan = plans.get(parent.claim_id)

        if plan is None:
            # Ayrıştırma planı olmayan bulgu tek atom kalır.
            parts = [
                (parent.claim, list(parent.source_ids))
            ]
        else:
            if plan.expected_claim != parent.claim:
                raise ValueError(
                    f"Claim changed since decomposition plan: "
                    f"{parent.claim_id}"
                )

            parts = [
                (part.claim, list(part.source_ids))
                for part in plan.parts
            ]

        atoms.extend(
            create_atomic_claims(parent, parts)
        )

    validate_atomic_claims(parents, atoms)

    return atoms
