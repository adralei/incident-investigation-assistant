
from pydantic import BaseModel, ConfigDict, Field

from incident_assistant.evaluation.claim_extractor import (
    ExtractedClaim,
)
from incident_assistant.evaluation.atomic_claims import (
    AtomicClaim,
)
from incident_assistant.evaluation.atomic_claim_pipeline import (
    AtomicPart,
    DecompositionPlan,
    decompose_report_claims,
)


class ProposedDecomposition(BaseModel):
    """LLM tarafından önerilen tek bulgu ayrıştırması."""

    model_config = ConfigDict(
        extra="forbid",
        strict=True,
    )

    parent_claim_id: str = Field(min_length=1)
    original_claim: str = Field(min_length=1)
    parts: list[AtomicPart] = Field(min_length=1)


class DecompositionProposalBatch(BaseModel):
    """Bir raporun bütün bulgularına ait öneriler."""

    model_config = ConfigDict(
        extra="forbid",
        strict=True,
    )

    proposals: list[ProposedDecomposition]


def validate_proposals(
    parents: list[ExtractedClaim],
    batch: DecompositionProposalBatch,
) -> dict[str, DecompositionPlan]:
    """LLM önerilerini güvenli decomposition planlarına çevirir."""

    parent_map = {
        parent.claim_id: parent
        for parent in parents
    }

    if len(parent_map) != len(parents):
        raise ValueError("Duplicate parent claim IDs")

    proposal_ids = [
        proposal.parent_claim_id
        for proposal in batch.proposals
    ]

    if len(proposal_ids) != len(set(proposal_ids)):
        raise ValueError("Duplicate decomposition proposals")

    if set(proposal_ids) != set(parent_map):
        missing = set(parent_map) - set(proposal_ids)
        unknown = set(proposal_ids) - set(parent_map)

        raise ValueError(
            f"Proposal coverage mismatch: "
            f"missing={sorted(missing)}, "
            f"unknown={sorted(unknown)}"
        )

    plans = {}

    for proposal in batch.proposals:
        parent = parent_map[proposal.parent_claim_id]

        if proposal.original_claim != parent.claim:
            raise ValueError(
                f"Original claim mismatch: {parent.claim_id}"
            )

        seen_texts = set()

        for part in proposal.parts:
            normalized_text = part.claim.strip().casefold()

            if not normalized_text:
                raise ValueError(
                    f"Empty atomic claim: {parent.claim_id}"
                )

            if normalized_text in seen_texts:
                raise ValueError(
                    f"Duplicate atomic claim: {parent.claim_id}"
                )

            seen_texts.add(normalized_text)

        plans[parent.claim_id] = DecompositionPlan(
            expected_claim=parent.claim,
            parts=proposal.parts,
        )

    return plans


def apply_decomposition_proposals(
    parents: list[ExtractedClaim],
    batch: DecompositionProposalBatch,
) -> list[AtomicClaim]:
    """Önerileri doğrular ve mevcut pipeline ile atomlara çevirir."""

    plans = validate_proposals(parents, batch)

    return decompose_report_claims(
        parents,
        plans,
    )
