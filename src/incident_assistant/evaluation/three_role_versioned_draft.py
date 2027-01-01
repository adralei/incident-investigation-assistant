
from dataclasses import dataclass

from incident_assistant.evaluation.claim_extractor import (
    ExtractedClaim,
)
from incident_assistant.evaluation.three_role_remediation import (
    RemediationProposal,
)


class VersionedDraftError(ValueError):
    """Versioned remediation draft contract failed."""


AMBIGUOUS_SENTENCE = (
    "Kayıtlarda hata ayrıntısı bulunmuyor."
)


@dataclass(frozen=True)
class VersionedFindingDraft:
    claim_id: str
    source_ids: tuple[str, ...]
    original_claim: str
    proposed_claim: str
    changed: bool


@dataclass(frozen=True)
class VersionedReportDraft:
    architecture: str
    version_label: str
    status: str
    findings: tuple[VersionedFindingDraft, ...]
    changed_finding_ids: tuple[str, ...]
    semantic_equivalence: str
    requires_approval: bool


def build_versioned_report_draft(
    architecture: str,
    parents: list[ExtractedClaim],
    proposals: tuple[RemediationProposal, ...],
    *,
    version_label: str,
) -> VersionedReportDraft:
    """Build an in-memory report candidate.

    No file writes, API calls, or source mutations.
    A successful return does not authorize execution.
    """

    if architecture not in ("single_agent", "multi_agent"):
        raise VersionedDraftError("Unknown architecture")

    if not version_label or not version_label.strip():
        raise VersionedDraftError("Missing version label")

    if not parents:
        raise VersionedDraftError("Missing parent findings")

    parent_ids = [parent.claim_id for parent in parents]

    if len(parent_ids) != len(set(parent_ids)):
        raise VersionedDraftError("Duplicate parent IDs")

    if not proposals:
        raise VersionedDraftError(
            "No remediation proposals supplied"
        )

    proposal_map = {
        proposal.claim_id: proposal
        for proposal in proposals
    }

    if len(proposal_map) != len(proposals):
        raise VersionedDraftError(
            "Duplicate remediation proposals"
        )

    if not set(proposal_map).issubset(set(parent_ids)):
        raise VersionedDraftError(
            "Proposal references unknown finding"
        )

    findings = []
    changed_ids = []

    for parent in parents:
        proposal = proposal_map.get(parent.claim_id)
        original_text = parent.claim
        proposed_text = original_text

        if proposal is not None:
            if proposal.status != "proposal_requires_review":
                raise VersionedDraftError(
                    "Proposal is not eligible for drafting"
                )

            if not (
                proposal.requires_approval is True
                and proposal.semantic_equivalence
                == "not_established"
            ):
                raise VersionedDraftError(
                    "Approval or semantic safeguards missing"
                )

            if proposal.original_claim != original_text:
                raise VersionedDraftError(
                    "Original claim mismatch"
                )

            if tuple(parent.source_ids) != proposal.source_ids:
                raise VersionedDraftError(
                    "Original source IDs mismatch"
                )

            replacement = proposal.proposed_statement

            if (
                not isinstance(replacement, str)
                or not replacement.strip()
            ):
                raise VersionedDraftError(
                    "Missing proposed statement"
                )

            if original_text.count(AMBIGUOUS_SENTENCE) != 1:
                raise VersionedDraftError(
                    "Ambiguous sentence must occur exactly once"
                )

            # Only the known ambiguous sentence is replaced.
            # All remaining report text stays unchanged.
            proposed_text = original_text.replace(
                AMBIGUOUS_SENTENCE,
                replacement,
                1,
            )

            if proposed_text == original_text:
                raise VersionedDraftError(
                    "Proposed change has no effect"
                )

            changed_ids.append(parent.claim_id)

        findings.append(
            VersionedFindingDraft(
                claim_id=parent.claim_id,
                source_ids=tuple(parent.source_ids),
                original_claim=original_text,
                proposed_claim=proposed_text,
                changed=proposal is not None,
            )
        )

    return VersionedReportDraft(
        architecture=architecture,
        version_label=version_label,
        status="pending_human_approval",
        findings=tuple(findings),
        changed_finding_ids=tuple(changed_ids),
        semantic_equivalence="not_established",
        requires_approval=True,
    )
