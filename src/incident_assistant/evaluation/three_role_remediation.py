
import re
from dataclasses import dataclass

from incident_assistant.evaluation.claim_extractor import (
    ExtractedClaim,
)
from incident_assistant.evaluation.evidence_scope import (
    EvidenceScopeError,
    assess_record_scoped_diagnostics,
)
from incident_assistant.evaluation.three_role_readiness import (
    assess_three_role_readiness,
)


class ThreeRoleRemediationError(ValueError):
    """Remediation önerisinin giriş sözleşmesi geçersiz."""


@dataclass(frozen=True)
class RemediationProposal:
    claim_id: str
    original_claim: str
    source_ids: tuple[str, ...]
    proposed_statement: str | None
    status: str
    reason: str

    # Öneri, orijinal iddiayla semantik olarak
    # eşdeğer kabul edilemez.
    requires_approval: bool = True
    semantic_equivalence: str = "not_established"


def propose_three_role_remediations(
    architecture: str,
    parents: list[ExtractedClaim],
    sources: dict[str, dict],
) -> tuple[RemediationProposal, ...]:
    """Offline readiness uyarıları için öneri oluşturur.

    - Orijinal rapor veya atomları değiştirmez.
    - LLM çağrısı yapmaz.
    - Sadece yapılandırılmış alanları denetler.
    - Semantik eşdeğerlik iddiasında bulunmaz.
    - Otomatik onay veya persistence yapmaz.
    """

    readiness = assess_three_role_readiness(
        architecture,
        parents,
        sources,
    )

    parent_map = {
        parent.claim_id: parent
        for parent in parents
    }

    proposals = []

    for warning in readiness.warnings:
        if warning.code != "POTENTIAL_AMBIGUOUS_ABSENCE":
            continue

        parent = parent_map[warning.claim_id]
        source_ids = tuple(parent.source_ids)

        # Bu sürüm yalnızca açık log ID'leriyle
        # çalışır. Diğer kanıt türlerini otomatik
        # olarak yokluk doğrulamasına sokmaz.
        if not all(
            isinstance(source_id, str)
            and re.fullmatch(
                r"log-[0-9]+",
                source_id,
            )
            for source_id in source_ids
        ):
            proposals.append(
                RemediationProposal(
                    claim_id=parent.claim_id,
                    original_claim=parent.claim,
                    source_ids=source_ids,
                    proposed_statement=None,
                    status="manual_review_required",
                    reason=(
                        "Source types are not supported "
                        "for automatic proposal generation."
                    ),
                )
            )
            continue

        try:
            assessment = assess_record_scoped_diagnostics(
                sources,
                list(source_ids),
            )
        except EvidenceScopeError as error:
            proposals.append(
                RemediationProposal(
                    claim_id=parent.claim_id,
                    original_claim=parent.claim,
                    source_ids=source_ids,
                    proposed_statement=None,
                    status="manual_review_required",
                    reason=str(error),
                )
            )
            continue

        if not assessment.structured_diagnostics_absent:
            proposals.append(
                RemediationProposal(
                    claim_id=parent.claim_id,
                    original_claim=parent.claim,
                    source_ids=source_ids,
                    proposed_statement=None,
                    status="evidence_conflict",
                    reason=(
                        "At least one scoped record contains "
                        "structured diagnostic information."
                    ),
                )
            )
            continue

        source_phrase = " ve ".join(source_ids)

        proposed_statement = (
            f"İncelenen {source_phrase} kayıtlarında "
            "yapılandırılmış hata diagnostik "
            "bilgisi bulunmuyor."
        )

        proposals.append(
            RemediationProposal(
                claim_id=parent.claim_id,
                original_claim=parent.claim,
                source_ids=source_ids,
                proposed_statement=proposed_statement,
                status="proposal_requires_review",
                reason=(
                    "A narrower, record-scoped assertion "
                    "is supported by the structured-field "
                    "check. It is not automatically "
                    "semantically equivalent to the original."
                ),
            )
        )

    return tuple(proposals)
