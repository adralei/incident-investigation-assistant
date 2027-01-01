
from dataclasses import dataclass

from incident_assistant.evaluation.atomic_claims import (
    AtomicClaim,
)
from incident_assistant.evaluation.atomic_claim_roles import (
    AtomicClaimRoleBatch,
    partition_atomic_claims_three_way,
)
from incident_assistant.evaluation.claim_extractor import (
    ExtractedClaim,
)
from incident_assistant.evaluation.controlled_source_repair import (
    ControlledRepairResult,
)
from incident_assistant.evaluation.epistemic_claim_validator import (
    EpistemicJudgmentBatch,
)
from incident_assistant.evaluation.evidence_absence_claims import (
    EvidenceAbsenceClaim,
)
from incident_assistant.evaluation.three_role_verification import (
    ThreeRoleVerificationResult,
    run_three_role_verification,
)
from incident_assistant.evaluation.three_role_verification_adapters import (
    make_factual_verifier,
    make_epistemic_verifier,
)


class ThreeRoleIntegrationError(ValueError):
    """Doğrulama sonuçlarının entegrasyonu başarısız."""


@dataclass(frozen=True)
class VerifiedThreeRoleResult:
    verification: ThreeRoleVerificationResult
    corrected_atoms: tuple[AtomicClaim, ...]
    repaired_atom_ids: tuple[str, ...]

    @property
    def total_verified(self) -> int:
        return self.verification.total_verified

    @property
    def status(self) -> str:
        return self.verification.status


def integrate_verified_three_role_results(
    parents: list[ExtractedClaim],
    atoms: list[AtomicClaim],
    roles: AtomicClaimRoleBatch,
    sources: dict[str, dict],
    *,
    factual_repair: ControlledRepairResult | None,
    epistemic_batch: EpistemicJudgmentBatch | None,
    absence_claims: dict[str, EvidenceAbsenceClaim],
    scope_quotes: dict[str, str],
) -> VerifiedThreeRoleResult:
    """Üç role ait doğrulanmış sonuçları birleştirir.

    Bu fonksiyon LLM çağrısı yapmaz.
    Girdi doğrulama nesnelerinin üretilmiş olması
    ve ilgili üst katmandan gelmesi gerekir.

    Kaynak onarımları yalnızca factual atomlarda
    uygulanabilir.
    """

    factual, epistemic, absence = (
        partition_atomic_claims_three_way(
            parents,
            atoms,
            roles,
        )
    )

    if not atoms:
        raise ThreeRoleIntegrationError(
            "Cannot verify an empty atomic claim batch"
        )

    if factual and factual_repair is None:
        raise ThreeRoleIntegrationError(
            "Missing factual verification result"
        )

    if not factual and factual_repair is not None:
        raise ThreeRoleIntegrationError(
            "Unexpected factual verification result"
        )

    if epistemic and epistemic_batch is None:
        raise ThreeRoleIntegrationError(
            "Missing epistemic verification result"
        )

    if not epistemic and epistemic_batch is not None:
        raise ThreeRoleIntegrationError(
            "Unexpected epistemic verification result"
        )

    parent_source_ids = {
        parent.claim_id: list(parent.source_ids)
        for parent in parents
    }

    if factual:
        factual_verifier = make_factual_verifier(
            factual_repair,
            parent_source_ids,
        )
    else:
        factual_verifier = lambda selected: {}

    if epistemic:
        epistemic_verifier = make_epistemic_verifier(
            epistemic_batch,
        )
    else:
        epistemic_verifier = lambda selected: {}

    verification = run_three_role_verification(
        parents=parents,
        atoms=atoms,
        roles=roles,
        sources=sources,
        factual_verifier=factual_verifier,
        epistemic_verifier=epistemic_verifier,
        absence_claims=absence_claims,
        scope_quotes=scope_quotes,
    )

    corrected_map = {}

    if factual:
        corrected_map = {
            atom.atom_id: atom
            for atom in factual_repair.corrected_atoms
        }

    factual_ids = {
        atom.atom_id
        for atom in factual
    }

    repaired_ids = []
    final_atoms = []

    for atom in atoms:
        if atom.atom_id in factual_ids:
            corrected = corrected_map[atom.atom_id]

            if list(corrected.source_ids) != list(
                atom.source_ids
            ):
                repaired_ids.append(atom.atom_id)

            final_atoms.append(corrected)
        else:
            # Epistemic ve absence atomlarının
            # kaynakları değiştirilmez.
            final_atoms.append(atom)

    if len(final_atoms) != verification.total_verified:
        raise ThreeRoleIntegrationError(
            "Final atomic coverage mismatch"
        )

    return VerifiedThreeRoleResult(
        verification=verification,
        corrected_atoms=tuple(final_atoms),
        repaired_atom_ids=tuple(repaired_ids),
    )
