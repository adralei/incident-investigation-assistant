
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
from incident_assistant.evaluation.evidence_absence_claims import (
    EvidenceAbsenceClaim,
)
from incident_assistant.evaluation.absence_verification_branch import (
    AbsenceVerificationBatchResult,
    verify_absence_branch,
)


class ThreeRolePreflightError(ValueError):
    """Üç kollu doğrulamanın ön koşulları sağlanmadı."""


@dataclass(frozen=True)
class ThreeRolePreflightResult:
    factual_atoms: tuple[AtomicClaim, ...]
    epistemic_atoms: tuple[AtomicClaim, ...]
    absence_atoms: tuple[AtomicClaim, ...]
    absence_result: AbsenceVerificationBatchResult

    @property
    def total_atoms(self) -> int:
        return (
            len(self.factual_atoms)
            + len(self.epistemic_atoms)
            + len(self.absence_atoms)
        )

    @property
    def requires_factual_verification(self) -> bool:
        return bool(self.factual_atoms)

    @property
    def requires_epistemic_verification(self) -> bool:
        return bool(self.epistemic_atoms)


def run_three_role_preflight(
    parents: list[ExtractedClaim],
    atoms: list[AtomicClaim],
    roles: AtomicClaimRoleBatch,
    sources: dict[str, dict],
    *,
    absence_claims: dict[str, EvidenceAbsenceClaim],
    scope_quotes: dict[str, str],
) -> ThreeRolePreflightResult:
    """LLM kanıt doğrulamasından önce girişleri denetler.

    - Boş atom kümesini reddeder.
    - Üçlü rol dağılımını doğrular.
    - Tüm atomların parent kaynak kapsamını kontrol eder.
    - Evidence absence atomlarını deterministik doğrular.
    - Başarısızlıkta sonuç üretmez.
    - LLM çağrısı yapmaz.
    """

    if not atoms:
        raise ThreeRolePreflightError(
            "Cannot preflight an empty atomic claim batch"
        )

    factual, epistemic, absence = (
        partition_atomic_claims_three_way(
            parents,
            atoms,
            roles,
        )
    )

    parent_map = {
        parent.claim_id: parent
        for parent in parents
    }

    for atom in atoms:
        parent = parent_map[atom.parent_claim_id]

        if not atom.source_ids:
            raise ThreeRolePreflightError(
                f"Empty evidence scope: {atom.atom_id}"
            )

        if len(atom.source_ids) != len(
            set(atom.source_ids)
        ):
            raise ThreeRolePreflightError(
                f"Duplicate evidence sources: {atom.atom_id}"
            )

        if not set(atom.source_ids).issubset(
            set(parent.source_ids)
        ):
            raise ThreeRolePreflightError(
                f"Evidence outside parent scope: {atom.atom_id}"
            )

        for source_id in atom.source_ids:
            if source_id not in sources:
                raise ThreeRolePreflightError(
                    f"Missing evidence source: {source_id}"
                )

    # Bu kontrol, factual ve epistemic LLM
    # doğrulaması başlamadan önce yapılır.
    absence_result = verify_absence_branch(
        parents=parents,
        atoms=atoms,
        roles=roles,
        sources=sources,
        absence_claims=absence_claims,
        scope_quotes=scope_quotes,
    )

    if absence_result.verified_count != len(absence):
        raise ThreeRolePreflightError(
            "Absence preflight coverage mismatch"
        )

    return ThreeRolePreflightResult(
        factual_atoms=tuple(factual),
        epistemic_atoms=tuple(epistemic),
        absence_atoms=tuple(absence),
        absence_result=absence_result,
    )
