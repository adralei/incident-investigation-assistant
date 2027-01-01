
from dataclasses import dataclass
from typing import Callable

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
    verify_absence_branch,
)


class ThreeRoleVerificationError(ValueError):
    """Üç kollu doğrulamanın bütünlük kontrolü başarısız."""


# Bu iki arayüz, sonraki adımda mevcut LLM
# doğrulayıcılarına bağlanacak.
#
# Callback bir atom listesi alır ve:
# {atom_id: verification_status}
# biçiminde sonuç döndürür.
BranchVerifier = Callable[
    [list[AtomicClaim]],
    dict[str, str],
]


@dataclass(frozen=True)
class ThreeRoleVerificationResult:
    atom_statuses: tuple[tuple[str, str], ...]
    factual_count: int
    epistemic_count: int
    absence_count: int

    @property
    def total_verified(self) -> int:
        return len(self.atom_statuses)

    @property
    def status(self) -> str:
        return "three_role_verified"


def _validate_branch_results(
    atoms: list[AtomicClaim],
    results: dict[str, str],
    *,
    expected_status: str,
    role_name: str,
) -> None:
    """Eksik, fazla veya yanlış doğrulama kararını reddeder."""

    if not isinstance(results, dict):
        raise ThreeRoleVerificationError(
            f"{role_name} verifier must return a dictionary"
        )

    expected_ids = {
        atom.atom_id
        for atom in atoms
    }

    if set(results) != expected_ids:
        raise ThreeRoleVerificationError(
            f"{role_name} verification coverage mismatch"
        )

    for atom_id, status in results.items():
        if status != expected_status:
            raise ThreeRoleVerificationError(
                f"{role_name} verification failed: "
                f"{atom_id} -> {status}"
            )


def run_three_role_verification(
    parents: list[ExtractedClaim],
    atoms: list[AtomicClaim],
    roles: AtomicClaimRoleBatch,
    sources: dict[str, dict],
    *,
    factual_verifier: BranchVerifier,
    epistemic_verifier: BranchVerifier,
    absence_claims: dict[str, EvidenceAbsenceClaim],
    scope_quotes: dict[str, str],
) -> ThreeRoleVerificationResult:
    """Üç doğrulama kolunu güvenli şekilde birleştirir.

    Factual ve epistemic verifier'lar dışarıdan
    verilir; böylece mevcut pipeline değiştirilmez.

    Absence kolu mevcut deterministik doğrulayıcıyı
    doğrudan kullanır.

    Her kol için tam kapsam ve beklenen statü
    zorunludur. Bir hata varsa başarı sonucu dönmez.
    """

    factual, epistemic, absence = (
        partition_atomic_claims_three_way(
            parents,
            atoms,
            roles,
        )
    )

    factual_results = {}

    if factual:
        factual_results = factual_verifier(factual)

        _validate_branch_results(
            factual,
            factual_results,
            expected_status="supported",
            role_name="factual",
        )

    epistemic_results = {}

    if epistemic:
        epistemic_results = epistemic_verifier(epistemic)

        _validate_branch_results(
            epistemic,
            epistemic_results,
            expected_status="valid",
            role_name="epistemic",
        )

    # Coverage kontrolü, absence atomu bulunmasa
    # bile çalışır. Fazladan verilen tanımlar
    # böylece reddedilir.
    absence_batch = verify_absence_branch(
        parents=parents,
        atoms=atoms,
        roles=roles,
        sources=sources,
        absence_claims=absence_claims,
        scope_quotes=scope_quotes,
    )

    absence_results = {
        result.atom_id: result.verification.status
        for result in absence_batch.results
    }

    _validate_branch_results(
        absence,
        absence_results,
        expected_status="scoped_absence_verified",
        role_name="absence",
    )

    all_results = {
        **factual_results,
        **epistemic_results,
        **absence_results,
    }

    expected_all_ids = {
        atom.atom_id
        for atom in atoms
    }

    if set(all_results) != expected_all_ids:
        raise ThreeRoleVerificationError(
            "Final atom verification coverage mismatch"
        )

    # Orijinal atom sıralamasını koruyoruz.
    ordered_statuses = tuple(
        (atom.atom_id, all_results[atom.atom_id])
        for atom in atoms
    )

    return ThreeRoleVerificationResult(
        atom_statuses=ordered_statuses,
        factual_count=len(factual),
        epistemic_count=len(epistemic),
        absence_count=len(absence),
    )
