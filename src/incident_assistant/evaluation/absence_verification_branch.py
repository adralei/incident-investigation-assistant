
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
from incident_assistant.evaluation.absence_scope_binding import (
    AbsenceScopeBindingResult,
    bind_and_verify_absence_claim,
)


class AbsenceVerificationBranchError(ValueError):
    """Absence doğrulama kolunun giriş sözleşmesi bozuldu."""


@dataclass(frozen=True)
class AbsenceVerificationBatchResult:
    results: tuple[AbsenceScopeBindingResult, ...]
    verified_atom_ids: tuple[str, ...]

    @property
    def verified_count(self) -> int:
        return len(self.results)


def verify_absence_branch(
    parents: list[ExtractedClaim],
    atoms: list[AtomicClaim],
    roles: AtomicClaimRoleBatch,
    sources: dict[str, dict],
    *,
    absence_claims: dict[str, EvidenceAbsenceClaim],
    scope_quotes: dict[str, str],
) -> AbsenceVerificationBatchResult:
    """Evidence absence atomlarını topluca doğrular.

    - Bütün atomların rol kapsamını kontrol eder.
    - Yalnızca evidence_absence_claim rolünü işler.
    - Her absence atomu için açık kapsam ister.
    - Fazladan veya eksik tanımları reddeder.
    - İlk başarısızlıkta durur.
    - Kısmi başarı sonucu döndürmez.
    """

    _, _, absence_atoms = (
        partition_atomic_claims_three_way(
            parents,
            atoms,
            roles,
        )
    )

    expected_ids = {
        atom.atom_id
        for atom in absence_atoms
    }

    if set(absence_claims) != expected_ids:
        raise AbsenceVerificationBranchError(
            "Absence claim coverage mismatch"
        )

    if set(scope_quotes) != expected_ids:
        raise AbsenceVerificationBranchError(
            "Absence scope quote coverage mismatch"
        )

    parent_map = {
        parent.claim_id: parent
        for parent in parents
    }

    results = []

    for atom in absence_atoms:
        parent = parent_map[atom.parent_claim_id]

        claim = absence_claims[atom.atom_id]
        quote = scope_quotes[atom.atom_id]

        result = bind_and_verify_absence_claim(
            atom=atom,
            parent=parent,
            claim=claim,
            sources=sources,
            scope_quote=quote,
        )

        results.append(result)

    return AbsenceVerificationBatchResult(
        results=tuple(results),
        verified_atom_ids=tuple(
            result.atom_id
            for result in results
        ),
    )
