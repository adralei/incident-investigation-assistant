
import re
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
from incident_assistant.evaluation.three_role_preflight import (
    ThreeRolePreflightResult,
    run_three_role_preflight,
)


class ThreeRoleInputPreparationError(ValueError):
    """Absence iddiasının açık kayıt kapsamı çıkarılamadı."""


@dataclass(frozen=True)
class PreparedThreeRoleInputs:
    absence_claims: dict[str, EvidenceAbsenceClaim]
    scope_quotes: dict[str, str]
    preflight: ThreeRolePreflightResult


# Yalnızca başlangıcı açıkça kayıt kapsamı belirten
# cümleleri destekliyoruz.
#
# Regex bir semantik yargıç değildir. Nihai kontroller
# mevcut AbsenceScopeBinding üzerinden yapılır.
EXPLICIT_RECORD_SCOPE_PATTERN = re.compile(
    r"^\s*("
    r"(?:İncelenen|Sunulan|Belirtilen|"
    r"Provided|Examined|Specified)"
    r"\s+.+?"
    r"\s+(?:kayıtlarında|loglarında|records|logs)"
    r")(?=\s|[.,;:]|$)",
    flags=re.IGNORECASE,
)


def _extract_literal_scope_quote(
    atom: AtomicClaim,
) -> str:
    """Kapsam alıntısını atomun orijinal metninden çıkar.

    Çıkarım yapmaz, metni yeniden yazmaz.
    """

    match = EXPLICIT_RECORD_SCOPE_PATTERN.match(
        atom.claim
    )

    if match is None:
        raise ThreeRoleInputPreparationError(
            "Explicit record scope not extractable: "
            f"{atom.atom_id}"
        )

    return match.group(1)


def prepare_three_role_inputs(
    parents: list[ExtractedClaim],
    atoms: list[AtomicClaim],
    roles: AtomicClaimRoleBatch,
    sources: dict[str, dict],
) -> PreparedThreeRoleInputs:
    """Absence sözleşmelerini oluşturup preflight çalıştır.

    1. Üçlü rol bütünlüğünü denetler.
    2. Absence atomlarından birebir kapsam alıntısı çıkarır.
    3. Kaynak veya iddia metnini değiştirmez.
    4. Mevcut deterministik preflight'ı çalıştırır.
    5. Hata durumunda hazırlanmış sonuç döndürmez.
    """

    _, _, absence_atoms = (
        partition_atomic_claims_three_way(
            parents,
            atoms,
            roles,
        )
    )

    absence_claims = {}
    scope_quotes = {}

    for atom in absence_atoms:
        quote = _extract_literal_scope_quote(
            atom
        )

        contract = EvidenceAbsenceClaim(
            atom_id=atom.atom_id,
            parent_claim_id=atom.parent_claim_id,
            claim=atom.claim,
            evidence_scope="provided_records",
            absence_target="structured_diagnostics",
            source_ids=list(atom.source_ids),
            scope_explanation=(
                "Literal scope extracted from the "
                "unchanged atomic claim text."
            ),
        )

        absence_claims[atom.atom_id] = contract
        scope_quotes[atom.atom_id] = quote

    # ÖNEMLİ:
    # Contract oluşturmak doğrulama değildir.
    # Burada parent sınırı, kaynak ID'leri, global
    # ifadeler ve diagnostik alanlar tekrar kontrol edilir.
    preflight = run_three_role_preflight(
        parents=parents,
        atoms=atoms,
        roles=roles,
        sources=sources,
        absence_claims=absence_claims,
        scope_quotes=scope_quotes,
    )

    return PreparedThreeRoleInputs(
        absence_claims=absence_claims,
        scope_quotes=scope_quotes,
        preflight=preflight,
    )
