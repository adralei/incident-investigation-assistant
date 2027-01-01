
import re
from dataclasses import dataclass

from incident_assistant.evaluation.atomic_claims import (
    AtomicClaim,
)
from incident_assistant.evaluation.claim_extractor import (
    ExtractedClaim,
)
from incident_assistant.evaluation.evidence_absence_claims import (
    EvidenceAbsenceClaim,
    EvidenceAbsenceResult,
    verify_evidence_absence_claim,
)


class AbsenceScopeBindingError(ValueError):
    """Yokluk iddiasının doğal dil kapsamı doğrulanamadı."""


@dataclass(frozen=True)
class AbsenceScopeBindingResult:
    atom_id: str
    parent_claim_id: str
    source_ids: tuple[str, ...]
    scope_quote: str
    verification: EvidenceAbsenceResult


SCOPE_MARKERS = (
    "incelenen",
    "sunulan",
    "belirtilen",
    "provided",
    "examined",
    "specified",
)

RECORD_MARKERS = (
    "log",
    "kayıt",
    "record",
)

STRUCTURED_MARKERS = (
    "yapılandırılmış",
    "yapısal",
    "structured",
)

DIAGNOSTIC_MARKERS = (
    "hata",
    "diagnostik",
    "diagnostic",
    "error",
)

GLOBAL_MARKERS = (
    "sistem genelinde",
    "tüm sistem",
    "hiçbir yerde",
    "bütün loglarda",
    "tüm loglarda",
    "entire system",
    "anywhere",
    "all system logs",
    "all logs",
)



def _normalize_for_matching(text: str) -> str:
    """Türkçe büyük İ dönüşümünü normalize eder.

    Unicode casefold sonucunda oluşabilen
    combining dot karakterini kaldırır.
    """
    return text.casefold().replace("\u0307", "")


def _contains_marker(
    text: str,
    markers: tuple[str, ...],
) -> bool:
    normalized = _normalize_for_matching(text)

    return any(
        _normalize_for_matching(marker) in normalized
        for marker in markers
    )


def bind_and_verify_absence_claim(
    atom: AtomicClaim,
    parent: ExtractedClaim,
    claim: EvidenceAbsenceClaim,
    sources: dict[str, dict],
    *,
    scope_quote: str,
) -> AbsenceScopeBindingResult:
    """Yokluk iddiasını açık kaynak kapsamına bağlar.

    Bu fonksiyon yalnızca açıkça belirtilen kayıtlar
    ve yapılandırılmış diagnostik bilgi yokluğu
    hakkında dar kapsamlı onay üretir.

    Serbest metindeki bütün anlamları çözümlemez.
    """

    if (
        atom.atom_id != claim.atom_id
        or atom.parent_claim_id != claim.parent_claim_id
        or atom.parent_claim_id != parent.claim_id
        or atom.claim != claim.claim
        or atom.source_ids != claim.source_ids
    ):
        raise AbsenceScopeBindingError(
            "Absence claim identity mismatch"
        )

    if (
        not scope_quote
        or scope_quote not in atom.claim
    ):
        raise AbsenceScopeBindingError(
            "Scope quote must appear in atomic claim"
        )

    if claim.evidence_scope != "provided_records":
        raise AbsenceScopeBindingError(
            "Global or ambiguous absence scope rejected"
        )

    if not set(atom.source_ids).issubset(
        set(parent.source_ids)
    ):
        raise AbsenceScopeBindingError(
            "Evidence outside parent source scope"
        )

    # İddianın tamamında geniş kapsamlı yokluk
    # iddiası bulunuyorsa onay verme.
    if _contains_marker(
        atom.claim,
        GLOBAL_MARKERS,
    ):
        raise AbsenceScopeBindingError(
            "Global absence language rejected"
        )

    # Kapsamı açıklayan alıntı açıkça kayıtlarla
    # ilgili olmalı.
    if not (
        _contains_marker(scope_quote, SCOPE_MARKERS)
        and _contains_marker(scope_quote, RECORD_MARKERS)
    ):
        raise AbsenceScopeBindingError(
            "Explicit record scope not established"
        )

    # Her kaynak ID'sinin kapsam alıntısında
    # bağımsız bir token olarak bulunması gerekir.
    for source_id in atom.source_ids:
        pattern = (
            r"(?<![\w-])"
            + re.escape(source_id)
            + r"(?![\w-])"
        )

        if not re.search(
            pattern,
            scope_quote,
            flags=re.IGNORECASE,
        ):
            raise AbsenceScopeBindingError(
                "Source ID not explicit in scope quote: "
                f"{source_id}"
            )

    # Bu validator yalnızca yapılandırılmış hata
    # diagnostik bilgilerinin yokluğunu kapsar.
    if not (
        _contains_marker(
            atom.claim,
            STRUCTURED_MARKERS,
        )
        and _contains_marker(
            atom.claim,
            DIAGNOSTIC_MARKERS,
        )
    ):
        raise AbsenceScopeBindingError(
            "Structured diagnostic absence target "
            "not explicit in claim"
        )

    # Kapsam doğrulanmadan Evidence-Scope Guard'a
    # geçme.
    verification = verify_evidence_absence_claim(
        claim,
        parent_source_ids=parent.source_ids,
        sources=sources,
    )

    return AbsenceScopeBindingResult(
        atom_id=atom.atom_id,
        parent_claim_id=parent.claim_id,
        source_ids=tuple(atom.source_ids),
        scope_quote=scope_quote,
        verification=verification,
    )
