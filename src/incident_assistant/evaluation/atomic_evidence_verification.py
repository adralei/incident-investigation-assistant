
from openai import OpenAI

from incident_assistant.evaluation.atomic_claims import (
    AtomicClaim,
)
from incident_assistant.evaluation.claim_extractor import (
    ExtractedClaim,
)
from incident_assistant.evaluation.evidence_packet import (
    build_evidence_packets,
)
from incident_assistant.evaluation.report_claim_judge import (
    ReportClaimResult,
    judge_evidence_packets,
)


class AtomicEvidenceVerificationError(ValueError):
    """Atomik iddianın kanıt doğrulaması başarısız."""


def verify_atomic_evidence(
    client: OpenAI,
    atoms: list[AtomicClaim],
    sources: dict[str, dict],
) -> list[ReportClaimResult]:
    """Atomik iddiaları gerçek kaynaklarıyla doğrular."""

    if not atoms:
        raise ValueError("No atomic claims to verify")

    atom_ids = [atom.atom_id for atom in atoms]

    if len(atom_ids) != len(set(atom_ids)):
        raise ValueError("Duplicate atomic claim IDs")

    # Mevcut evidence packet sözleşmesine dönüştür.
    claims = [
        ExtractedClaim(
            claim_id=atom.atom_id,
            claim=atom.claim,
            source_ids=list(atom.source_ids),
            claim_type="finding",
        )
        for atom in atoms
    ]

    # Tüm kaynaklar önce yerel olarak kontrol edilir.
    # Eksik kaynak varsa API çağrısı yapılmaz.
    packets = build_evidence_packets(
        claims,
        sources,
    )

    # Daha önce geliştirdiğimiz LLM Judge kullanılır.
    results = judge_evidence_packets(
        client,
        packets,
    )

    # Bütün atomlar değerlendirilmiş olmalı.
    result_ids = [result.claim_id for result in results]

    if (
        len(results) != len(atoms)
        or result_ids != atom_ids
    ):
        raise RuntimeError(
            "Atomic evaluation coverage mismatch"
        )

    # Kaynak desteği olmayan atomlar kabul edilmez.
    
    # Bütün değerlendirmeleri kontrol et.
    # İlk başarısız atomda durmak yerine,
    # tüm başarısızlıkları birlikte raporla.
    failures = [
        result
        for result in results
        if result.judgment.label != "supported"
    ]

    if failures:
        details = []

        for result in failures:
            details.append(
                f"\n- Atom: {result.claim_id}"
                f"\n  Claim: {result.claim}"
                f"\n  Sources: {result.source_ids}"
                f"\n  Judgment: {result.judgment.label}"
                f"\n  Explanation: {result.judgment.explanation}"
            )

        raise AtomicEvidenceVerificationError(
            "Atomic evidence verification failed for "
            f"{len(failures)}/{len(results)} claims:\n"
            + "\n".join(details)
        )

    return results

