
from dataclasses import dataclass

from openai import OpenAI

from incident_assistant.evaluation.atomic_claims import (
    AtomicClaim,
    validate_atomic_claims,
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
from incident_assistant.evaluation.source_repair import (
    build_source_repair_candidates,
)
from incident_assistant.evaluation.source_repair_verification import (
    SourceRepairDecision,
    verify_source_repair_candidates,
)


@dataclass
class AtomicRepairWorkflowResult:
    initial_results: list[ReportClaimResult]
    repair_decisions: list[SourceRepairDecision]
    failed_atom_ids: list[str]
    unresolved_atom_ids: list[str]


def run_atomic_repair_workflow(
    client: OpenAI,
    parents: list[ExtractedClaim],
    atoms: list[AtomicClaim],
    sources: dict[str, dict],
) -> AtomicRepairWorkflowResult:
    """Başarısız atomlar için güvenli kaynak önerileri üretir.

    Orijinal atomları ve kaynaklarını değiştirmez.
    """

    # 1. Parent/atom ilişkilerini doğrula.
    validate_atomic_claims(parents, atoms)

    if not atoms:
        return AtomicRepairWorkflowResult(
            initial_results=[],
            repair_decisions=[],
            failed_atom_ids=[],
            unresolved_atom_ids=[],
        )

    # 2. Atomları mevcut Judge sözleşmesine dönüştür.
    claims = [
        ExtractedClaim(
            claim_id=atom.atom_id,
            claim=atom.claim,
            source_ids=list(atom.source_ids),
            claim_type="finding",
        )
        for atom in atoms
    ]

    # 3. Gerçek kaynak kayıtlarını evidence packet'lara bağla.
    packets = build_evidence_packets(
        claims,
        sources,
    )

    # 4. Bütün atomları değerlendir.
    # Burada ilk başarısızlıkta durmuyoruz.
    initial_results = judge_evidence_packets(
        client,
        packets,
    )

    if len(initial_results) != len(atoms):
        raise RuntimeError(
            "Initial atomic evaluation coverage mismatch"
        )

    for atom, result in zip(atoms, initial_results):
        if (
            result.claim_id != atom.atom_id
            or result.claim != atom.claim
            or result.source_ids != atom.source_ids
        ):
            raise RuntimeError(
                "Initial atomic evaluation mismatch"
            )

    # 5. Başarısız atomların tamamını belirle.
    failed_atom_ids = [
        result.claim_id
        for result in initial_results
        if result.judgment.label != "supported"
    ]

    if not failed_atom_ids:
        return AtomicRepairWorkflowResult(
            initial_results=initial_results,
            repair_decisions=[],
            failed_atom_ids=[],
            unresolved_atom_ids=[],
        )

    # 6. Yalnızca parent'ın izin verdiği kaynakları aday yap.
    candidates = build_source_repair_candidates(
        parents,
        atoms,
        failed_atom_ids,
        sources,
    )

    # 7. Her adayı mevcut LLM Judge ile değerlendir.
    repair_decisions = verify_source_repair_candidates(
        client,
        candidates,
    )

    # 8. Eksik, fazla veya tekrarlı kararları reddet.
    candidate_atom_ids = {
        candidate.atom_id
        for candidate in candidates
    }

    decision_ids = [
        decision.atom_id
        for decision in repair_decisions
    ]

    if (
        len(decision_ids) != len(set(decision_ids))
        or set(decision_ids) != candidate_atom_ids
    ):
        raise RuntimeError(
            "Source repair decision coverage mismatch"
        )

    proposed_ids = {
        decision.atom_id
        for decision in repair_decisions
        if decision.status == "proposed"
    }

    # Öneri üretilemeyen veya belirsiz kalan atomlar.
    unresolved_atom_ids = [
        atom_id
        for atom_id in failed_atom_ids
        if atom_id not in proposed_ids
    ]

    return AtomicRepairWorkflowResult(
        initial_results=initial_results,
        repair_decisions=repair_decisions,
        failed_atom_ids=failed_atom_ids,
        unresolved_atom_ids=unresolved_atom_ids,
    )
