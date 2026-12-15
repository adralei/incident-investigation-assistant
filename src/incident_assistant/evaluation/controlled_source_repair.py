
from dataclasses import dataclass

from openai import OpenAI

from incident_assistant.evaluation.atomic_claims import (
    AtomicClaim,
    validate_atomic_claims,
)
from incident_assistant.evaluation.claim_extractor import (
    ExtractedClaim,
)
from incident_assistant.evaluation.atomic_repair_workflow import (
    AtomicRepairWorkflowResult,
)
from incident_assistant.evaluation.atomic_evidence_verification import (
    verify_atomic_evidence,
)
from incident_assistant.evaluation.report_claim_judge import (
    ReportClaimResult,
)


class ControlledRepairError(ValueError):
    """Kaynak düzeltmesi güvenli şekilde uygulanamadı."""


@dataclass
class ControlledRepairResult:
    corrected_atoms: list[AtomicClaim]
    final_results: list[ReportClaimResult]
    applied_sources: dict[str, str]


def apply_controlled_repairs(
    parents: list[ExtractedClaim],
    atoms: list[AtomicClaim],
    workflow: AtomicRepairWorkflowResult,
    sources: dict[str, dict],
) -> tuple[list[AtomicClaim], dict[str, str]]:
    """Yalnızca kanıtlanmış tekil önerileri kopyalara uygular."""

    validate_atomic_claims(parents, atoms)

    parent_map = {
        parent.claim_id: parent
        for parent in parents
    }
    atom_map = {
        atom.atom_id: atom
        for atom in atoms
    }

    # Workflow sonucunun orijinal atomlarla tutarlılığı.
    results = workflow.initial_results

    if [r.claim_id for r in results] != [
        atom.atom_id for atom in atoms
    ]:
        raise ControlledRepairError(
            "Initial evaluation coverage mismatch"
        )

    for atom, result in zip(atoms, results):
        if (
            result.claim != atom.claim
            or result.source_ids != atom.source_ids
        ):
            raise ControlledRepairError(
                f"Initial evaluation mismatch: {atom.atom_id}"
            )

    actual_failed = [
        r.claim_id
        for r in results
        if r.judgment.label != "supported"
    ]

    if actual_failed != workflow.failed_atom_ids:
        raise ControlledRepairError(
            "Failed atom list mismatch"
        )

    if workflow.unresolved_atom_ids:
        raise ControlledRepairError(
            "Unresolved atomic repairs: "
            f"{workflow.unresolved_atom_ids}"
        )

    decisions = workflow.repair_decisions
    decision_map = {
        decision.atom_id: decision
        for decision in decisions
    }

    if (
        len(decision_map) != len(decisions)
        or set(decision_map) != set(actual_failed)
    ):
        raise ControlledRepairError(
            "Repair decision coverage mismatch"
        )

    corrected_atoms = [
        atom.model_copy(deep=True)
        for atom in atoms
    ]
    applied_sources = {}

    for corrected in corrected_atoms:
        decision = decision_map.get(corrected.atom_id)

        if decision is None:
            continue

        selected = decision.selected_source_id
        parent = parent_map[corrected.parent_claim_id]

        if (
            decision.status != "proposed"
            or selected is None
        ):
            raise ControlledRepairError(
                f"Repair not approved: {corrected.atom_id}"
            )

        if (
            selected not in parent.source_ids
            or selected not in sources
            or selected in corrected.source_ids
        ):
            raise ControlledRepairError(
                f"Invalid repair source: {corrected.atom_id}"
            )

        # Aday Judge sonuçları arasında tam olarak bir
        # supported kaynak olmalı ve seçilen kaynak bu olmalı.
        supported = [
            result
            for result in decision.candidate_results
            if result.judgment.label == "supported"
        ]

        if (
            len(supported) != 1
            or supported[0].source_ids != [selected]
            or supported[0].claim != corrected.claim
        ):
            raise ControlledRepairError(
                f"Unverified repair proposal: "
                f"{corrected.atom_id}"
            )

        corrected.source_ids = [selected]
        applied_sources[corrected.atom_id] = selected

    validate_atomic_claims(parents, corrected_atoms)

    return corrected_atoms, applied_sources


def execute_controlled_repair(
    client: OpenAI,
    parents: list[ExtractedClaim],
    atoms: list[AtomicClaim],
    workflow: AtomicRepairWorkflowResult,
    sources: dict[str, dict],
) -> ControlledRepairResult:
    """Düzeltmeleri uygular ve nihai kanıt doğrulaması yapar."""

    corrected_atoms, applied_sources = (
        apply_controlled_repairs(
            parents,
            atoms,
            workflow,
            sources,
        )
    )

    if not applied_sources:
        # Değişiklik yoksa mevcut başarılı kararları kullan.
        return ControlledRepairResult(
            corrected_atoms=corrected_atoms,
            final_results=workflow.initial_results,
            applied_sources={},
        )

    # Nihai doğrulama başarısızsa hata yükseltilir.
    # Onaylanmamış sonuç döndürülmez.
    final_results = verify_atomic_evidence(
        client,
        corrected_atoms,
        sources,
    )

    return ControlledRepairResult(
        corrected_atoms=corrected_atoms,
        final_results=final_results,
        applied_sources=applied_sources,
    )
