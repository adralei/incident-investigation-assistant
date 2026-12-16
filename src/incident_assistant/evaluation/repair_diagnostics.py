
from incident_assistant.evaluation.atomic_claims import AtomicClaim
from incident_assistant.evaluation.atomic_repair_workflow import (
    AtomicRepairWorkflowResult,
)


def describe_unresolved_repairs(
    atoms: list[AtomicClaim],
    workflow: AtomicRepairWorkflowResult,
) -> str:
    """Çözülemeyen kaynak eşleşmelerini açıklayan rapor."""

    atom_map = {
        atom.atom_id: atom
        for atom in atoms
    }

    decision_map = {
        decision.atom_id: decision
        for decision in workflow.repair_decisions
    }

    initial_map = {
        result.claim_id: result
        for result in workflow.initial_results
    }

    lines = ["Unresolved atomic repairs:"]

    for atom_id in workflow.unresolved_atom_ids:
        atom = atom_map.get(atom_id)

        if atom is None:
            lines.append(f"\n- {atom_id}: Unknown atom")
            continue

        lines.extend([
            f"\n- Atom ID: {atom.atom_id}",
            f"  Parent: {atom.parent_claim_id}",
            f"  Claim: {atom.claim}",
            f"  Current sources: {atom.source_ids}",
        ])

        initial = initial_map.get(atom_id)

        if initial is not None:
            lines.extend([
                f"  Initial judgment: {initial.judgment.label}",
                f"  Initial explanation: "
                f"{initial.judgment.explanation}",
            ])

        decision = decision_map.get(atom_id)

        if decision is None:
            lines.append(
                "  Repair decision: No candidates available"
            )
            continue

        lines.append(
            f"  Repair decision: {decision.status}"
        )

        for candidate in decision.candidate_results:
            lines.extend([
                f"  Candidate sources: {candidate.source_ids}",
                f"  Candidate judgment: "
                f"{candidate.judgment.label}",
                f"  Candidate explanation: "
                f"{candidate.judgment.explanation}",
            ])

    return "\n".join(lines)
