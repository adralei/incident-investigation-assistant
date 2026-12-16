
"""Self-healing atomic claims through controlled evidence repair."""

from dataclasses import dataclass

from openai import OpenAI

from incident_assistant.evaluation.atomic_claims import (
    AtomicClaim,
)
from incident_assistant.evaluation.claim_extractor import (
    ExtractedClaim,
)
from incident_assistant.evaluation.atomic_repair_workflow import (
    AtomicRepairWorkflowResult,
    run_atomic_repair_workflow,
)
from incident_assistant.evaluation.controlled_source_repair import (
    ControlledRepairResult,
    execute_controlled_repair,
)
from incident_assistant.evaluation.run_atomic_decomposition import (
    run_decomposition,
)
from incident_assistant.evaluation.repair_diagnostics import (
    describe_unresolved_repairs,
)
from incident_assistant.evaluation.controlled_source_repair import (
    ControlledRepairError,
)


@dataclass
class SelfHealingAtomicResult:
    architecture: str
    parents: list[ExtractedClaim]
    original_atoms: list[AtomicClaim]
    corrected_atoms: list[AtomicClaim]
    workflow: AtomicRepairWorkflowResult
    repair_result: ControlledRepairResult
    decomposition_input_tokens: int
    decomposition_output_tokens: int

    @property
    def repaired_count(self) -> int:
        return len(self.repair_result.applied_sources)

    @property
    def total_judge_tokens(self) -> int:
        initial = sum(
            result.input_tokens + result.output_tokens
            for result in self.workflow.initial_results
        )

        candidates = sum(
            result.input_tokens + result.output_tokens
            for decision in self.workflow.repair_decisions
            for result in decision.candidate_results
        )

        # Düzeltme olmadığında final_results,
        # initial_results ile aynı değerlendirmelerdir.
        # Bu nedenle onları ikinci kez saymıyoruz.
        final = 0

        if self.repair_result.applied_sources:
            final = sum(
                result.input_tokens + result.output_tokens
                for result in self.repair_result.final_results
            )

        return initial + candidates + final

    @property
    def total_tokens(self) -> int:
        return (
            self.decomposition_input_tokens
            + self.decomposition_output_tokens
            + self.total_judge_tokens
        )


def run_self_healing_atomic_pipeline(
    client: OpenAI,
    architecture: str,
    sources: dict[str, dict],
) -> SelfHealingAtomicResult:
    """Raporu ayrıştırır, kaynakları onarır ve doğrular."""

    # 1. LLM ile atomik iddiaları oluştur.
    parents, atoms, input_tokens, output_tokens = (
        run_decomposition(
            client,
            architecture,
        )
    )

    if not parents or not atoms:
        raise ValueError(
            "Self-healing pipeline requires report claims"
        )

    # 2. İlk kanıt değerlendirmesini gerçekleştir.
    # Desteklenmeyen atomlar için aday kaynakları araştır.
    workflow = run_atomic_repair_workflow(
        client,
        parents,
        atoms,
        sources,
    )


    if workflow.unresolved_atom_ids:
        raise ControlledRepairError(
            describe_unresolved_repairs(
                atoms,
                workflow,
            )
        )
    # 3. Yalnızca uygun önerileri kopyalara uygula.
    # Uygulanan düzeltmeleri nihai Judge ile doğrula.
    repair_result = execute_controlled_repair(
        client,
        parents,
        atoms,
        workflow,
        sources,
    )

    # 4. Nihai sonuç sözleşmesini kontrol et.
    if (
        len(repair_result.corrected_atoms) != len(atoms)
        or len(repair_result.final_results) != len(atoms)
    ):
        raise RuntimeError(
            "Final atomic result coverage mismatch"
        )

    for atom, result in zip(
        repair_result.corrected_atoms,
        repair_result.final_results,
    ):
        if (
            result.claim_id != atom.atom_id
            or result.claim != atom.claim
            or result.source_ids != atom.source_ids
            or result.judgment.label != "supported"
        ):
            raise RuntimeError(
                f"Final atomic verification mismatch: "
                f"{atom.atom_id}"
            )

    return SelfHealingAtomicResult(
        architecture=architecture,
        parents=parents,
        original_atoms=atoms,
        corrected_atoms=repair_result.corrected_atoms,
        workflow=workflow,
        repair_result=repair_result,
        decomposition_input_tokens=input_tokens,
        decomposition_output_tokens=output_tokens,
    )
