
from dataclasses import dataclass

from openai import OpenAI

from incident_assistant.evaluation.atomic_claims import (
    AtomicClaim,
    validate_atomic_claims,
)
from incident_assistant.evaluation.atomic_claim_roles import (
    AtomicClaimRoleBatch,
    partition_atomic_claims,
)
from incident_assistant.evaluation.atomic_repair_workflow import (
    AtomicRepairWorkflowResult,
    run_atomic_repair_workflow,
)
from incident_assistant.evaluation.claim_extractor import (
    ExtractedClaim,
)
from incident_assistant.evaluation.controlled_source_repair import (
    ControlledRepairResult,
    execute_controlled_repair,
)
from incident_assistant.evaluation.epistemic_claim_validator import (
    EpistemicJudgmentBatch,
    validate_epistemic_claims,
)

from incident_assistant.evaluation.controlled_source_repair import (
    ControlledRepairError,
)

from incident_assistant.evaluation.repair_diagnostics import (
    describe_unresolved_repairs,
)
class RoleAwareRepairFailure(ControlledRepairError):
    """Çözülemeyen kaynak onarımının diagnostik bağlamı."""

    def __init__(
        self,
        parents: list[ExtractedClaim],
        atoms: list[AtomicClaim],
        roles: AtomicClaimRoleBatch,
        workflow: AtomicRepairWorkflowResult,
    ):
        self.parents = parents
        self.atoms = atoms
        self.roles = roles
        self.workflow = workflow

        super().__init__(
            describe_unresolved_repairs(
                atoms,
                workflow,
            )
        )
@dataclass
class RoleAwareVerificationResult:
    """Her atomun uygun mekanizmayla doğrulandığı sonuç."""

    corrected_atoms: list[AtomicClaim]
    factual_workflow: AtomicRepairWorkflowResult | None
    factual_repair: ControlledRepairResult | None
    epistemic_batch: EpistemicJudgmentBatch
    factual_count: int
    epistemic_count: int
    epistemic_input_tokens: int
    epistemic_output_tokens: int

    @property
    def epistemic_tokens(self) -> int:
        return (
            self.epistemic_input_tokens
            + self.epistemic_output_tokens
        )


def run_role_aware_verification(
    client: OpenAI,
    parents: list[ExtractedClaim],
    atoms: list[AtomicClaim],
    roles: AtomicClaimRoleBatch,
    sources: dict[str, dict],
) -> RoleAwareVerificationResult:
    """Atomları rollerine uygun şekilde doğrular.

    Factual atomlar Evidence Judge + Source Repair,
    epistemik atomlar Epistemic Validator kullanır.

    Herhangi bir doğrulama başarısızsa sonuç döndürmez.
    """

    factual_atoms, epistemic_atoms = partition_atomic_claims(
        parents,
        atoms,
        roles,
    )

    if not parents or not atoms:
        raise ValueError(
            "Role-aware verification requires atomic claims"
        )

    factual_workflow = None
    factual_repair = None
    corrected_factual = []

    # 1. Factual atomların kaynaklarını doğrula.
    if factual_atoms:
        factual_parent_ids = {
            atom.parent_claim_id
            for atom in factual_atoms
        }

        factual_parents = [
            parent
            for parent in parents
            if parent.claim_id in factual_parent_ids
        ]

        factual_workflow = run_atomic_repair_workflow(
            client,
            factual_parents,
            factual_atoms,
            sources,
        )


        if factual_workflow.unresolved_atom_ids:
            raise RoleAwareRepairFailure(
                parents=parents,
                atoms=atoms,
                roles=roles,
                workflow=factual_workflow,
            )

        factual_repair = execute_controlled_repair(
            client,
            factual_parents,
            factual_atoms,
            factual_workflow,
            sources,
        )

        corrected_factual = factual_repair.corrected_atoms

        # 2. Factual doğrulamanın bütün atomları
        # kapsadığından ve kaynak desteğinin
        # gerçekten onaylandığından emin ol.
        expected_ids = {
            atom.atom_id for atom in factual_atoms
        }

        corrected_ids = [
            atom.atom_id for atom in corrected_factual
        ]

        result_map = {
            item.claim_id: item
            for item in factual_repair.final_results
        }

        if (
            len(corrected_ids) != len(set(corrected_ids))
            or set(corrected_ids) != expected_ids
            or len(result_map) != len(
                factual_repair.final_results
            )
            or set(result_map) != expected_ids
        ):
            raise RuntimeError(
                "Factual verification coverage mismatch"
            )

        for atom in corrected_factual:
            result = result_map[atom.atom_id]

            if (
                result.claim != atom.claim
                or result.source_ids != atom.source_ids
                or result.judgment.label != "supported"
            ):
                raise RuntimeError(
                    "Factual verification mismatch: "
                    f"{atom.atom_id}"
                )

    # 3. Epistemik atomları ayrı doğrula.
    # Validator, rol kapsamını da tekrar kontrol eder.
    (
        epistemic_batch,
        epistemic_input_tokens,
        epistemic_output_tokens,
    ) = validate_epistemic_claims(
        client,
        parents,
        atoms,
        roles,
        sources,
    )

    # 4. Her epistemik atom için geçerli karar zorunlu.
    epistemic_ids = {
        atom.atom_id for atom in epistemic_atoms
    }

    epistemic_results = {
        item.atom_id: item
        for item in epistemic_batch.judgments
    }

    if (
        len(epistemic_results) != len(
            epistemic_batch.judgments
        )
        or set(epistemic_results) != epistemic_ids
        or any(
            item.status != "valid"
            or not (
                item.reasoning_valid
                and item.context_consistent
                and item.no_unwarranted_certainty
            )
            for item in epistemic_batch.judgments
        )
    ):
        raise RuntimeError(
            "Epistemic verification coverage mismatch"
        )

    # 5. Düzeltilmiş factual atomları orijinal
    # atomik sıralamaya geri yerleştir.
    corrected_map = {
        atom.atom_id: atom
        for atom in corrected_factual
    }

    final_atoms = [
        corrected_map[atom.atom_id]
        if atom.atom_id in corrected_map
        else atom.model_copy(deep=True)
        for atom in atoms
    ]

    # 6. Parent-child yapısının hâlâ geçerli
    # olduğundan emin ol.
    validate_atomic_claims(parents, final_atoms)

    return RoleAwareVerificationResult(
        corrected_atoms=final_atoms,
        factual_workflow=factual_workflow,
        factual_repair=factual_repair,
        epistemic_batch=epistemic_batch,
        factual_count=len(factual_atoms),
        epistemic_count=len(epistemic_atoms),
        epistemic_input_tokens=epistemic_input_tokens,
        epistemic_output_tokens=epistemic_output_tokens,
    )
