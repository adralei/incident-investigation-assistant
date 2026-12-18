
from dataclasses import dataclass

from openai import OpenAI

from incident_assistant.evaluation.atomic_claims import (
    AtomicClaim,
    validate_atomic_claims,
)
from incident_assistant.evaluation.atomic_claim_roles import (
    AtomicClaimRoleBatch,
)
from incident_assistant.evaluation.claim_extractor import (
    ExtractedClaim,
)
from incident_assistant.evaluation.epistemic_claim_validator import (
    EpistemicJudgmentBatch,
)
from incident_assistant.evaluation.llm_claim_role_classifier import (
    classify_atomic_claim_roles,
)
from incident_assistant.evaluation.llm_semantic_judge import (
    judge_semantic_preservation,
)
from incident_assistant.evaluation.role_aware_verification import (
    RoleAwareVerificationResult,
    run_role_aware_verification,
)
from incident_assistant.evaluation.run_atomic_decomposition import (
    run_decomposition,
)
from incident_assistant.evaluation.semantic_preservation import (
    SemanticPreservationBatch,
)


@dataclass
class RoleAwareDualResult:
    architecture: str
    parents: list[ExtractedClaim]
    original_atoms: list[AtomicClaim]
    corrected_atoms: list[AtomicClaim]

    role_batch: AtomicClaimRoleBatch
    verification: RoleAwareVerificationResult
    semantic_batch: SemanticPreservationBatch

    decomposition_input_tokens: int
    decomposition_output_tokens: int
    classification_input_tokens: int
    classification_output_tokens: int
    semantic_input_tokens: int
    semantic_output_tokens: int

    @property
    def factual_count(self) -> int:
        return self.verification.factual_count

    @property
    def epistemic_count(self) -> int:
        return self.verification.epistemic_count

    @property
    def decomposition_tokens(self) -> int:
        return (
            self.decomposition_input_tokens
            + self.decomposition_output_tokens
        )

    @property
    def classification_tokens(self) -> int:
        return (
            self.classification_input_tokens
            + self.classification_output_tokens
        )

    @property
    def factual_verification_tokens(self) -> int:
        workflow = self.verification.factual_workflow
        repair = self.verification.factual_repair

        if workflow is None:
            return 0

        initial = sum(
            item.input_tokens + item.output_tokens
            for item in workflow.initial_results
        )

        candidates = sum(
            item.input_tokens + item.output_tokens
            for decision in workflow.repair_decisions
            for item in decision.candidate_results
        )

        final = 0

        # Kontrollü kaynak düzeltmesi uygulandıysa,
        # bütün factual atomlar yeniden doğrulanır.
        if repair is not None and repair.applied_sources:
            final = sum(
                item.input_tokens + item.output_tokens
                for item in repair.final_results
            )

        return initial + candidates + final

    @property
    def epistemic_tokens(self) -> int:
        return self.verification.epistemic_tokens

    @property
    def semantic_tokens(self) -> int:
        return (
            self.semantic_input_tokens
            + self.semantic_output_tokens
        )

    @property
    def total_tokens(self) -> int:
        return (
            self.decomposition_tokens
            + self.classification_tokens
            + self.factual_verification_tokens
            + self.epistemic_tokens
            + self.semantic_tokens
        )


def run_role_aware_dual_pipeline(
    client: OpenAI,
    architecture: str,
    sources: dict[str, dict],
) -> RoleAwareDualResult:
    """Bütün iddia türlerini uygun mekanizmalarla doğrular."""

    # 1. Rapor bulgularını atomik iddialara ayır.
    (
        parents,
        atoms,
        decomposition_input_tokens,
        decomposition_output_tokens,
    ) = run_decomposition(client, architecture)

    if not parents or not atoms:
        raise ValueError(
            "Role-aware pipeline requires report claims"
        )

    validate_atomic_claims(parents, atoms)

    # 2. Her atomun doğrulama rolünü belirle.
    (
        role_batch,
        classification_input_tokens,
        classification_output_tokens,
    ) = classify_atomic_claim_roles(
        client,
        parents,
        atoms,
    )

    # 3. Factual ve epistemik atomları doğrula.
    verification = run_role_aware_verification(
        client,
        parents,
        atoms,
        role_batch,
        sources,
    )

    corrected_atoms = verification.corrected_atoms

    # 4. Nihai atomların kimlikleri ve metinleri
    # orijinal ayrıştırmayla aynı kalmalı.
    if len(corrected_atoms) != len(atoms):
        raise RuntimeError(
            "Role-aware atomic coverage mismatch"
        )

    for original, corrected in zip(
        atoms,
        corrected_atoms,
    ):
        if (
            original.atom_id != corrected.atom_id
            or original.parent_claim_id
            != corrected.parent_claim_id
            or original.claim != corrected.claim
        ):
            raise RuntimeError(
                "Role-aware atomic identity mismatch"
            )

    validate_atomic_claims(
        parents,
        corrected_atoms,
    )

    # 5. Orijinal parent anlamı korunmuş mu?
    (
        semantic_batch,
        semantic_input_tokens,
        semantic_output_tokens,
    ) = judge_semantic_preservation(
        client,
        parents,
        corrected_atoms,
    )

    # Semantic Judge başarısızsa exception yükseltir.
    # Bu nedenle onaylanmış sonuç oluşturulmaz.
    return RoleAwareDualResult(
        architecture=architecture,
        parents=parents,
        original_atoms=atoms,
        corrected_atoms=corrected_atoms,
        role_batch=role_batch,
        verification=verification,
        semantic_batch=semantic_batch,
        decomposition_input_tokens=decomposition_input_tokens,
        decomposition_output_tokens=decomposition_output_tokens,
        classification_input_tokens=classification_input_tokens,
        classification_output_tokens=classification_output_tokens,
        semantic_input_tokens=semantic_input_tokens,
        semantic_output_tokens=semantic_output_tokens,
    )
