
from dataclasses import dataclass

from incident_assistant.evaluation.atomic_claims import (
    AtomicClaim,
)
from incident_assistant.evaluation.atomic_claim_roles import (
    AtomicClaimRoleBatch,
)
from incident_assistant.evaluation.claim_extractor import (
    ExtractedClaim,
)
from incident_assistant.evaluation.evidence_absence_claims import (
    EvidenceAbsenceClaim,
)
from incident_assistant.evaluation.llm_semantic_judge import (
    judge_semantic_preservation,
)
from incident_assistant.evaluation.three_role_execution import (
    ThreeRoleExecutionResult,
    run_three_role_execution,
)
from incident_assistant.evaluation.three_role_live_runners import (
    LiveVerificationRunners,
    create_live_verification_runners,
)


class ThreeRoleSemanticError(ValueError):
    """Three-Role semantik doğrulaması başarısız."""


@dataclass(frozen=True)
class ThreeRoleSemanticResult:
    execution: ThreeRoleExecutionResult
    runners: LiveVerificationRunners
    semantic_batch: object
    semantic_input_tokens: int
    semantic_output_tokens: int

    @property
    def semantic_tokens(self) -> int:
        return (
            self.semantic_input_tokens
            + self.semantic_output_tokens
        )

    @property
    def total_verified(self) -> int:
        return self.execution.total_verified

    @property
    def corrected_atoms(self) -> tuple[AtomicClaim, ...]:
        return self.execution.corrected_atoms

    @property
    def status(self) -> str:
        return "three_role_semantically_verified"


def _require_semantic_preservation(
    parents: list[ExtractedClaim],
    semantic_batch,
) -> None:
    """Her parent için eksiksiz ve olumlu karar zorunlu."""

    expected_ids = [
        parent.claim_id
        for parent in parents
    ]

    if (
        not expected_ids
        or len(expected_ids) != len(set(expected_ids))
    ):
        raise ThreeRoleSemanticError(
            "Invalid parent coverage"
        )

    judgments = semantic_batch.judgments

    actual_ids = [
        item.parent_claim_id
        for item in judgments
    ]

    if (
        len(actual_ids) != len(set(actual_ids))
        or set(actual_ids) != set(expected_ids)
    ):
        raise ThreeRoleSemanticError(
            "Semantic parent coverage mismatch"
        )

    for judgment in judgments:
        if not (
            judgment.verdict == "preserved"
            and judgment.no_hallucination is True
            and judgment.no_omission is True
            and judgment.no_meaning_drift is True
        ):
            raise ThreeRoleSemanticError(
                "Semantic preservation failed: "
                f"{judgment.parent_claim_id}"
            )


def run_three_role_semantic_pipeline(
    client,
    parents: list[ExtractedClaim],
    atoms: list[AtomicClaim],
    roles: AtomicClaimRoleBatch,
    sources: dict[str, dict],
    *,
    absence_claims: dict[str, EvidenceAbsenceClaim],
    scope_quotes: dict[str, str],
) -> ThreeRoleSemanticResult:
    """Gerçek doğrulama kollarını semantik kontrolle birleştir.

    Sıra:
    1. Live runner'ları oluştur.
    2. Preflight ve üç kollu doğrulama.
    3. Nihai atomlar üzerinde semantic judge.
    4. Parent kapsamı ve anlam korunumu kontrolü.

    Herhangi bir aşama başarısız olursa sonuç dönmez.
    """

    runners = create_live_verification_runners(
        client,
        roles,
    )

    execution = run_three_role_execution(
        parents=parents,
        atoms=atoms,
        roles=roles,
        sources=sources,
        factual_runner=runners.factual_runner,
        epistemic_runner=runners.epistemic_runner,
        absence_claims=absence_claims,
        scope_quotes=scope_quotes,
    )

    corrected_atoms = list(
        execution.corrected_atoms
    )

    if len(corrected_atoms) != len(atoms):
        raise ThreeRoleSemanticError(
            "Corrected atomic claim coverage mismatch"
        )

    semantic_batch, input_tokens, output_tokens = (
        judge_semantic_preservation(
            client,
            parents,
            corrected_atoms,
        )
    )

    _require_semantic_preservation(
        parents,
        semantic_batch,
    )

    return ThreeRoleSemanticResult(
        execution=execution,
        runners=runners,
        semantic_batch=semantic_batch,
        semantic_input_tokens=input_tokens,
        semantic_output_tokens=output_tokens,
    )
