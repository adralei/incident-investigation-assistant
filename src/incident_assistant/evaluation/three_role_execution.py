
from dataclasses import dataclass
from typing import Callable

from incident_assistant.evaluation.atomic_claims import (
    AtomicClaim,
)
from incident_assistant.evaluation.atomic_claim_roles import (
    AtomicClaimRoleBatch,
)
from incident_assistant.evaluation.claim_extractor import (
    ExtractedClaim,
)
from incident_assistant.evaluation.controlled_source_repair import (
    ControlledRepairResult,
)
from incident_assistant.evaluation.epistemic_claim_validator import (
    EpistemicJudgmentBatch,
)
from incident_assistant.evaluation.evidence_absence_claims import (
    EvidenceAbsenceClaim,
)
from incident_assistant.evaluation.three_role_preflight import (
    ThreeRolePreflightResult,
    run_three_role_preflight,
)
from incident_assistant.evaluation.three_role_verified_integration import (
    VerifiedThreeRoleResult,
    integrate_verified_three_role_results,
)


class ThreeRoleExecutionError(ValueError):
    """Three-Role yürütme sözleşmesi sağlanmadı."""


FactualRunner = Callable[
    [list[ExtractedClaim], list[AtomicClaim], dict],
    ControlledRepairResult,
]

EpistemicRunner = Callable[
    [list[ExtractedClaim], list[AtomicClaim], dict],
    EpistemicJudgmentBatch,
]


@dataclass(frozen=True)
class ThreeRoleExecutionResult:
    preflight: ThreeRolePreflightResult
    integration: VerifiedThreeRoleResult

    @property
    def total_verified(self) -> int:
        return self.integration.total_verified

    @property
    def corrected_atoms(self) -> tuple[AtomicClaim, ...]:
        return self.integration.corrected_atoms

    @property
    def status(self) -> str:
        return self.integration.status


def run_three_role_execution(
    parents: list[ExtractedClaim],
    atoms: list[AtomicClaim],
    roles: AtomicClaimRoleBatch,
    sources: dict[str, dict],
    *,
    factual_runner: FactualRunner | None,
    epistemic_runner: EpistemicRunner | None,
    absence_claims: dict[str, EvidenceAbsenceClaim],
    scope_quotes: dict[str, str],
) -> ThreeRoleExecutionResult:
    """Preflight -> doğrulama -> entegrasyon sırasını yürütür.

    Runner fonksiyonları doğrulama nesnelerini döndürür.
    Bu fonksiyon doğrulama statüsü uydurmaz.

    Başarısızlıkta exception yayılır.
    Kısmi başarı sonucu döndürülmez.
    """

    # 1. Hiçbir doğrulama runner'ını çalıştırmadan
    # önce bütün deterministik kontroller.
    preflight = run_three_role_preflight(
        parents=parents,
        atoms=atoms,
        roles=roles,
        sources=sources,
        absence_claims=absence_claims,
        scope_quotes=scope_quotes,
    )

    # 2. Yalnızca gerekli doğrulama kolları için
    # runner bulunmasını zorunlu tut.
    if (
        preflight.requires_factual_verification
        and factual_runner is None
    ):
        raise ThreeRoleExecutionError(
            "Missing factual verification runner"
        )

    if (
        preflight.requires_epistemic_verification
        and epistemic_runner is None
    ):
        raise ThreeRoleExecutionError(
            "Missing epistemic verification runner"
        )

    factual_result = None
    epistemic_result = None

    # 3. Factual doğrulama ve gerekirse kaynak onarımı.
    if preflight.requires_factual_verification:
        factual_result = factual_runner(
            parents,
            list(preflight.factual_atoms),
            sources,
        )

    # 4. Epistemic doğrulama.
    if preflight.requires_epistemic_verification:
        epistemic_result = epistemic_runner(
            parents,
            list(preflight.epistemic_atoms),
            sources,
        )

    # 5. Önceki adımda geliştirdiğimiz adapter'lar
    # üzerinden nihai karar ve kaynak bütünlüğü.
    integration = integrate_verified_three_role_results(
        parents=parents,
        atoms=atoms,
        roles=roles,
        sources=sources,
        factual_repair=factual_result,
        epistemic_batch=epistemic_result,
        absence_claims=absence_claims,
        scope_quotes=scope_quotes,
    )

    if integration.total_verified != preflight.total_atoms:
        raise ThreeRoleExecutionError(
            "Execution and preflight coverage mismatch"
        )

    return ThreeRoleExecutionResult(
        preflight=preflight,
        integration=integration,
    )
