
from dataclasses import dataclass

from incident_assistant.evaluation.role_aware_evaluation_store import (
    RoleAwareEvaluationSnapshot,
    load_role_aware_evaluation,
)


@dataclass(frozen=True)
class RoleAwareComparison:
    """Aynı protokolle doğrulanmış iki mimarinin karşılaştırması."""

    single: RoleAwareEvaluationSnapshot
    multi: RoleAwareEvaluationSnapshot

    atomic_claim_delta: int
    factual_delta: int
    epistemic_delta: int
    repair_delta: int
    token_delta: int

    token_change_percent: float | None

    single_tokens_per_atom: float
    multi_tokens_per_atom: float

    single_repair_rate: float | None
    multi_repair_rate: float | None

    @property
    def token_savings(self) -> int:
        """Pozitifse Multi-Agent daha az token kullanmıştır."""
        return -self.token_delta


def _repair_rate(
    repaired_atoms: int,
    factual_count: int,
) -> float | None:
    """Factual atomların ne kadarı kaynak onarımı gerektirdi?"""

    if factual_count == 0:
        return None

    return repaired_atoms / factual_count


def compare_role_aware_evaluations(
    single: RoleAwareEvaluationSnapshot,
    multi: RoleAwareEvaluationSnapshot,
) -> RoleAwareComparison:
    """İki Role-Aware snapshot'ı tutarlı biçimde karşılaştırır.

    Delta = Multi-Agent - Single-Agent.

    Başarı statüsü her iki tarafta da zorunludur.
    Bu karşılaştırma tek başına mimari üstünlük kanıtlamaz.
    """

    if (
        single.architecture != "single_agent"
        or multi.architecture != "multi_agent"
    ):
        raise ValueError(
            "Role-aware comparison requires "
            "single_agent and multi_agent"
        )

    if single.schema_version != multi.schema_version:
        raise ValueError(
            "Role-aware schema version mismatch"
        )

    if single.model != multi.model:
        raise ValueError(
            "Role-aware model mismatch"
        )

    if (
        single.status != "role_aware_verified"
        or multi.status != "role_aware_verified"
    ):
        raise ValueError(
            "Only verified evaluations can be compared"
        )

    single_parent_ids = {
        atom.parent_claim_id
        for atom in single.atoms
    }

    multi_parent_ids = {
        atom.parent_claim_id
        for atom in multi.atoms
    }

    if single_parent_ids != multi_parent_ids:
        raise ValueError(
            "Parent finding coverage mismatch"
        )

    token_delta = (
        multi.total_tokens
        - single.total_tokens
    )

    if single.total_tokens == 0:
        token_change_percent = None
    else:
        token_change_percent = (
            token_delta
            / single.total_tokens
            * 100
        )

    return RoleAwareComparison(
        single=single,
        multi=multi,

        atomic_claim_delta=(
            multi.atomic_claims
            - single.atomic_claims
        ),

        factual_delta=(
            multi.factual_count
            - single.factual_count
        ),

        epistemic_delta=(
            multi.epistemic_count
            - single.epistemic_count
        ),

        repair_delta=(
            multi.repaired_atoms
            - single.repaired_atoms
        ),

        token_delta=token_delta,
        token_change_percent=token_change_percent,

        single_tokens_per_atom=(
            single.total_tokens
            / single.atomic_claims
        ),

        multi_tokens_per_atom=(
            multi.total_tokens
            / multi.atomic_claims
        ),

        single_repair_rate=_repair_rate(
            single.repaired_atoms,
            single.factual_count,
        ),

        multi_repair_rate=_repair_rate(
            multi.repaired_atoms,
            multi.factual_count,
        ),
    )


def load_role_aware_comparison(
    output_dir=None,
) -> RoleAwareComparison:
    """Kaydedilmiş iki Role-Aware sonucu yükleyip karşılaştırır."""

    single = load_role_aware_evaluation(
        "single_agent",
        output_dir,
    )

    multi = load_role_aware_evaluation(
        "multi_agent",
        output_dir,
    )

    return compare_role_aware_evaluations(
        single,
        multi,
    )
