
from pydantic import BaseModel, ConfigDict, Field

from incident_assistant.evaluation.dual_evaluation_store import (
    DualEvaluationSnapshot,
    load_dual_evaluation,
)


class ArchitectureMetrics(BaseModel):
    """Bir mimarinin kayıtlı değerlendirme metrikleri."""

    model_config = ConfigDict(
        extra="forbid",
        strict=True,
    )

    architecture: str
    original_findings: int = Field(ge=1)
    atomic_claims: int = Field(ge=1)
    initially_failed: int = Field(ge=0)
    repaired_atoms: int = Field(ge=0)
    semantic_passed: int = Field(ge=0)

    initial_failure_rate: float = Field(ge=0, le=1)
    repair_rate: float | None

    decomposition_tokens: int = Field(ge=0)
    evidence_tokens: int = Field(ge=0)
    semantic_tokens: int = Field(ge=0)
    total_tokens: int = Field(ge=0)


class DualEvaluationComparison(BaseModel):
    """Single-Agent / Multi-Agent karşılaştırması."""

    model_config = ConfigDict(
        extra="forbid",
        strict=True,
    )

    single: ArchitectureMetrics
    multi: ArchitectureMetrics

    atomic_claim_delta: int
    initial_failure_rate_delta: float
    repair_rate_delta: float | None
    total_token_delta: int


def extract_architecture_metrics(
    snapshot: DualEvaluationSnapshot,
) -> ArchitectureMetrics:
    """JSON snapshot'ından tutarlı metrikler üretir."""

    if snapshot.atomic_claims != len(snapshot.atoms):
        raise ValueError("Atomic claim count mismatch")

    if snapshot.original_findings != len(snapshot.semantics):
        raise ValueError("Semantic count mismatch")

    atom_ids = [atom.atom_id for atom in snapshot.atoms]

    if len(atom_ids) != len(set(atom_ids)):
        raise ValueError("Duplicate snapshot atom IDs")

    semantic_ids = [
        item.parent_claim_id
        for item in snapshot.semantics
    ]

    if len(semantic_ids) != len(set(semantic_ids)):
        raise ValueError("Duplicate semantic parent IDs")

    if set(atom.parent_claim_id for atom in snapshot.atoms) != set(
        semantic_ids
    ):
        raise ValueError("Atomic parent coverage mismatch")

    if not all(
        item.verdict == "preserved"
        and item.no_hallucination
        and item.no_omission
        and item.no_meaning_drift
        for item in snapshot.semantics
    ):
        raise ValueError("Semantic verification mismatch")

    if (
        snapshot.initially_failed > snapshot.atomic_claims
        or snapshot.repaired_atoms > snapshot.initially_failed
        or snapshot.repaired_atoms != len(snapshot.applied_sources)
    ):
        raise ValueError("Invalid repair metrics")

    if (
        snapshot.decomposition_tokens
        + snapshot.evidence_tokens
        + snapshot.semantic_tokens
        != snapshot.total_tokens
    ):
        raise ValueError("Token total mismatch")

    changed_sources = {
        atom.atom_id: atom.final_source_ids[0]
        for atom in snapshot.atoms
        if atom.original_source_ids != atom.final_source_ids
        and len(atom.final_source_ids) == 1
    }

    if changed_sources != snapshot.applied_sources:
        raise ValueError("Applied source repair mismatch")

    initial_failure_rate = (
        snapshot.initially_failed / snapshot.atomic_claims
    )

    # Başarısız iddia yoksa repair rate tanımsızdır.
    repair_rate = (
        snapshot.repaired_atoms / snapshot.initially_failed
        if snapshot.initially_failed > 0
        else None
    )

    return ArchitectureMetrics(
        architecture=snapshot.architecture,
        original_findings=snapshot.original_findings,
        atomic_claims=snapshot.atomic_claims,
        initially_failed=snapshot.initially_failed,
        repaired_atoms=snapshot.repaired_atoms,
        semantic_passed=len(snapshot.semantics),
        initial_failure_rate=initial_failure_rate,
        repair_rate=repair_rate,
        decomposition_tokens=snapshot.decomposition_tokens,
        evidence_tokens=snapshot.evidence_tokens,
        semantic_tokens=snapshot.semantic_tokens,
        total_tokens=snapshot.total_tokens,
    )


def compare_dual_evaluations(
    single: DualEvaluationSnapshot,
    multi: DualEvaluationSnapshot,
) -> DualEvaluationComparison:
    """İki mimarinin doğrulanmış kayıtlarını karşılaştırır."""

    if single.architecture != "single_agent":
        raise ValueError("Expected single_agent snapshot")

    if multi.architecture != "multi_agent":
        raise ValueError("Expected multi_agent snapshot")

    single_metrics = extract_architecture_metrics(single)
    multi_metrics = extract_architecture_metrics(multi)

    repair_delta = None

    if (
        single_metrics.repair_rate is not None
        and multi_metrics.repair_rate is not None
    ):
        repair_delta = (
            multi_metrics.repair_rate
            - single_metrics.repair_rate
        )

    return DualEvaluationComparison(
        single=single_metrics,
        multi=multi_metrics,
        atomic_claim_delta=(
            multi_metrics.atomic_claims
            - single_metrics.atomic_claims
        ),
        initial_failure_rate_delta=(
            multi_metrics.initial_failure_rate
            - single_metrics.initial_failure_rate
        ),
        repair_rate_delta=repair_delta,
        total_token_delta=(
            multi_metrics.total_tokens
            - single_metrics.total_tokens
        ),
    )


def compare_saved_dual_evaluations():
    """Kaydedilmiş iki JSON sonucunu karşılaştırır."""

    single = load_dual_evaluation("single_agent")
    multi = load_dual_evaluation("multi_agent")

    return compare_dual_evaluations(single, multi)
