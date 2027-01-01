
from dataclasses import dataclass
from pathlib import Path

from incident_assistant.evaluation.run_atomic_decomposition import (
    run_decomposition,
)
from incident_assistant.evaluation.llm_claim_role_classifier import (
    classify_atomic_claim_roles,
)
from incident_assistant.evaluation.three_role_input_preparation import (
    prepare_three_role_inputs,
)
from incident_assistant.evaluation.three_role_semantic_pipeline import (
    run_three_role_semantic_pipeline,
)
from incident_assistant.evaluation.three_role_evaluation_store import (
    build_three_role_snapshot,
    save_three_role_evaluation,
)
from incident_assistant.evidence.evidence_support import (
    collect_evidence_records,
)


class ThreeRolePipelineError(ValueError):
    """End-to-End Three-Role pipeline giriş hatası."""


@dataclass(frozen=True)
class ThreeRoleEndToEndResult:
    architecture: str
    parents: list
    atoms: list
    roles: object
    prepared: object
    semantic_result: object

    decomposition_tokens: int
    classification_tokens: int

    @property
    def total_verified(self) -> int:
        return self.semantic_result.total_verified

    @property
    def status(self) -> str:
        return self.semantic_result.status

    @property
    def known_tokens(self) -> int:
        """Bilinen token kullanımının alt toplamı.

        Factual workflow tokenları henüz bu
        toplamda bulunmuyor.
        """

        return (
            self.decomposition_tokens
            + self.classification_tokens
            + self.semantic_result.semantic_tokens
            + self.semantic_result.runners.metrics.epistemic_tokens
        )


def run_three_role_end_to_end(
    client,
    architecture: str,
    *,
    sources: dict[str, dict] | None = None,
) -> ThreeRoleEndToEndResult:
    """Three-Role değerlendirmesinin tüm aşamalarını çalıştır.

    1. Kaydedilmiş rapordan atomları çıkar.
    2. Atomları üç role sınıflandır.
    3. Absence kapsamını deterministik denetle.
    4. Factual / Epistemic / Absence doğrulamasını yap.
    5. Semantic Preservation uygula.

    Bu fonksiyon değerlendirmeyi diske kaydetmez.
    """

    if architecture not in (
        "single_agent",
        "multi_agent",
    ):
        raise ThreeRolePipelineError(
            f"Unknown architecture: {architecture}"
        )

    if sources is None:
        sources = collect_evidence_records()

    parents, atoms, decomposition_input, decomposition_output = (
        run_decomposition(
            client,
            architecture,
        )
    )

    roles, classification_input, classification_output = (
        classify_atomic_claim_roles(
            client,
            parents,
            atoms,
        )
    )

    # Burada LLM sınıflandırması tamamlandı.
    # Ancak Evidence Judge ve epistemic doğrulama
    # çağrıları henüz başlamadı.
    prepared = prepare_three_role_inputs(
        parents=parents,
        atoms=atoms,
        roles=roles,
        sources=sources,
    )

    semantic_result = run_three_role_semantic_pipeline(
        client=client,
        parents=parents,
        atoms=atoms,
        roles=roles,
        sources=sources,
        absence_claims=prepared.absence_claims,
        scope_quotes=prepared.scope_quotes,
    )

    if semantic_result.total_verified != len(atoms):
        raise ThreeRolePipelineError(
            "End-to-End atomic coverage mismatch"
        )

    return ThreeRoleEndToEndResult(
        architecture=architecture,
        parents=parents,
        atoms=atoms,
        roles=roles,
        prepared=prepared,
        semantic_result=semantic_result,
        decomposition_tokens=(
            decomposition_input + decomposition_output
        ),
        classification_tokens=(
            classification_input + classification_output
        ),
    )


def execute_and_save_three_role_evaluation(
    client,
    architecture: str,
    *,
    output_dir: Path | None = None,
    sources: dict[str, dict] | None = None,
) -> tuple[ThreeRoleEndToEndResult, Path]:
    """Yalnızca tam başarılı değerlendirmeyi kaydeder."""

    result = run_three_role_end_to_end(
        client,
        architecture,
        sources=sources,
    )

    # Dosyaya yazmadan önce snapshot'ın bütün
    # yapısal ve semantik kontrollerini çalıştır.
    build_three_role_snapshot(
        result.architecture,
        result.parents,
        result.atoms,
        result.roles,
        result.semantic_result,
    )

    path = save_three_role_evaluation(
        result.architecture,
        result.parents,
        result.atoms,
        result.roles,
        result.semantic_result,
        output_dir,
    )

    return result, path
