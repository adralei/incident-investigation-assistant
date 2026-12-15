
from dataclasses import dataclass

from openai import OpenAI

from incident_assistant.evaluation.llm_semantic_judge import (
    judge_semantic_preservation,
)
from incident_assistant.evaluation.semantic_preservation import (
    SemanticPreservationBatch,
)
from incident_assistant.evaluation.self_healing_atomic_pipeline import (
    SelfHealingAtomicResult,
    run_self_healing_atomic_pipeline,
)


@dataclass
class DualVerifiedAtomicResult:
    """Kanıt ve semantik doğrulamayı geçmiş sonuç."""

    atomic_result: SelfHealingAtomicResult
    semantic_batch: SemanticPreservationBatch
    semantic_input_tokens: int
    semantic_output_tokens: int

    @property
    def semantic_tokens(self) -> int:
        return (
            self.semantic_input_tokens
            + self.semantic_output_tokens
        )

    @property
    def total_tokens(self) -> int:
        return (
            self.atomic_result.total_tokens
            + self.semantic_tokens
        )


def run_dual_verified_pipeline(
    client: OpenAI,
    architecture: str,
    sources: dict[str, dict],
) -> DualVerifiedAtomicResult:
    """Kanıt ve semantik doğrulamayı sırayla çalıştırır.

    Her iki değerlendirme de başarılı olmadan
    onaylanmış sonuç döndürmez.
    """

    # 1. Kaynakları doğrula ve gerekiyorsa düzelt.
    atomic_result = run_self_healing_atomic_pipeline(
        client,
        architecture,
        sources,
    )

    # 2. Parent metinleri ile NİHAİ atomları karşılaştır.
    # Orijinal atomları değil, düzeltilmiş kopyaları kullan.
    (
        semantic_batch,
        semantic_input_tokens,
        semantic_output_tokens,
    ) = judge_semantic_preservation(
        client,
        atomic_result.parents,
        atomic_result.corrected_atoms,
    )

    # judge_semantic_preservation, başarısız semantik
    # değerlendirmelerde exception yükseltir.
    # Bu nedenle buraya yalnızca başarılı sonuçlar ulaşır.
    return DualVerifiedAtomicResult(
        atomic_result=atomic_result,
        semantic_batch=semantic_batch,
        semantic_input_tokens=semantic_input_tokens,
        semantic_output_tokens=semantic_output_tokens,
    )
