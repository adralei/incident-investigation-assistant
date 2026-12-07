
from openai import OpenAI

from incident_assistant.evaluation.atomic_evidence_verification import (
    verify_atomic_evidence,
)
from incident_assistant.evaluation.run_atomic_decomposition import (
    run_decomposition,
)


def run_verified_decomposition(
    client: OpenAI,
    architecture: str,
    sources: dict[str, dict],
):
    """LLM ayrıştırmasını kaynak doğrulamasıyla birleştirir."""

    # 1. Kaydedilmiş raporu ayrıştır.
    parents, atoms, input_tokens, output_tokens = (
        run_decomposition(
            client,
            architecture,
        )
    )

    # 2. Atomik iddiaları gerçek kaynaklarla karşılaştır.
    # Herhangi bir atom desteklenmiyorsa hata yükseltilir.
    judgments = verify_atomic_evidence(
        client,
        atoms,
        sources,
    )

    # 3. Ayrıştırma ve judge tokenlarını ayrı hesapla.
    judge_input_tokens = sum(
        item.input_tokens for item in judgments
    )

    judge_output_tokens = sum(
        item.output_tokens for item in judgments
    )

    return {
        "parents": parents,
        "atoms": atoms,
        "judgments": judgments,
        "decomposition_input_tokens": input_tokens,
        "decomposition_output_tokens": output_tokens,
        "judge_input_tokens": judge_input_tokens,
        "judge_output_tokens": judge_output_tokens,
    }
