
import time

from openai import OpenAI
from pydantic import BaseModel, ConfigDict, Field

from incident_assistant.evaluation.evaluate_claims import (
    ClaimJudgment,
    MODEL,
    evaluate_case,
)
from incident_assistant.evaluation.evidence_packet import (
    EvidencePacket,
)
from incident_assistant.evaluation.report_evidence_pipeline import (
    ARCHITECTURES,
    prepare_report_evidence,
)
from incident_assistant.evidence.evidence_support import (
    collect_evidence_records,
)


class ReportClaimResult(BaseModel):
    """Bir rapor iddiasının LLM değerlendirme sonucu."""

    model_config = ConfigDict(
        extra="forbid",
        strict=True,
    )

    claim_id: str = Field(min_length=1)
    claim: str = Field(min_length=1)
    source_ids: list[str] = Field(min_length=1)
    judgment: ClaimJudgment
    input_tokens: int = Field(ge=0)
    output_tokens: int = Field(ge=0)


def judge_evidence_packets(
    client: OpenAI,
    packets: list[EvidencePacket],
) -> list[ReportClaimResult]:
    """Kanıt paketlerini mevcut LLM judge ile değerlendirir."""

    results = []

    for packet in packets:
        sources = {
            item.source_id: item.record
            for item in packet.evidence
        }

        case = {
            "claim": packet.claim,
            "source_ids": [
                item.source_id
                for item in packet.evidence
            ],
        }

        judgment, input_tokens, output_tokens = evaluate_case(
            client,
            case,
            sources,
        )

        if judgment is None:
            raise RuntimeError(
                f"Claim could not be evaluated: {packet.claim_id}"
            )

        results.append(
            ReportClaimResult(
                claim_id=packet.claim_id,
                claim=packet.claim,
                source_ids=case["source_ids"],
                judgment=judgment,
                input_tokens=input_tokens,
                output_tokens=output_tokens,
            )
        )

    return results


def main() -> None:
    from incident_assistant.evaluation.evaluation_store import (
        save_claim_evaluation,
    )

    print("=== AUTOMATED REPORT CLAIM JUDGE ===")
    print("Model:", MODEL)

    # Her iki mimari için aynı operasyonel kayıtlar.
    sources = collect_evidence_records()

    # Eksik rapor veya kaynak varsa API çağrısından
    # önce hata alınabilmesi için tüm paketleri hazırla.
    prepared = {
        architecture: prepare_report_evidence(
            architecture,
            sources,
        )
        for architecture in ARCHITECTURES
    }

    client = OpenAI()

    started = time.perf_counter()
    total_input_tokens = 0
    total_output_tokens = 0

    for architecture, packets in prepared.items():
        print(f"\n--- {architecture.upper()} ---")
        print("Claims:", len(packets))

        results = judge_evidence_packets(
            client,
            packets,
        )

        counts = {
            "supported": 0,
            "contradicted": 0,
            "insufficient_evidence": 0,
        }

        for result in results:
            label = result.judgment.label
            counts[label] += 1

            total_input_tokens += result.input_tokens
            total_output_tokens += result.output_tokens

            print(f"\nClaim ID: {result.claim_id}")
            print("Claim:", result.claim)
            print("Sources:", result.source_ids)
            print("Judgment:", label)
            print("Explanation:", result.judgment.explanation)

        print("\n=== ARCHITECTURE SUMMARY ===")
        print("Evaluated:", len(results))
        print("Supported:", counts["supported"])
        print("Contradicted:", counts["contradicted"])
        print(
            "Insufficient evidence:",
            counts["insufficient_evidence"],
        )
        saved_path = save_claim_evaluation(
            architecture=architecture,
            model=MODEL,
            results=results,
        )
        print("\n=== PERSISTENT EVALUATION ===")
        print("Evaluation saved:", saved_path)

    print("\n=== JUDGE EXECUTION METRICS ===")
    print("Input tokens:", total_input_tokens)
    print("Output tokens:", total_output_tokens)
    print(
        "Duration (seconds):",
        round(time.perf_counter() - started, 2),
    )


if __name__ == "__main__":
    main()
