
from incident_assistant.evidence.evidence_support import (
    collect_evidence_records,
)
from incident_assistant.evaluation.extract_saved_claims import (
    extract_saved_claims,
)
from incident_assistant.evaluation.evidence_packet import (
    EvidencePacket,
    build_evidence_packets,
)


ARCHITECTURES = (
    "single_agent",
    "multi_agent",
)


def prepare_report_evidence(
    architecture: str,
    sources: dict[str, dict],
) -> list[EvidencePacket]:
    """Kaydedilmiş rapordaki iddiaları kanıtlarla eşleştirir."""

    claims = extract_saved_claims(architecture)

    return build_evidence_packets(
        claims,
        sources,
    )


def main() -> None:
    print("=== AUTOMATED REPORT EVIDENCE PIPELINE ===")

    # Operasyonel kaynaklar bir defa toplanır.
    # Her iki agent aynı kaynak kümesiyle karşılaştırılır.
    sources = collect_evidence_records()

    print("Collected evidence records:", len(sources))

    for architecture in ARCHITECTURES:
        print(f"\n--- {architecture.upper()} ---")

        packets = prepare_report_evidence(
            architecture,
            sources,
        )

        print("Prepared packets:", len(packets))

        for packet in packets:
            print(f"\nClaim ID: {packet.claim_id}")
            print(f"Claim: {packet.claim}")
            print("Evidence count:", len(packet.evidence))

            for item in packet.evidence:
                print("  Source:", item.source_id)
                print("  Record:", item.record)


if __name__ == "__main__":
    main()
