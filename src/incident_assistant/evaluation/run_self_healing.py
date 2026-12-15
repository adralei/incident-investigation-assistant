
import argparse

from openai import OpenAI

from incident_assistant.evidence.evidence_support import (
    collect_evidence_records,
)
from incident_assistant.evaluation.evaluate_claims import MODEL
from incident_assistant.evaluation.self_healing_atomic_pipeline import (
    run_self_healing_atomic_pipeline,
)


ARCHITECTURES = ("single_agent", "multi_agent")


def execute_self_healing_report(
    client: OpenAI,
    architecture: str,
):
    """Kaydedilmiş rapor için uçtan uca doğrulama çalıştırır."""

    if architecture not in ARCHITECTURES:
        raise ValueError("Unknown architecture")

    # Operasyonel kanıtları önce topla.
    # Kaynak toplama başarısızsa LLM'i çağırma.
    sources = collect_evidence_records()

    return run_self_healing_atomic_pipeline(
        client,
        architecture,
        sources,
    )


def print_self_healing_result(result):
    """Başarılı pipeline sonucunu terminale yazdırır."""

    print("\n=== SELF-HEALING SUMMARY ===")
    print("Architecture:", result.architecture)
    print("Original findings:", len(result.parents))
    print("Atomic claims:", len(result.corrected_atoms))
    print("Initially failed:", len(result.workflow.failed_atom_ids))
    print("Repaired atoms:", result.repaired_count)

    print("\n=== ATOMIC CLAIM RESULTS ===")

    original_map = {
        atom.atom_id: atom
        for atom in result.original_atoms
    }

    for atom, judgment in zip(
        result.corrected_atoms,
        result.repair_result.final_results,
    ):
        original = original_map[atom.atom_id]

        print(f"\nAtom ID: {atom.atom_id}")
        print("Claim:", atom.claim)
        print("Original sources:", original.source_ids)
        print("Final sources:", atom.source_ids)
        print("Judgment:", judgment.judgment.label)
        print("Explanation:", judgment.judgment.explanation)

    print("\n=== REPAIR DETAILS ===")

    if not result.repair_result.applied_sources:
        print("No source repairs were required.")
    else:
        for atom_id, source_id in (
            result.repair_result.applied_sources.items()
        ):
            print(f"{atom_id} -> {source_id}")

    print("\n=== TOKEN METRICS ===")
    print(
        "Decomposition tokens:",
        result.decomposition_input_tokens
        + result.decomposition_output_tokens,
    )
    print("Judge tokens:", result.total_judge_tokens)
    print("Total tokens:", result.total_tokens)

    print("\nEvidence verification: VERIFIED")
    print("Parent-child semantic coverage: NOT VERIFIED")


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Self-Healing Atomic Evidence Pipeline"
    )

    parser.add_argument(
        "--architecture",
        choices=ARCHITECTURES,
        default="single_agent",
    )

    args = parser.parse_args(argv)

    print("=== SELF-HEALING ATOMIC PIPELINE ===")
    print("Architecture:", args.architecture)
    print("Model:", MODEL)

    client = OpenAI()

    # Bir hata oluşursa başarılı sonuç basılmaz.
    # Exception, çağıran uygulamaya iletilir.
    result = execute_self_healing_report(
        client,
        args.architecture,
    )

    print_self_healing_result(result)


if __name__ == "__main__":
    main()
