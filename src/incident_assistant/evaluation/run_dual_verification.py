
import argparse

from openai import OpenAI

from incident_assistant.evidence.evidence_support import (
    collect_evidence_records,
)
from incident_assistant.evaluation.dual_verified_pipeline import (
    run_dual_verified_pipeline,
)
from incident_assistant.evaluation.evaluate_claims import MODEL

from incident_assistant.evaluation.dual_evaluation_store import (
    save_dual_evaluation,
)


ARCHITECTURES = ("single_agent", "multi_agent")


def execute_dual_verification(
    client: OpenAI,
    architecture: str,
):
    """Kaydedilmiş rapor için çift doğrulama çalıştırır."""

    if architecture not in ARCHITECTURES:
        raise ValueError("Unknown architecture")

    # Kaynak toplama işlemi başarısızsa
    # herhangi bir LLM çağrısı yapılmaz.
    sources = collect_evidence_records()

    return run_dual_verified_pipeline(
        client,
        architecture,
        sources,
    )


def print_dual_verification_result(result):
    """Doğrulanmış sonucu terminalde gösterir."""

    atomic = result.atomic_result

    print("\n=== DUAL VERIFICATION SUMMARY ===")
    print("Architecture:", atomic.architecture)
    print("Original findings:", len(atomic.parents))
    print("Atomic claims:", len(atomic.corrected_atoms))
    print("Initially failed:", len(atomic.workflow.failed_atom_ids))
    print("Repaired atoms:", atomic.repaired_count)

    print("\n=== FINAL EVIDENCE RESULTS ===")

    original_map = {
        atom.atom_id: atom
        for atom in atomic.original_atoms
    }

    for atom, judgment in zip(
        atomic.corrected_atoms,
        atomic.repair_result.final_results,
    ):
        original = original_map[atom.atom_id]

        print(f"\nAtom ID: {atom.atom_id}")
        print("Claim:", atom.claim)
        print("Original sources:", original.source_ids)
        print("Final sources:", atom.source_ids)
        print("Judgment:", judgment.judgment.label)

    print("\n=== SEMANTIC PRESERVATION RESULTS ===")

    for judgment in result.semantic_batch.judgments:
        print(f"\nParent: {judgment.parent_claim_id}")
        print("Verdict:", judgment.verdict)
        print("No hallucination:", judgment.no_hallucination)
        print("No omission:", judgment.no_omission)
        print("No meaning drift:", judgment.no_meaning_drift)
        print("Explanation:", judgment.explanation)

    print("\n=== SOURCE REPAIRS ===")

    if not atomic.repair_result.applied_sources:
        print("No source repairs required.")
    else:
        for atom_id, source_id in (
            atomic.repair_result.applied_sources.items()
        ):
            print(f"{atom_id} -> {source_id}")

    decomposition_tokens = (
        atomic.decomposition_input_tokens
        + atomic.decomposition_output_tokens
    )

    print("\n=== TOKEN METRICS ===")
    print("Decomposition tokens:", decomposition_tokens)
    print("Evidence and repair Judge tokens:", atomic.total_judge_tokens)
    print("Semantic Judge tokens:", result.semantic_tokens)
    print("Total tokens:", result.total_tokens)

    print("\nEvidence verification: VERIFIED")
    print("Semantic preservation: PRESERVED")
    print("Overall status: DUAL VERIFIED")


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Dual-Verified Atomic Claim Pipeline"
    )

    parser.add_argument(
        "--architecture",
        choices=ARCHITECTURES,
        default="single_agent",
    )

    args = parser.parse_args(argv)

    print("=== DUAL-VERIFIED ATOMIC PIPELINE ===")
    print("Architecture:", args.architecture)
    print("Model:", MODEL)

    client = OpenAI()

    # 1. Kaynak ve semantik doğrulamayı tamamla.
    result = execute_dual_verification(
        client,
        args.architecture,
    )

    # 2. Başarılı sonucu JSON olarak kaydet.
    # Snapshot validation veya kayıt işlemi hata verirse
    # başarılı sonuç mesajı yazdırma.
    saved_path = save_dual_evaluation(result)

    # 3. Doğrulanmış sonucu terminalde göster.
    print_dual_verification_result(result)

    print("\n=== PERSISTENT EVALUATION ===")
    print("Evaluation saved:", saved_path)



if __name__ == "__main__":
    main()
