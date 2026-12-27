
"""Role-aware doğrulamayı çalıştırır ve başarısızlık tanılarını kaydeder."""

import argparse

from openai import OpenAI

from incident_assistant.evidence.evidence_support import (
    collect_evidence_records,
)
from incident_assistant.evaluation.evaluate_claims import MODEL
from incident_assistant.evaluation.role_aware_dual_pipeline import (
    run_role_aware_dual_pipeline,
)
from incident_assistant.evaluation.role_aware_evaluation_store import (
    save_role_aware_evaluation,
)

from incident_assistant.evaluation.role_aware_verification import (
    RoleAwareRepairFailure,
)
from incident_assistant.evaluation.role_aware_failure_diagnostics import (
    save_role_aware_failure,
)


ARCHITECTURES = ("single_agent", "multi_agent")


def execute_role_aware_verification(
    client: OpenAI,
    architecture: str,
):
    """Kaydedilmiş raporu Role-Aware Pipeline ile doğrular."""

    if architecture not in ARCHITECTURES:
        raise ValueError("Unknown architecture")

    # Kanıt toplama başarısızsa modele gitme.
    sources = collect_evidence_records()

    return run_role_aware_dual_pipeline(
        client,
        architecture,
        sources,
    )


def print_role_aware_result(result) -> None:
    """Başarılı doğrulama sonuçlarını terminalde gösterir."""

    print("\n=== ROLE-AWARE VERIFICATION SUMMARY ===")
    print("Architecture:", result.architecture)
    print("Original findings:", len(result.parents))
    print("Atomic claims:", len(result.corrected_atoms))
    print("Factual atoms:", result.factual_count)
    print("Epistemic atoms:", result.epistemic_count)

    original_map = {
        atom.atom_id: atom
        for atom in result.original_atoms
    }

    role_map = {
        item.atom_id: item
        for item in result.role_batch.roles
    }

    factual_results = {}

    if result.verification.factual_repair is not None:
        factual_results = {
            item.claim_id: item
            for item in (
                result.verification.factual_repair.final_results
            )
        }

    epistemic_results = {
        item.atom_id: item
        for item in result.verification.epistemic_batch.judgments
    }

    print("\n=== ATOMIC VERIFICATION RESULTS ===")

    for atom in result.corrected_atoms:
        original = original_map[atom.atom_id]
        role = role_map[atom.atom_id].role

        print(f"\nAtom ID: {atom.atom_id}")
        print("Claim:", atom.claim)
        print("Role:", role)
        print("Original sources:", original.source_ids)
        print("Final sources:", atom.source_ids)

        if role == "factual_claim":
            judgment = factual_results[atom.atom_id]
            print("Verification:", judgment.judgment.label)
            print("Explanation:", judgment.judgment.explanation)

        else:
            judgment = epistemic_results[atom.atom_id]
            print("Verification:", judgment.status)
            print("Reasoning valid:", judgment.reasoning_valid)
            print("Context consistent:", judgment.context_consistent)
            print(
                "No unwarranted certainty:",
                judgment.no_unwarranted_certainty,
            )
            print("Explanation:", judgment.explanation)

    print("\n=== SOURCE REPAIRS ===")

    applied_sources = {}

    if result.verification.factual_repair is not None:
        applied_sources = (
            result.verification.factual_repair.applied_sources
        )

    if not applied_sources:
        print("No factual source repairs required.")
    else:
        for atom_id, source_id in applied_sources.items():
            print(f"{atom_id} -> {source_id}")

    print("\n=== SEMANTIC PRESERVATION ===")

    for judgment in result.semantic_batch.judgments:
        print(f"\nParent: {judgment.parent_claim_id}")
        print("Verdict:", judgment.verdict)
        print("No hallucination:", judgment.no_hallucination)
        print("No omission:", judgment.no_omission)
        print("No meaning drift:", judgment.no_meaning_drift)
        print("Explanation:", judgment.explanation)

    print("\n=== TOKEN METRICS ===")
    print("Decomposition:", result.decomposition_tokens)
    print("Role classification:", result.classification_tokens)
    print(
        "Factual verification:",
        result.factual_verification_tokens,
    )
    print("Epistemic verification:", result.epistemic_tokens)
    print("Semantic verification:", result.semantic_tokens)
    print("Total tokens:", result.total_tokens)

    print("\nFactual verification: VERIFIED")
    print("Epistemic verification: VERIFIED")
    print("Semantic preservation: PRESERVED")
    print("Overall status: ROLE-AWARE VERIFIED")


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(
        description="Role-Aware Dual Verification Pipeline"
    )

    parser.add_argument(
        "--architecture",
        choices=ARCHITECTURES,
        default="multi_agent",
    )

    args = parser.parse_args(argv)

    print("=== ROLE-AWARE DUAL VERIFICATION ===")
    print("Architecture:", args.architecture)
    print("Model:", MODEL)

    client = OpenAI()

    # 1. Bütün doğrulama katmanlarını çalıştır.

    try:
        result = execute_role_aware_verification(
            client,
            args.architecture,
        )

    except RoleAwareRepairFailure as error:
        diagnostic_path = save_role_aware_failure(
            error,
            args.architecture,
        )

        print(
            "\nFailure diagnostic saved:",
            diagnostic_path,
            flush=True,
        )

        raise

    # 2. Snapshot kontrolünü ve kalıcı kaydı tamamla.
    # Hata olursa başarı mesajı basılmaz.
    saved_path = save_role_aware_evaluation(result)

    # 3. Sonuçları göster.
    print_role_aware_result(result)

    print("\n=== PERSISTENT EVALUATION ===")
    print("Evaluation saved:", saved_path)


if __name__ == "__main__":
    main()
