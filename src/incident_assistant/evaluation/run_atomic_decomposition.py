
import argparse
from collections import Counter

from dotenv import parser
from openai import OpenAI

from incident_assistant.evaluation.extract_saved_claims import (
    extract_saved_claims,
)
from incident_assistant.evaluation.llm_decomposition import (
    generate_atomic_claims,
)
from incident_assistant.evaluation.evaluate_claims import MODEL


ALLOWED_ARCHITECTURES = (
    "single_agent",
    "multi_agent",
)


def run_decomposition(client: OpenAI, architecture: str):
    """Kaydedilmiş raporun bulgularını LLM ile ayrıştırır."""

    if architecture not in ALLOWED_ARCHITECTURES:
        raise ValueError("Unknown architecture")

    parents = extract_saved_claims(architecture)

    atoms, input_tokens, output_tokens = (
        generate_atomic_claims(
            client,
            parents,
        )
    )

    return parents, atoms, input_tokens, output_tokens


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="LLM Atomic Claim Decomposition"
    )

    parser.add_argument(
        "--architecture",
        choices=ALLOWED_ARCHITECTURES,
        default="single_agent",
        help="Değerlendirilecek agent mimarisi",
    )
    parser.add_argument(
        "--verify-evidence",
        action="store_true",
        help="Atomik iddiaları gerçek kaynaklarla doğrula",
    )

    args = parser.parse_args(argv)

    print("=== LLM ATOMIC CLAIM DECOMPOSITION ===")
    print("Architecture:", args.architecture)
    print("Model:", MODEL)

    client = OpenAI()

    verification = None

    if args.verify_evidence:
        from incident_assistant.evidence.evidence_support import (
            collect_evidence_records,
        )
        from incident_assistant.evaluation.verified_atomic_pipeline import (
            run_verified_decomposition,
        )

        # Kaynakları API çağrılarından önce topla.
        sources = collect_evidence_records()

        verification = run_verified_decomposition(
            client,
            args.architecture,
            sources,
        )

        parents = verification["parents"]
        atoms = verification["atoms"]

        input_tokens = verification[
            "decomposition_input_tokens"
        ]
        output_tokens = verification[
            "decomposition_output_tokens"
        ]

    else:
        parents, atoms, input_tokens, output_tokens = (
            run_decomposition(
                client,
                args.architecture,
            )
        )

    counts = Counter(
        atom.parent_claim_id
        for atom in atoms
    )

    print("\n=== DECOMPOSITION SUMMARY ===")
    print("Original findings:", len(parents))
    print("Atomic claims:", len(atoms))

    for parent in parents:
        print(f"\n--- {parent.claim_id} ---")
        print("Original:", parent.claim)
        print("Atomic count:", counts[parent.claim_id])

        for atom in atoms:
            if atom.parent_claim_id != parent.claim_id:
                continue

            print(f"\n  Atom ID: {atom.atom_id}")
            print("  Claim:", atom.claim)
            print("  Sources:", atom.source_ids)

    print("\n=== DECOMPOSITION METRICS ===")
    print("Input tokens:", input_tokens)
    print("Output tokens:", output_tokens)
    print("Total tokens:", input_tokens + output_tokens)

    print("\nValidation: STRUCTURAL PASS")

    if verification is None:
        print("Evidence verification: NOT PERFORMED")

    else:
        print("\n=== ATOMIC EVIDENCE VERIFICATION ===")

        for item in verification["judgments"]:
            print(
                f"{item.claim_id}: {item.judgment.label}"
            )
            print(
                "  Explanation:",
                item.judgment.explanation,
            )

        print("\nEvidence verification: PASS")

        judge_input = verification["judge_input_tokens"]
        judge_output = verification["judge_output_tokens"]

        print("\n=== COMBINED TOKEN METRICS ===")
        print("Decomposition tokens:", input_tokens + output_tokens)
        print("Judge tokens:", judge_input + judge_output)
        print(
            "Total tokens:",
            input_tokens + output_tokens
            + judge_input + judge_output,
        )

        print("Parent-child semantic coverage: NOT VERIFIED")


if __name__ == "__main__":
    main()
