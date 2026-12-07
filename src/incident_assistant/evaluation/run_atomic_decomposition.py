
import argparse
from collections import Counter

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

    args = parser.parse_args(argv)

    print("=== LLM ATOMIC CLAIM DECOMPOSITION ===")
    print("Architecture:", args.architecture)
    print("Model:", MODEL)

    client = OpenAI()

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
    print("Semantic verification: NOT YET PERFORMED")


if __name__ == "__main__":
    main()
