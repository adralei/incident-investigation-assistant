
from incident_assistant.evaluation.extract_saved_claims import (
    extract_saved_claims,
)
from incident_assistant.evaluation.atomic_claim_pipeline import (
    AtomicPart,
    DecompositionPlan,
    decompose_report_claims,
)


def main():
    claims = extract_saved_claims("single_agent")

    plans = {
        "finding-003": DecompositionPlan(
            expected_claim=(
                "09:07 UTC'de GET /orders ve 09:08 UTC'de "
                "POST /checkout için HTTP 500 kayıtları bulunuyor. "
                "09:03 UTC'de GET /orders için başarılı bir kayıt "
                "da bulunuyor."
            ),
            parts=[
                AtomicPart(
                    claim="09:07 UTC'de GET /orders HTTP 500 döndü.",
                    source_ids=["log-003"],
                ),
                AtomicPart(
                    claim="09:08 UTC'de POST /checkout HTTP 500 döndü.",
                    source_ids=["log-004"],
                ),
                AtomicPart(
                    claim="09:03 UTC'de GET /orders HTTP 200 döndü.",
                    source_ids=["log-002"],
                ),
            ],
        ),
    }

    atoms = decompose_report_claims(claims, plans)

    print("=== ATOMIC CLAIM DECOMPOSITION ===")
    print("Original findings:", len(claims))
    print("Atomic claims:", len(atoms))

    for atom in atoms:
        print(f"\nAtom ID: {atom.atom_id}")
        print("Parent:", atom.parent_claim_id)
        print("Claim:", atom.claim)
        print("Sources:", atom.source_ids)


if __name__ == "__main__":
    main()
