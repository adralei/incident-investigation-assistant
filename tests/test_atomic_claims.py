
import unittest

from incident_assistant.evaluation.claim_extractor import (
    ExtractedClaim,
)
from incident_assistant.evaluation.atomic_claims import (
    AtomicClaim,
    create_atomic_claims,
    validate_atomic_claims,
)


class TestAtomicClaims(unittest.TestCase):

    def make_parent(self):
        return ExtractedClaim(
            claim_id="finding-003",
            claim="Two HTTP requests failed.",
            source_ids=["log-003", "log-004"],
            claim_type="finding",
        )

    def test_multiple_atomic_claims(self):
        parent = self.make_parent()

        atoms = create_atomic_claims(
            parent,
            [
                ("GET /orders returned 500", ["log-003"]),
                ("POST /checkout returned 500", ["log-004"]),
            ],
        )

        self.assertEqual(len(atoms), 2)
        self.assertEqual(atoms[0].atom_id, "finding-003.a1")
        self.assertEqual(atoms[1].atom_id, "finding-003.a2")
        self.assertEqual(
            atoms[1].source_ids,
            ["log-004"],
        )

    def test_unknown_source_rejected(self):
        parent = self.make_parent()

        with self.assertRaisesRegex(
            ValueError,
            "Unknown evidence sources",
        ):
            create_atomic_claims(
                parent,
                [("Unknown claim", ["log-999"])],
            )

    def test_duplicate_atomic_ids_rejected(self):
        parent = self.make_parent()

        atoms = [
            AtomicClaim(
                atom_id="atom-001",
                parent_claim_id="finding-003",
                claim="First claim",
                source_ids=["log-003"],
            ),
            AtomicClaim(
                atom_id="atom-001",
                parent_claim_id="finding-003",
                claim="Second claim",
                source_ids=["log-004"],
            ),
        ]

        with self.assertRaisesRegex(
            ValueError,
            "Duplicate atomic claim IDs",
        ):
            validate_atomic_claims([parent], atoms)

    def test_unknown_parent_rejected(self):
        parent = self.make_parent()

        atom = AtomicClaim(
            atom_id="atom-001",
            parent_claim_id="finding-999",
            claim="Unknown parent",
            source_ids=["log-003"],
        )

        with self.assertRaisesRegex(
            ValueError,
            "Unknown parent claim",
        ):
            validate_atomic_claims([parent], [atom])

    def test_missing_atomic_claims_rejected(self):
        parent = self.make_parent()

        with self.assertRaisesRegex(
            ValueError,
            "Parent claim has no atomic claims",
        ):
            validate_atomic_claims([parent], [])


if __name__ == "__main__":
    unittest.main()
