
import unittest

from incident_assistant.evaluation.claim_extractor import (
    ExtractedClaim,
)
from incident_assistant.evaluation.atomic_claim_pipeline import (
    AtomicPart,
    DecompositionPlan,
    decompose_report_claims,
)


class TestAtomicClaimPipeline(unittest.TestCase):

    def make_parents(self):
        return [
            ExtractedClaim(
                claim_id="finding-001",
                claim="Two HTTP requests failed.",
                source_ids=["log-003", "log-004"],
                claim_type="finding",
            ),
            ExtractedClaim(
                claim_id="finding-002",
                claim="Deployment succeeded.",
                source_ids=["dep-001"],
                claim_type="finding",
            ),
        ]

    def make_plan(self):
        return DecompositionPlan(
            expected_claim="Two HTTP requests failed.",
            parts=[
                AtomicPart(
                    claim="GET /orders returned 500.",
                    source_ids=["log-003"],
                ),
                AtomicPart(
                    claim="POST /checkout returned 500.",
                    source_ids=["log-004"],
                ),
            ],
        )

    def test_compound_claim_decomposed(self):
        atoms = decompose_report_claims(
            self.make_parents(),
            {"finding-001": self.make_plan()},
        )

        self.assertEqual(len(atoms), 3)
        self.assertEqual(atoms[0].atom_id, "finding-001.a1")
        self.assertEqual(atoms[1].atom_id, "finding-001.a2")

    def test_unplanned_claim_preserved(self):
        atoms = decompose_report_claims(
            self.make_parents(),
            {},
        )

        self.assertEqual(len(atoms), 2)
        self.assertEqual(
            atoms[0].claim,
            "Two HTTP requests failed.",
        )
        self.assertEqual(
            atoms[1].source_ids,
            ["dep-001"],
        )

    def test_changed_claim_rejected(self):
        plan = self.make_plan()
        plan.expected_claim = "Old claim text."

        with self.assertRaisesRegex(
            ValueError,
            "Claim changed",
        ):
            decompose_report_claims(
                self.make_parents(),
                {"finding-001": plan},
            )

    def test_unknown_plan_rejected(self):
        with self.assertRaisesRegex(
            ValueError,
            "Unknown decomposition plans",
        ):
            decompose_report_claims(
                self.make_parents(),
                {"finding-999": self.make_plan()},
            )

    def test_invalid_source_rejected(self):
        plan = self.make_plan()
        plan.parts[0].source_ids = ["log-999"]

        with self.assertRaisesRegex(
            ValueError,
            "Unknown evidence sources",
        ):
            decompose_report_claims(
                self.make_parents(),
                {"finding-001": plan},
            )


if __name__ == "__main__":
    unittest.main()
