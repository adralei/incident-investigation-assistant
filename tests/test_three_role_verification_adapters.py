
import unittest
from types import SimpleNamespace

from incident_assistant.evaluation.atomic_claims import (
    AtomicClaim,
)
from incident_assistant.evaluation.three_role_verification_adapters import (
    VerificationAdapterError,
    make_factual_verifier,
    make_epistemic_verifier,
)


class TestThreeRoleVerificationAdapters(unittest.TestCase):

    def setUp(self):
        self.factual = AtomicClaim(
            atom_id="finding-003.a1",
            parent_claim_id="finding-003",
            claim="09:07 GET /orders returned HTTP 500.",
            source_ids=["log-002"],
        )

        self.corrected = AtomicClaim(
            atom_id="finding-003.a1",
            parent_claim_id="finding-003",
            claim=self.factual.claim,
            source_ids=["log-003"],
        )

        self.judgment = SimpleNamespace(
            claim_id="finding-003.a1",
            claim=self.factual.claim,
            source_ids=["log-003"],
            judgment=SimpleNamespace(
                label="supported"
            ),
        )

        self.parent_sources = {
            "finding-003": [
                "log-002",
                "log-003",
                "log-004",
            ]
        }

        self.epistemic = AtomicClaim(
            atom_id="finding-004.a2",
            parent_claim_id="finding-004",
            claim=(
                "Temporal order alone does not "
                "establish causation."
            ),
            source_ids=["dep-001"],
        )

        self.epistemic_judgment = SimpleNamespace(
            atom_id="finding-004.a2",
            status="valid",
            reasoning_valid=True,
            context_consistent=True,
            no_unwarranted_certainty=True,
        )

    def make_repair(
        self,
        *,
        corrected=None,
        judgments=None,
    ):
        return SimpleNamespace(
            corrected_atoms=(
                [self.corrected]
                if corrected is None
                else corrected
            ),
            final_results=(
                [self.judgment]
                if judgments is None
                else judgments
            ),
        )

    def make_epistemic_batch(self, judgments=None):
        return SimpleNamespace(
            judgments=(
                [self.epistemic_judgment]
                if judgments is None
                else judgments
            )
        )

    def test_corrected_factual_evidence_accepted(self):
        verifier = make_factual_verifier(
            self.make_repair(),
            self.parent_sources,
        )

        self.assertEqual(
            verifier([self.factual]),
            {"finding-003.a1": "supported"},
        )

    def test_factual_judgment_source_mismatch_rejected(self):
        self.judgment.source_ids = ["log-002"]

        verifier = make_factual_verifier(
            self.make_repair(),
            self.parent_sources,
        )

        with self.assertRaisesRegex(
            VerificationAdapterError,
            "Factual judgment mismatch",
        ):
            verifier([self.factual])

    def test_factual_source_outside_parent_rejected(self):
        self.corrected.source_ids = ["log-999"]

        verifier = make_factual_verifier(
            self.make_repair(),
            self.parent_sources,
        )

        with self.assertRaisesRegex(
            VerificationAdapterError,
            "Invalid final evidence scope",
        ):
            verifier([self.factual])

    def test_factual_claim_text_change_rejected(self):
        self.corrected.claim = "Different claim."

        verifier = make_factual_verifier(
            self.make_repair(),
            self.parent_sources,
        )

        with self.assertRaisesRegex(
            VerificationAdapterError,
            "Factual claim identity mismatch",
        ):
            verifier([self.factual])

    def test_unsupported_factual_rejected(self):
        self.judgment.judgment.label = (
            "insufficient_evidence"
        )

        verifier = make_factual_verifier(
            self.make_repair(),
            self.parent_sources,
        )

        with self.assertRaisesRegex(
            VerificationAdapterError,
            "Factual claim not supported",
        ):
            verifier([self.factual])

    def test_duplicate_factual_judgments_rejected(self):
        with self.assertRaisesRegex(
            VerificationAdapterError,
            "Duplicate factual judgment",
        ):
            make_factual_verifier(
                self.make_repair(
                    judgments=[
                        self.judgment,
                        self.judgment,
                    ]
                ),
                self.parent_sources,
            )

    def test_valid_epistemic_result_accepted(self):
        verifier = make_epistemic_verifier(
            self.make_epistemic_batch()
        )

        self.assertEqual(
            verifier([self.epistemic]),
            {"finding-004.a2": "valid"},
        )

    def test_invalid_epistemic_flag_rejected(self):
        self.epistemic_judgment.no_unwarranted_certainty = (
            False
        )

        verifier = make_epistemic_verifier(
            self.make_epistemic_batch()
        )

        with self.assertRaisesRegex(
            VerificationAdapterError,
            "Epistemic claim not valid",
        ):
            verifier([self.epistemic])

    def test_epistemic_coverage_mismatch_rejected(self):
        verifier = make_epistemic_verifier(
            self.make_epistemic_batch()
        )

        with self.assertRaisesRegex(
            VerificationAdapterError,
            "Epistemic judgment coverage mismatch",
        ):
            verifier([])


if __name__ == "__main__":
    unittest.main()
