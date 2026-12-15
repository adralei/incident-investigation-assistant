
import unittest

from incident_assistant.evaluation.atomic_claims import (
    AtomicClaim,
)
from incident_assistant.evaluation.claim_extractor import (
    ExtractedClaim,
)
from incident_assistant.evaluation.semantic_preservation import (
    SemanticPreservationBatch,
    SemanticPreservationError,
    SemanticPreservationJudgment,
    validate_semantic_preservation,
)


class TestSemanticPreservation(unittest.TestCase):

    def setUp(self):
        self.parent = ExtractedClaim(
            claim_id="finding-001",
            claim=(
                "Deployment succeeded, but its causal "
                "relationship to errors is unconfirmed."
            ),
            source_ids=["dep-001"],
            claim_type="finding",
        )

        self.atoms = [
            AtomicClaim(
                atom_id="finding-001.a1",
                parent_claim_id="finding-001",
                claim="Deployment succeeded.",
                source_ids=["dep-001"],
            ),
            AtomicClaim(
                atom_id="finding-001.a2",
                parent_claim_id="finding-001",
                claim="Causality is unconfirmed.",
                source_ids=["dep-001"],
            ),
        ]

    def make_judgment(
        self,
        no_hallucination=True,
        no_omission=True,
        no_meaning_drift=True,
        verdict="preserved",
    ):
        return SemanticPreservationJudgment(
            parent_claim_id="finding-001",
            verdict=verdict,
            no_hallucination=no_hallucination,
            no_omission=no_omission,
            no_meaning_drift=no_meaning_drift,
            explanation="Semantic comparison completed.",
        )

    def test_valid_semantics_accepted(self):
        batch = SemanticPreservationBatch(
            judgments=[self.make_judgment()]
        )

        validate_semantic_preservation(
            [self.parent],
            self.atoms,
            batch,
        )

    def test_hallucination_rejected(self):
        batch = SemanticPreservationBatch(
            judgments=[
                self.make_judgment(
                    no_hallucination=False,
                    verdict="not_preserved",
                )
            ]
        )

        with self.assertRaisesRegex(
            SemanticPreservationError,
            "Semantic preservation failed",
        ):
            validate_semantic_preservation(
                [self.parent], self.atoms, batch
            )

    def test_omission_rejected(self):
        batch = SemanticPreservationBatch(
            judgments=[
                self.make_judgment(
                    no_omission=False,
                    verdict="not_preserved",
                )
            ]
        )

        with self.assertRaises(SemanticPreservationError):
            validate_semantic_preservation(
                [self.parent], self.atoms, batch
            )

    def test_inconsistent_verdict_rejected(self):
        batch = SemanticPreservationBatch(
            judgments=[
                self.make_judgment(
                    no_meaning_drift=False,
                    verdict="preserved",
                )
            ]
        )

        with self.assertRaisesRegex(
            SemanticPreservationError,
            "Inconsistent semantic verdict",
        ):
            validate_semantic_preservation(
                [self.parent], self.atoms, batch
            )

    def test_missing_parent_judgment_rejected(self):
        batch = SemanticPreservationBatch(
            judgments=[]
        )

        with self.assertRaisesRegex(
            SemanticPreservationError,
            "coverage mismatch",
        ):
            validate_semantic_preservation(
                [self.parent], self.atoms, batch
            )

    def test_duplicate_judgments_rejected(self):
        batch = SemanticPreservationBatch(
            judgments=[
                self.make_judgment(),
                self.make_judgment(),
            ]
        )

        with self.assertRaisesRegex(
            SemanticPreservationError,
            "Duplicate semantic judgments",
        ):
            validate_semantic_preservation(
                [self.parent], self.atoms, batch
            )


if __name__ == "__main__":
    unittest.main()
