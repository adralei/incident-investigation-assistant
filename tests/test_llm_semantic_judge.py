
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock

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
)
from incident_assistant.evaluation.llm_semantic_judge import (
    judge_semantic_preservation,
)


class TestLLMSemanticJudge(unittest.TestCase):

    def setUp(self):
        self.client = MagicMock()

        self.parent = ExtractedClaim(
            claim_id="finding-001",
            claim=(
                "Deployment succeeded, but causality "
                "remains unconfirmed."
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
                claim="Causality remains unconfirmed.",
                source_ids=["dep-001"],
            ),
        ]

    def make_batch(
        self,
        verdict="preserved",
        no_hallucination=True,
        no_omission=True,
        no_meaning_drift=True,
    ):
        return SemanticPreservationBatch(
            judgments=[
                SemanticPreservationJudgment(
                    parent_claim_id="finding-001",
                    verdict=verdict,
                    no_hallucination=no_hallucination,
                    no_omission=no_omission,
                    no_meaning_drift=no_meaning_drift,
                    explanation="Semantic comparison completed.",
                )
            ]
        )

    def mock_response(self, batch, usage=None):
        self.client.responses.parse.return_value = (
            SimpleNamespace(
                output_parsed=batch,
                usage=usage,
            )
        )

    def test_valid_semantics_accepted(self):
        self.mock_response(
            self.make_batch(),
            SimpleNamespace(
                input_tokens=300,
                output_tokens=100,
            ),
        )

        batch, input_tokens, output_tokens = (
            judge_semantic_preservation(
                self.client,
                [self.parent],
                self.atoms,
            )
        )

        self.assertEqual(
            batch.judgments[0].verdict,
            "preserved",
        )
        self.assertEqual(input_tokens, 300)
        self.assertEqual(output_tokens, 100)
        self.client.responses.parse.assert_called_once()

    def test_hallucination_rejected(self):
        self.mock_response(
            self.make_batch(
                verdict="not_preserved",
                no_hallucination=False,
            )
        )

        with self.assertRaisesRegex(
            SemanticPreservationError,
            "Semantic preservation failed",
        ):
            judge_semantic_preservation(
                self.client,
                [self.parent],
                self.atoms,
            )

    def test_omission_rejected(self):
        self.mock_response(
            self.make_batch(
                verdict="not_preserved",
                no_omission=False,
            )
        )

        with self.assertRaises(
            SemanticPreservationError
        ):
            judge_semantic_preservation(
                self.client,
                [self.parent],
                self.atoms,
            )

    def test_missing_output_rejected(self):
        self.mock_response(None)

        with self.assertRaisesRegex(
            RuntimeError,
            "did not return semantic judgments",
        ):
            judge_semantic_preservation(
                self.client,
                [self.parent],
                self.atoms,
            )

    def test_incomplete_batch_rejected(self):
        self.mock_response(
            SemanticPreservationBatch(judgments=[])
        )

        with self.assertRaisesRegex(
            SemanticPreservationError,
            "coverage mismatch",
        ):
            judge_semantic_preservation(
                self.client,
                [self.parent],
                self.atoms,
            )

    def test_invalid_atom_prevents_api_call(self):
        invalid_atom = self.atoms[0].model_copy(
            update={"source_ids": ["log-999"]}
        )

        with self.assertRaisesRegex(
            ValueError,
            "Unknown evidence sources",
        ):
            judge_semantic_preservation(
                self.client,
                [self.parent],
                [invalid_atom],
            )

        self.client.responses.parse.assert_not_called()

    def test_api_error_propagates(self):
        self.client.responses.parse.side_effect = (
            RuntimeError("API unavailable")
        )

        with self.assertRaisesRegex(
            RuntimeError,
            "API unavailable",
        ):
            judge_semantic_preservation(
                self.client,
                [self.parent],
                self.atoms,
            )


if __name__ == "__main__":
    unittest.main()
