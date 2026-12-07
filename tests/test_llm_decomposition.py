
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock

from incident_assistant.evaluation.claim_extractor import (
    ExtractedClaim,
)
from incident_assistant.evaluation.atomic_claim_pipeline import (
    AtomicPart,
)
from incident_assistant.evaluation.decomposition_proposal import (
    ProposedDecomposition,
    DecompositionProposalBatch,
)
from incident_assistant.evaluation.llm_decomposition import (
    generate_atomic_claims,
)


class TestLLMDecomposition(unittest.TestCase):

    def setUp(self):
        self.client = MagicMock()

        self.parents = [
            ExtractedClaim(
                claim_id="finding-001",
                claim="Two HTTP requests failed.",
                source_ids=["log-003", "log-004"],
                claim_type="finding",
            ),
        ]

    def make_batch(self):
        return DecompositionProposalBatch(
            proposals=[
                ProposedDecomposition(
                    parent_claim_id="finding-001",
                    original_claim="Two HTTP requests failed.",
                    parts=[
                        AtomicPart(
                            claim="GET /orders failed.",
                            source_ids=["log-003"],
                        ),
                        AtomicPart(
                            claim="POST /checkout failed.",
                            source_ids=["log-004"],
                        ),
                    ],
                ),
            ],
        )

    def mock_response(self, batch, usage=None):
        self.client.responses.parse.return_value = (
            SimpleNamespace(
                output_parsed=batch,
                usage=usage,
            )
        )

    def test_valid_llm_decomposition(self):
        self.mock_response(
            self.make_batch(),
            SimpleNamespace(
                input_tokens=250,
                output_tokens=80,
            ),
        )

        atoms, input_tokens, output_tokens = (
            generate_atomic_claims(
                self.client,
                self.parents,
            )
        )

        self.assertEqual(len(atoms), 2)
        self.assertEqual(atoms[0].atom_id, "finding-001.a1")
        self.assertEqual(
            atoms[1].source_ids,
            ["log-004"],
        )
        self.assertEqual(input_tokens, 250)
        self.assertEqual(output_tokens, 80)

        self.client.responses.parse.assert_called_once()

    def test_missing_llm_output_rejected(self):
        self.mock_response(None)

        with self.assertRaisesRegex(
            RuntimeError,
            "did not return",
        ):
            generate_atomic_claims(
                self.client,
                self.parents,
            )

    def test_invalid_source_rejected(self):
        batch = self.make_batch()
        batch.proposals[0].parts[0].source_ids = [
            "log-999"
        ]

        self.mock_response(batch)

        with self.assertRaisesRegex(
            ValueError,
            "Unknown evidence sources",
        ):
            generate_atomic_claims(
                self.client,
                self.parents,
            )

    def test_incomplete_proposals_rejected(self):
        self.mock_response(
            DecompositionProposalBatch(proposals=[])
        )

        with self.assertRaisesRegex(
            ValueError,
            "Proposal coverage mismatch",
        ):
            generate_atomic_claims(
                self.client,
                self.parents,
            )

    def test_empty_parents_skip_api_call(self):
        atoms, input_tokens, output_tokens = (
            generate_atomic_claims(
                self.client,
                [],
            )
        )

        self.assertEqual(atoms, [])
        self.assertEqual(input_tokens, 0)
        self.assertEqual(output_tokens, 0)

        self.client.responses.parse.assert_not_called()

    def test_api_error_propagates(self):
        self.client.responses.parse.side_effect = (
            RuntimeError("API unavailable")
        )

        with self.assertRaisesRegex(
            RuntimeError,
            "API unavailable",
        ):
            generate_atomic_claims(
                self.client,
                self.parents,
            )


if __name__ == "__main__":
    unittest.main()
