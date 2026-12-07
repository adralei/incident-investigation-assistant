
import unittest

from incident_assistant.evaluation.claim_extractor import (
    ExtractedClaim,
)
from incident_assistant.evaluation.atomic_claim_pipeline import (
    AtomicPart,
)
from incident_assistant.evaluation.decomposition_proposal import (
    ProposedDecomposition,
    DecompositionProposalBatch,
    apply_decomposition_proposals,
)


class TestDecompositionProposal(unittest.TestCase):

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

    def make_proposal(self):
        return ProposedDecomposition(
            parent_claim_id="finding-001",
            original_claim="Two HTTP requests failed.",
            parts=[
                AtomicPart(
                    claim="GET /orders returned HTTP 500.",
                    source_ids=["log-003"],
                ),
                AtomicPart(
                    claim="POST /checkout returned HTTP 500.",
                    source_ids=["log-004"],
                ),
            ],
        )

    def make_batch(self):
        return DecompositionProposalBatch(
            proposals=[
                self.make_proposal(),
                ProposedDecomposition(
                    parent_claim_id="finding-002",
                    original_claim="Deployment succeeded.",
                    parts=[
                        AtomicPart(
                            claim="Deployment succeeded.",
                            source_ids=["dep-001"],
                        ),
                    ],
                ),
            ],
        )

    def test_valid_proposals_generate_atoms(self):
        atoms = apply_decomposition_proposals(
            self.make_parents(),
            self.make_batch(),
        )

        self.assertEqual(len(atoms), 3)
        self.assertEqual(
            atoms[0].atom_id,
            "finding-001.a1",
        )
        self.assertEqual(
            atoms[1].source_ids,
            ["log-004"],
        )

    def test_missing_parent_proposal_rejected(self):
        batch = self.make_batch()
        batch.proposals.pop()

        with self.assertRaisesRegex(
            ValueError,
            "Proposal coverage mismatch",
        ):
            apply_decomposition_proposals(
                self.make_parents(),
                batch,
            )

    def test_unknown_parent_rejected(self):
        batch = self.make_batch()
        batch.proposals[1].parent_claim_id = "finding-999"

        with self.assertRaisesRegex(
            ValueError,
            "Proposal coverage mismatch",
        ):
            apply_decomposition_proposals(
                self.make_parents(),
                batch,
            )

    def test_duplicate_proposal_rejected(self):
        batch = self.make_batch()
        batch.proposals.append(self.make_proposal())

        with self.assertRaisesRegex(
            ValueError,
            "Duplicate decomposition proposals",
        ):
            apply_decomposition_proposals(
                self.make_parents(),
                batch,
            )

    def test_changed_original_claim_rejected(self):
        batch = self.make_batch()
        batch.proposals[0].original_claim = "Changed claim."

        with self.assertRaisesRegex(
            ValueError,
            "Original claim mismatch",
        ):
            apply_decomposition_proposals(
                self.make_parents(),
                batch,
            )

    def test_invalid_source_rejected(self):
        batch = self.make_batch()
        batch.proposals[0].parts[0].source_ids = ["log-999"]

        with self.assertRaisesRegex(
            ValueError,
            "Unknown evidence sources",
        ):
            apply_decomposition_proposals(
                self.make_parents(),
                batch,
            )

    def test_duplicate_atomic_text_rejected(self):
        batch = self.make_batch()

        batch.proposals[0].parts[1].claim = (
            "GET /orders returned HTTP 500."
        )

        with self.assertRaisesRegex(
            ValueError,
            "Duplicate atomic claim",
        ):
            apply_decomposition_proposals(
                self.make_parents(),
                batch,
            )


if __name__ == "__main__":
    unittest.main()
