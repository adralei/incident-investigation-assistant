
import unittest

from incident_assistant.evaluation.claim_extractor import (
    ExtractedClaim,
)
from incident_assistant.evaluation.three_role_remediation import (
    propose_three_role_remediations,
)


class TestThreeRoleRemediation(unittest.TestCase):

    def setUp(self):
        self.parent = ExtractedClaim(
            claim_id="finding-002",
            claim=(
                "09:07 UTC'de GET /orders ve "
                "09:08 UTC'de POST /checkout istekleri "
                "HTTP 500 ile başarısız oldu. "
                "Kayıtlarda hata ayrıntısı bulunmuyor."
            ),
            source_ids=["log-003", "log-004"],
            claim_type="finding",
        )

        self.sources = {
            "log-003": {
                "timestamp": "2026-10-20T09:07:00Z",
                "status_code": 500,
                "message": "GET /orders failed",
            },
            "log-004": {
                "timestamp": "2026-10-20T09:08:00Z",
                "status_code": 500,
                "message": "POST /checkout failed",
            },
        }

    def propose(self):
        return propose_three_role_remediations(
            "multi_agent",
            [self.parent],
            self.sources,
        )

    def test_scoped_proposal_generated(self):
        proposals = self.propose()

        self.assertEqual(len(proposals), 1)

        proposal = proposals[0]

        self.assertEqual(
            proposal.status,
            "proposal_requires_review",
        )
        self.assertIn(
            "log-003 ve log-004",
            proposal.proposed_statement,
        )
        self.assertIn(
            "yapılandırılmış",
            proposal.proposed_statement,
        )

    def test_original_finding_unchanged(self):
        original_claim = self.parent.claim
        original_sources = list(self.parent.source_ids)

        self.propose()

        self.assertEqual(
            self.parent.claim,
            original_claim,
        )
        self.assertEqual(
            self.parent.source_ids,
            original_sources,
        )

    def test_proposal_requires_approval(self):
        proposal = self.propose()[0]

        self.assertTrue(proposal.requires_approval)
        self.assertEqual(
            proposal.semantic_equivalence,
            "not_established",
        )

    def test_diagnostics_present_blocks_proposal(self):
        self.sources["log-003"][
            "exception_type"
        ] = "DatabaseTimeout"

        proposal = self.propose()[0]

        self.assertEqual(
            proposal.status,
            "evidence_conflict",
        )
        self.assertIsNone(
            proposal.proposed_statement
        )

    def test_no_warning_returns_no_proposals(self):
        self.parent.claim = (
            "09:07 UTC'de GET /orders "
            "HTTP 500 ile başarısız oldu."
        )

        self.assertEqual(
            self.propose(),
            (),
        )

    def test_non_log_source_requires_manual_review(self):
        self.parent.source_ids = ["svc-001"]

        self.sources["svc-001"] = {
            "timestamp": "2026-10-20T09:02:00Z",
            "status": "healthy",
        }

        proposal = self.propose()[0]

        self.assertEqual(
            proposal.status,
            "manual_review_required",
        )
        self.assertIsNone(
            proposal.proposed_statement
        )


if __name__ == "__main__":
    unittest.main()
