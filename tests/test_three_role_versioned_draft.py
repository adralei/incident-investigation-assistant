
import unittest

from incident_assistant.evaluation.claim_extractor import (
    ExtractedClaim,
)
from incident_assistant.evaluation.three_role_remediation import (
    RemediationProposal,
)
from incident_assistant.evaluation.three_role_versioned_draft import (
    VersionedDraftError,
    build_versioned_report_draft,
)


class TestThreeRoleVersionedDraft(unittest.TestCase):

    def setUp(self):
        self.original = (
            "09:07 UTC'de GET /orders ve "
            "09:08 UTC'de POST /checkout istekleri "
            "HTTP 500 ile başarısız oldu. "
            "Kayıtlarda hata ayrıntısı bulunmuyor."
        )

        self.replacement = (
            "İncelenen log-003 ve log-004 kayıtlarında "
            "yapılandırılmış hata diagnostik "
            "bilgisi bulunmuyor."
        )

        self.parents = [
            ExtractedClaim(
                claim_id="finding-001",
                claim="09:02 UTC'de servis healthy durumdaydı.",
                source_ids=["svc-001"],
                claim_type="finding",
            ),
            ExtractedClaim(
                claim_id="finding-002",
                claim=self.original,
                source_ids=["log-003", "log-004"],
                claim_type="finding",
            ),
        ]

        self.proposal = RemediationProposal(
            claim_id="finding-002",
            original_claim=self.original,
            source_ids=("log-003", "log-004"),
            proposed_statement=self.replacement,
            status="proposal_requires_review",
            reason="Narrower scoped assertion.",
        )

    def build(self):
        return build_versioned_report_draft(
            "multi_agent",
            self.parents,
            (self.proposal,),
            version_label="multi_agent_scope_review_v1",
        )

    def test_targeted_replacement(self):
        draft = self.build()

        finding = draft.findings[1]

        self.assertIn(
            "HTTP 500 ile başarısız oldu.",
            finding.proposed_claim,
        )
        self.assertIn(
            self.replacement,
            finding.proposed_claim,
        )
        self.assertNotIn(
            "Kayıtlarda hata ayrıntısı bulunmuyor.",
            finding.proposed_claim,
        )

    def test_unrelated_finding_unchanged(self):
        draft = self.build()

        self.assertEqual(
            draft.findings[0].original_claim,
            draft.findings[0].proposed_claim,
        )
        self.assertFalse(draft.findings[0].changed)

    def test_original_objects_not_mutated(self):
        original_claims = [
            parent.claim for parent in self.parents
        ]

        self.build()

        self.assertEqual(
            [parent.claim for parent in self.parents],
            original_claims,
        )

    def test_approval_is_required(self):
        draft = self.build()

        self.assertEqual(
            draft.status,
            "pending_human_approval",
        )
        self.assertTrue(draft.requires_approval)
        self.assertEqual(
            draft.semantic_equivalence,
            "not_established",
        )
        self.assertEqual(
            draft.changed_finding_ids,
            ("finding-002",),
        )

    def test_stale_original_claim_rejected(self):
        self.proposal = RemediationProposal(
            claim_id="finding-002",
            original_claim="Outdated original text",
            source_ids=("log-003", "log-004"),
            proposed_statement=self.replacement,
            status="proposal_requires_review",
            reason="Stale proposal.",
        )

        with self.assertRaisesRegex(
            VersionedDraftError,
            "Original claim mismatch",
        ):
            self.build()

    def test_noneligible_proposal_rejected(self):
        self.proposal = RemediationProposal(
            claim_id="finding-002",
            original_claim=self.original,
            source_ids=("log-003", "log-004"),
            proposed_statement=None,
            status="evidence_conflict",
            reason="Diagnostics are present.",
        )

        with self.assertRaisesRegex(
            VersionedDraftError,
            "not eligible",
        ):
            self.build()

    def test_missing_target_sentence_rejected(self):
        self.parents[1].claim = (
            "09:07 UTC'de HTTP 500 oluştu."
        )

        self.proposal = RemediationProposal(
            claim_id="finding-002",
            original_claim=self.parents[1].claim,
            source_ids=("log-003", "log-004"),
            proposed_statement=self.replacement,
            status="proposal_requires_review",
            reason="Proposal test.",
        )

        with self.assertRaisesRegex(
            VersionedDraftError,
            "must occur exactly once",
        ):
            self.build()


if __name__ == "__main__":
    unittest.main()
    