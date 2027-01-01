
import json
import tempfile
import unittest
from pathlib import Path

from incident_assistant.evaluation.claim_extractor import (
    ExtractedClaim,
)
from incident_assistant.evaluation.three_role_remediation import (
    RemediationProposal,
)
from incident_assistant.evaluation.three_role_versioned_draft import (
    build_versioned_report_draft,
)
from incident_assistant.evaluation.three_role_draft_store import (
    DraftStoreError,
    build_draft_snapshot,
    load_versioned_draft,
    save_versioned_draft,
    validate_draft_snapshot,
)


class TestThreeRoleDraftStore(unittest.TestCase):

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

        self.draft = build_versioned_report_draft(
            "multi_agent",
            self.parents,
            (self.proposal,),
            version_label="multi_agent_scope_review_v1",
        )

    def test_snapshot_contains_pending_status(self):
        snapshot = build_draft_snapshot(self.draft)

        self.assertEqual(
            snapshot["status"],
            "pending_human_approval",
        )
        self.assertTrue(
            snapshot["requires_approval"]
        )
        self.assertEqual(
            snapshot["semantic_equivalence"],
            "not_established",
        )

    def test_all_findings_preserved(self):
        snapshot = build_draft_snapshot(self.draft)

        self.assertEqual(
            len(snapshot["findings"]),
            2,
        )
        self.assertFalse(
            snapshot["findings"][0]["changed"]
        )
        self.assertTrue(
            snapshot["findings"][1]["changed"]
        )
        self.assertEqual(
            snapshot["changed_finding_ids"],
            ["finding-002"],
        )

    def test_save_and_load(self):
        with tempfile.TemporaryDirectory() as directory:
            path = save_versioned_draft(
                self.draft,
                Path(directory),
            )

            self.assertTrue(path.exists())

            loaded = load_versioned_draft(
                "multi_agent_scope_review_v1",
                Path(directory),
            )

            self.assertEqual(
                loaded["architecture"],
                "multi_agent",
            )
            self.assertEqual(
                loaded["findings"][1]["proposed_claim"],
                (
                    self.original.replace(
                        "Kayıtlarda hata ayrıntısı bulunmuyor.",
                        self.replacement,
                    )
                ),
            )

    def test_existing_version_not_overwritten(self):
        with tempfile.TemporaryDirectory() as directory:
            path = save_versioned_draft(
                self.draft,
                Path(directory),
            )

            original_bytes = path.read_bytes()

            with self.assertRaisesRegex(
                DraftStoreError,
                "already exists",
            ):
                save_versioned_draft(
                    self.draft,
                    Path(directory),
                )

            self.assertEqual(
                path.read_bytes(),
                original_bytes,
            )

    def test_tampered_claim_rejected(self):
        snapshot = build_draft_snapshot(self.draft)

        snapshot["findings"][1][
            "proposed_claim"
        ] = "A different claim."

        with self.assertRaisesRegex(
            DraftStoreError,
            "fingerprint mismatch",
        ):
            validate_draft_snapshot(snapshot)

    def test_changed_flag_mismatch_rejected(self):
        snapshot = build_draft_snapshot(self.draft)

        snapshot["findings"][1]["changed"] = False

        with self.assertRaisesRegex(
            DraftStoreError,
            "change flag mismatch",
        ):
            validate_draft_snapshot(snapshot)

    def test_unsafe_version_label_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaisesRegex(
                DraftStoreError,
                "Unsafe version label",
            ):
                load_versioned_draft(
                    "../multi_agent_scope_review_v1",
                    Path(directory),
                )


if __name__ == "__main__":
    unittest.main()
