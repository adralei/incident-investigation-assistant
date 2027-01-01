
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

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
    save_versioned_draft,
    load_versioned_draft,
)
from incident_assistant.evaluation.three_role_report_selection import (
    ReportApprovalRequired,
    ReportSelectionError,
    inspect_pending_draft,
    select_three_role_report,
)


MODULE = (
    "incident_assistant.evaluation."
    "three_role_report_selection"
)


class TestThreeRoleReportSelection(unittest.TestCase):

    def setUp(self):
        self.original_text = (
            "GET /orders HTTP 500 döndürdü. "
            "Kayıtlarda hata ayrıntısı bulunmuyor."
        )

        self.parents = [
            ExtractedClaim(
                claim_id="finding-002",
                claim=self.original_text,
                source_ids=["log-003", "log-004"],
                claim_type="finding",
            )
        ]

        self.proposal = RemediationProposal(
            claim_id="finding-002",
            original_claim=self.original_text,
            source_ids=("log-003", "log-004"),
            proposed_statement=(
                "İncelenen log-003 ve log-004 kayıtlarında "
                "yapılandırılmış hata diagnostik "
                "bilgisi bulunmuyor."
            ),
            status="proposal_requires_review",
            reason="Scoped assertion proposed.",
        )

        self.version = "multi_agent_scope_review_v1"

    def create_draft(self, directory):
        draft = build_versioned_report_draft(
            "multi_agent",
            self.parents,
            (self.proposal,),
            version_label=self.version,
        )

        save_versioned_draft(
            draft,
            Path(directory),
        )

        return load_versioned_draft(
            self.version,
            Path(directory),
        )

    @patch(f"{MODULE}.extract_saved_claims")
    def test_original_report_selected(
        self,
        mock_extract,
    ):
        mock_extract.return_value = self.parents

        selection = select_three_role_report(
            "multi_agent",
            version="original",
        )

        self.assertEqual(
            selection.version,
            "original",
        )
        self.assertEqual(
            selection.approval_status,
            "not_required",
        )
        self.assertEqual(
            selection.parents,
            tuple(self.parents),
        )

        mock_extract.assert_called_once_with(
            "multi_agent"
        )

    def test_draft_inspection_is_not_executable(self):
        with tempfile.TemporaryDirectory() as directory:
            snapshot = self.create_draft(directory)

            inspection = inspect_pending_draft(
                "multi_agent",
                self.version,
                output_dir=Path(directory),
                expected_sha256=snapshot["content_sha256"],
            )

        self.assertFalse(inspection.executable)
        self.assertEqual(
            inspection.status,
            "pending_human_approval",
        )
        self.assertEqual(
            inspection.changed_finding_ids,
            ("finding-002",),
        )

    def test_pending_draft_is_blocked(self):
        with tempfile.TemporaryDirectory() as directory:
            snapshot = self.create_draft(directory)

            with self.assertRaises(
                ReportApprovalRequired
            ):
                select_three_role_report(
                    "multi_agent",
                    version=self.version,
                    output_dir=Path(directory),
                    expected_sha256=snapshot["content_sha256"],
                )

    def test_wrong_fingerprint_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            self.create_draft(directory)

            with self.assertRaisesRegex(
                ReportSelectionError,
                "fingerprint does not match",
            ):
                inspect_pending_draft(
                    "multi_agent",
                    self.version,
                    output_dir=Path(directory),
                    expected_sha256="0" * 64,
                )

    def test_wrong_architecture_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            self.create_draft(directory)

            with self.assertRaisesRegex(
                ReportSelectionError,
                "architecture mismatch",
            ):
                inspect_pending_draft(
                    "single_agent",
                    self.version,
                    output_dir=Path(directory),
                )

    @patch(f"{MODULE}.extract_saved_claims")
    def test_empty_original_rejected(
        self,
        mock_extract,
    ):
        mock_extract.return_value = []

        with self.assertRaisesRegex(
            ReportSelectionError,
            "no findings",
        ):
            select_three_role_report(
                "single_agent",
            )

    def test_draft_hash_cannot_authorize_original(self):
        with self.assertRaisesRegex(
            ReportSelectionError,
            "cannot be used",
        ):
            select_three_role_report(
                "multi_agent",
                version="original",
                expected_sha256="0" * 64,
            )


if __name__ == "__main__":
    unittest.main()
