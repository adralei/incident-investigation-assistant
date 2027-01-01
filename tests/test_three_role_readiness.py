
import io
import unittest
from contextlib import redirect_stdout
from unittest.mock import patch

from incident_assistant.evaluation.claim_extractor import (
    ExtractedClaim,
)
from incident_assistant.evaluation.three_role_readiness import (
    ThreeRoleReadinessError,
    assess_three_role_readiness,
)
from incident_assistant.evaluation.run_three_role_readiness import (
    main,
)


MODULE = (
    "incident_assistant.evaluation."
    "run_three_role_readiness"
)


class TestThreeRoleReadiness(unittest.TestCase):

    def setUp(self):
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

    def assess(self):
        return assess_three_role_readiness(
            "multi_agent",
            [self.parent],
            self.sources,
        )

    def test_ambiguous_absence_warns(self):
        result = self.assess()

        self.assertEqual(result.status, "REVIEW")
        self.assertEqual(result.warning_count, 1)
        self.assertEqual(
            result.warnings[0].code,
            "POTENTIAL_AMBIGUOUS_ABSENCE",
        )

    def test_normal_factual_finding_ready(self):
        self.parent.claim = (
            "09:07 UTC'de GET /orders "
            "HTTP 500 ile başarısız oldu."
        )

        result = self.assess()

        self.assertEqual(result.status, "READY")
        self.assertEqual(result.warning_count, 0)
        self.assertEqual(result.source_count, 2)

    def test_missing_evidence_rejected(self):
        del self.sources["log-004"]

        with self.assertRaisesRegex(
            ThreeRoleReadinessError,
            "Missing evidence source",
        ):
            self.assess()

    def test_duplicate_parent_rejected(self):
        with self.assertRaisesRegex(
            ThreeRoleReadinessError,
            "Duplicate or invalid parent",
        ):
            assess_three_role_readiness(
                "multi_agent",
                [self.parent, self.parent],
                self.sources,
            )

    def test_empty_findings_rejected(self):
        with self.assertRaisesRegex(
            ThreeRoleReadinessError,
            "No saved findings",
        ):
            assess_three_role_readiness(
                "single_agent",
                [],
                self.sources,
            )

    @patch(f"{MODULE}.collect_evidence_records")
    @patch(f"{MODULE}.extract_saved_claims")
    def test_cli_review_status(
        self,
        mock_extract,
        mock_collect,
    ):
        mock_extract.return_value = [self.parent]
        mock_collect.return_value = self.sources

        output = io.StringIO()

        with redirect_stdout(output):
            exit_code = main([
                "--architecture",
                "multi_agent",
            ])

        self.assertEqual(exit_code, 2)
        self.assertIn(
            "POTENTIAL_AMBIGUOUS_ABSENCE",
            output.getvalue(),
        )
        self.assertIn("REVIEW", output.getvalue())

    @patch(f"{MODULE}.collect_evidence_records")
    @patch(f"{MODULE}.extract_saved_claims")
    def test_cli_ready_status(
        self,
        mock_extract,
        mock_collect,
    ):
        self.parent.claim = (
            "09:07 UTC'de HTTP 500 kaydı var."
        )

        mock_extract.return_value = [self.parent]
        mock_collect.return_value = self.sources

        output = io.StringIO()

        with redirect_stdout(output):
            exit_code = main([
                "--architecture",
                "single_agent",
            ])

        self.assertEqual(exit_code, 0)
        self.assertIn("READY", output.getvalue())


if __name__ == "__main__":
    unittest.main()
