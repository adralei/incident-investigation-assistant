
import unittest
from unittest.mock import patch

from incident_assistant.evaluation.atomic_claims import (
    AtomicClaim,
)
from incident_assistant.evaluation.claim_extractor import (
    ExtractedClaim,
)
from incident_assistant.evaluation.evaluate_claims import (
    ClaimJudgment,
)
from incident_assistant.evaluation.report_claim_judge import (
    ReportClaimResult,
)
from incident_assistant.evaluation.atomic_evidence_verification import (
    AtomicEvidenceVerificationError,
)
from incident_assistant.evaluation.verified_atomic_pipeline import (
    run_verified_decomposition,
)


class TestVerifiedAtomicPipeline(unittest.TestCase):

    def setUp(self):
        self.parent = ExtractedClaim(
            claim_id="finding-001",
            claim="GET /orders returned HTTP 500.",
            source_ids=["log-003"],
            claim_type="finding",
        )

        self.atom = AtomicClaim(
            atom_id="finding-001.a1",
            parent_claim_id="finding-001",
            claim="GET /orders returned HTTP 500.",
            source_ids=["log-003"],
        )

        self.sources = {
            "log-003": {
                "log_id": "log-003",
                "status_code": 500,
                "message": "GET /orders failed",
            }
        }

    def make_judgment(self):
        return ReportClaimResult(
            claim_id="finding-001.a1",
            claim=self.atom.claim,
            source_ids=["log-003"],
            judgment=ClaimJudgment(
                label="supported",
                explanation="The evidence supports the claim.",
            ),
            input_tokens=120,
            output_tokens=30,
        )

    @patch(
        "incident_assistant.evaluation."
        "verified_atomic_pipeline.verify_atomic_evidence"
    )
    @patch(
        "incident_assistant.evaluation."
        "verified_atomic_pipeline.run_decomposition"
    )
    def test_successful_pipeline(
        self, mock_decompose, mock_verify
    ):
        mock_decompose.return_value = (
            [self.parent], [self.atom], 250, 80
        )
        mock_verify.return_value = [self.make_judgment()]

        result = run_verified_decomposition(
            object(), "single_agent", self.sources
        )

        self.assertEqual(len(result["atoms"]), 1)
        self.assertEqual(len(result["judgments"]), 1)
        self.assertEqual(
            result["decomposition_input_tokens"], 250
        )
        self.assertEqual(result["judge_input_tokens"], 120)
        self.assertEqual(result["judge_output_tokens"], 30)

        mock_verify.assert_called_once()

    @patch(
        "incident_assistant.evaluation."
        "verified_atomic_pipeline.verify_atomic_evidence"
    )
    @patch(
        "incident_assistant.evaluation."
        "verified_atomic_pipeline.run_decomposition"
    )
    def test_verification_failure_propagates(
        self, mock_decompose, mock_verify
    ):
        mock_decompose.return_value = (
            [self.parent], [self.atom], 250, 80
        )
        mock_verify.side_effect = (
            AtomicEvidenceVerificationError(
                "Atomic evidence verification failed"
            )
        )

        with self.assertRaises(
            AtomicEvidenceVerificationError
        ):
            run_verified_decomposition(
                object(), "single_agent", self.sources
            )

    @patch(
        "incident_assistant.evaluation."
        "verified_atomic_pipeline.verify_atomic_evidence"
    )
    @patch(
        "incident_assistant.evaluation."
        "verified_atomic_pipeline.run_decomposition"
    )
    def test_missing_report_prevents_verification(
        self, mock_decompose, mock_verify
    ):
        mock_decompose.side_effect = FileNotFoundError(
            "Report missing"
        )

        with self.assertRaises(FileNotFoundError):
            run_verified_decomposition(
                object(), "single_agent", self.sources
            )

        mock_verify.assert_not_called()

    @patch(
        "incident_assistant.evaluation."
        "verified_atomic_pipeline.verify_atomic_evidence"
    )
    @patch(
        "incident_assistant.evaluation."
        "verified_atomic_pipeline.run_decomposition"
    )
    def test_sources_forwarded(
        self, mock_decompose, mock_verify
    ):
        mock_decompose.return_value = (
            [self.parent], [self.atom], 250, 80
        )
        mock_verify.return_value = [self.make_judgment()]

        run_verified_decomposition(
            object(), "multi_agent", self.sources
        )

        self.assertIs(
            mock_verify.call_args.args[2],
            self.sources,
        )
        mock_decompose.assert_called_once()
        self.assertEqual(
            mock_decompose.call_args.args[1],
            "multi_agent",
        )


if __name__ == "__main__":
    unittest.main()
