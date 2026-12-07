
import unittest
from unittest.mock import patch

from incident_assistant.evaluation.atomic_claims import (
    AtomicClaim,
)
from incident_assistant.evaluation.evidence_packet import (
    MissingEvidenceError,
)
from incident_assistant.evaluation.evaluate_claims import (
    ClaimJudgment,
)
from incident_assistant.evaluation.report_claim_judge import (
    ReportClaimResult,
)
from incident_assistant.evaluation.atomic_evidence_verification import (
    AtomicEvidenceVerificationError,
    verify_atomic_evidence,
)


class TestAtomicEvidenceVerification(unittest.TestCase):

    def setUp(self):
        self.sources = {
            "log-002": {
                "log_id": "log-002",
                "status_code": 200,
                "message": "GET /orders completed",
            },
            "log-003": {
                "log_id": "log-003",
                "status_code": 500,
                "message": "GET /orders failed",
            },
        }

    def make_atom(self, source_id="log-003"):
        return AtomicClaim(
            atom_id="finding-001.a1",
            parent_claim_id="finding-001",
            claim="GET /orders returned HTTP 500.",
            source_ids=[source_id],
        )

    def make_result(self, label="supported"):
        return ReportClaimResult(
            claim_id="finding-001.a1",
            claim="GET /orders returned HTTP 500.",
            source_ids=["log-003"],
            judgment=ClaimJudgment(
                label=label,
                explanation="Evidence checked.",
            ),
            input_tokens=100,
            output_tokens=20,
        )

    @patch(
        "incident_assistant.evaluation."
        "atomic_evidence_verification.judge_evidence_packets"
    )
    def test_supported_atom_accepted(self, mock_judge):
        mock_judge.return_value = [
            self.make_result("supported")
        ]

        results = verify_atomic_evidence(
            object(),
            [self.make_atom()],
            self.sources,
        )

        self.assertEqual(len(results), 1)
        self.assertEqual(
            results[0].judgment.label,
            "supported",
        )

        packets = mock_judge.call_args.args[1]
        self.assertEqual(
            packets[0].evidence[0].source_id,
            "log-003",
        )

    @patch(
        "incident_assistant.evaluation."
        "atomic_evidence_verification.judge_evidence_packets"
    )
    def test_wrong_source_rejected(self, mock_judge):
        mock_judge.return_value = [
            self.make_result("contradicted")
        ]

        with self.assertRaises(
            AtomicEvidenceVerificationError
        ):
            verify_atomic_evidence(
                object(),
                [self.make_atom("log-002")],
                self.sources,
            )

    @patch(
        "incident_assistant.evaluation."
        "atomic_evidence_verification.judge_evidence_packets"
    )
    def test_missing_source_prevents_judge(self, mock_judge):
        with self.assertRaises(MissingEvidenceError):
            verify_atomic_evidence(
                object(),
                [self.make_atom("log-999")],
                self.sources,
            )

        mock_judge.assert_not_called()

    @patch(
        "incident_assistant.evaluation."
        "atomic_evidence_verification.judge_evidence_packets"
    )
    def test_incomplete_judgments_rejected(self, mock_judge):
        mock_judge.return_value = []

        with self.assertRaisesRegex(
            RuntimeError,
            "coverage mismatch",
        ):
            verify_atomic_evidence(
                object(),
                [self.make_atom()],
                self.sources,
            )

    def test_empty_atoms_rejected(self):
        with self.assertRaisesRegex(
            ValueError,
            "No atomic claims",
        ):
            verify_atomic_evidence(
                object(),
                [],
                self.sources,
            )

    @patch(
        "incident_assistant.evaluation."
        "atomic_evidence_verification.judge_evidence_packets"
    )
        
    def test_multiple_failures_reported(self, mock_judge):
        atoms = [
            self.make_atom("log-002"),
            AtomicClaim(
                atom_id="finding-001.a2",
                parent_claim_id="finding-001",
                claim="POST /checkout returned HTTP 500.",
                source_ids=["log-003"],
            ),
        ]

        first_result = self.make_result(
            "insufficient_evidence"
        )
        first_result.source_ids = ["log-002"]

        second_result = ReportClaimResult(
            claim_id="finding-001.a2",
            claim="POST /checkout returned HTTP 500.",
            source_ids=["log-003"],
            judgment=ClaimJudgment(
                label="contradicted",
                explanation="Wrong endpoint in evidence.",
            ),
            input_tokens=100,
            output_tokens=20,
        )

        mock_judge.return_value = [
            first_result,
            second_result,
        ]

        with self.assertRaises(
            AtomicEvidenceVerificationError
        ) as context:
            verify_atomic_evidence(
                object(),
                atoms,
                self.sources,
            )

        message = str(context.exception)

        self.assertIn("2/2 claims", message)
        self.assertIn("finding-001.a1", message)
        self.assertIn("finding-001.a2", message)
        self.assertIn("insufficient_evidence", message)
        self.assertIn("contradicted", message)
        self.assertIn("log-002", message)
        self.assertIn("log-003", message)


if __name__ == "__main__":
    unittest.main()
