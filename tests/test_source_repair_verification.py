
import unittest
from unittest.mock import patch

from incident_assistant.evaluation.evaluate_claims import (
    ClaimJudgment,
)
from incident_assistant.evaluation.report_claim_judge import (
    ReportClaimResult,
)
from incident_assistant.evaluation.source_repair import (
    SourceRepairCandidate,
)
from incident_assistant.evaluation.source_repair_verification import (
    verify_source_repair_candidates,
)


class TestSourceRepairVerification(unittest.TestCase):

    def setUp(self):
        self.candidates = [
            SourceRepairCandidate(
                atom_id="finding-003.a1",
                parent_claim_id="finding-003",
                claim="GET /orders returned HTTP 500 at 09:07.",
                original_source_ids=["log-002"],
                candidate_source_id="log-003",
                candidate_record={
                    "log_id": "log-003",
                    "status_code": 500,
                },
            ),
            SourceRepairCandidate(
                atom_id="finding-003.a1",
                parent_claim_id="finding-003",
                claim="GET /orders returned HTTP 500 at 09:07.",
                original_source_ids=["log-002"],
                candidate_source_id="log-004",
                candidate_record={
                    "log_id": "log-004",
                    "status_code": 500,
                },
            ),
        ]

    def make_result(self, index, label):
        candidate = self.candidates[index - 1]

        return ReportClaimResult(
            claim_id=(
                f"finding-003.a1.candidate-{index:03d}"
            ),
            claim=candidate.claim,
            source_ids=[candidate.candidate_source_id],
            judgment=ClaimJudgment(
                label=label,
                explanation="Candidate evidence checked.",
            ),
            input_tokens=100,
            output_tokens=20,
        )

    @patch(
        "incident_assistant.evaluation."
        "source_repair_verification.judge_evidence_packets"
    )
    def test_single_supported_candidate(self, mock_judge):
        mock_judge.return_value = [
            self.make_result(1, "supported"),
            self.make_result(2, "insufficient_evidence"),
        ]

        decisions = verify_source_repair_candidates(
            object(),
            self.candidates,
        )

        self.assertEqual(len(decisions), 1)
        self.assertEqual(
            decisions[0].status,
            "proposed",
        )
        self.assertEqual(
            decisions[0].selected_source_id,
            "log-003",
        )

        packets = mock_judge.call_args.args[1]
        self.assertEqual(len(packets), 2)

    @patch(
        "incident_assistant.evaluation."
        "source_repair_verification.judge_evidence_packets"
    )
    def test_no_supported_candidate(self, mock_judge):
        mock_judge.return_value = [
            self.make_result(1, "insufficient_evidence"),
            self.make_result(2, "contradicted"),
        ]

        decisions = verify_source_repair_candidates(
            object(),
            self.candidates,
        )

        self.assertEqual(
            decisions[0].status,
            "no_match",
        )
        self.assertIsNone(
            decisions[0].selected_source_id
        )

    @patch(
        "incident_assistant.evaluation."
        "source_repair_verification.judge_evidence_packets"
    )
    def test_ambiguous_candidates(self, mock_judge):
        mock_judge.return_value = [
            self.make_result(1, "supported"),
            self.make_result(2, "supported"),
        ]

        decisions = verify_source_repair_candidates(
            object(),
            self.candidates,
        )

        self.assertEqual(
            decisions[0].status,
            "ambiguous",
        )
        self.assertIsNone(
            decisions[0].selected_source_id
        )

    @patch(
        "incident_assistant.evaluation."
        "source_repair_verification.judge_evidence_packets"
    )
    def test_incomplete_results_rejected(self, mock_judge):
        mock_judge.return_value = [
            self.make_result(1, "supported"),
        ]

        with self.assertRaisesRegex(
            RuntimeError,
            "coverage mismatch",
        ):
            verify_source_repair_candidates(
                object(),
                self.candidates,
            )

    @patch(
        "incident_assistant.evaluation."
        "source_repair_verification.judge_evidence_packets"
    )
    def test_wrong_evidence_rejected(self, mock_judge):
        first = self.make_result(1, "supported")
        first.source_ids = ["log-999"]

        mock_judge.return_value = [
            first,
            self.make_result(2, "insufficient_evidence"),
        ]

        with self.assertRaisesRegex(
            RuntimeError,
            "evidence mismatch",
        ):
            verify_source_repair_candidates(
                object(),
                self.candidates,
            )

    @patch(
        "incident_assistant.evaluation."
        "source_repair_verification.judge_evidence_packets"
    )
    def test_empty_candidates_skip_judge(self, mock_judge):
        decisions = verify_source_repair_candidates(
            object(),
            [],
        )

        self.assertEqual(decisions, [])
        mock_judge.assert_not_called()


if __name__ == "__main__":
    unittest.main()
