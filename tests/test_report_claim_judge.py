
import unittest
from unittest.mock import patch

from incident_assistant.evaluation.evidence_packet import (
    EvidencePacket,
    EvidenceRecord,
)
from incident_assistant.evaluation.evaluate_claims import (
    ClaimJudgment,
)
from incident_assistant.evaluation.report_claim_judge import (
    judge_evidence_packets,
)


class TestReportClaimJudge(unittest.TestCase):

    def make_packet(self):
        return EvidencePacket(
            claim_id="finding-001",
            claim="GET /orders returned HTTP 500",
            evidence=[
                EvidenceRecord(
                    source_id="log-003",
                    record={
                        "log_id": "log-003",
                        "status_code": 500,
                        "message": "GET /orders failed",
                    },
                )
            ],
        )

    @patch(
        "incident_assistant.evaluation."
        "report_claim_judge.evaluate_case"
    )
    def test_supported_claim(self, mock_evaluate):
        mock_evaluate.return_value = (
            ClaimJudgment(
                label="supported",
                explanation="HTTP 500 matches the log.",
            ),
            120,
            30,
        )

        results = judge_evidence_packets(
            client=object(),
            packets=[self.make_packet()],
        )

        self.assertEqual(len(results), 1)
        self.assertEqual(
            results[0].judgment.label,
            "supported",
        )
        self.assertEqual(results[0].input_tokens, 120)

        case = mock_evaluate.call_args.args[1]
        sources = mock_evaluate.call_args.args[2]

        self.assertEqual(
            case["source_ids"],
            ["log-003"],
        )
        self.assertEqual(
            sources["log-003"]["status_code"],
            500,
        )

    @patch(
        "incident_assistant.evaluation."
        "report_claim_judge.evaluate_case"
    )
    def test_contradicted_claim(self, mock_evaluate):
        mock_evaluate.return_value = (
            ClaimJudgment(
                label="contradicted",
                explanation="Claim conflicts with evidence.",
            ),
            100,
            25,
        )

        results = judge_evidence_packets(
            client=object(),
            packets=[self.make_packet()],
        )

        self.assertEqual(
            results[0].judgment.label,
            "contradicted",
        )

    @patch(
        "incident_assistant.evaluation."
        "report_claim_judge.evaluate_case"
    )
    def test_missing_judgment_rejected(self, mock_evaluate):
        mock_evaluate.return_value = (None, 0, 0)

        with self.assertRaises(RuntimeError):
            judge_evidence_packets(
                client=object(),
                packets=[self.make_packet()],
            )

    @patch(
        "incident_assistant.evaluation."
        "report_claim_judge.evaluate_case"
    )
    def test_evaluation_error_propagates(self, mock_evaluate):
        mock_evaluate.side_effect = RuntimeError(
            "Judge service unavailable"
        )

        with self.assertRaisesRegex(
            RuntimeError,
            "Judge service unavailable",
        ):
            judge_evidence_packets(
                client=object(),
                packets=[self.make_packet()],
            )


if __name__ == "__main__":
    unittest.main()
