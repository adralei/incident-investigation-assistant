
import unittest

from incident_assistant.evaluation.evaluate_claims import (
    ClaimJudgment,
)
from incident_assistant.evaluation.report_claim_judge import (
    ReportClaimResult,
)
from incident_assistant.evaluation.claim_scorecard import (
    build_claim_scorecard,
)


class TestClaimScorecard(unittest.TestCase):

    def make_result(
        self,
        claim_id,
        label,
        input_tokens=100,
        output_tokens=20,
    ):
        return ReportClaimResult(
            claim_id=claim_id,
            claim="Example incident claim",
            source_ids=["log-003"],
            judgment=ClaimJudgment(
                label=label,
                explanation="Test judgment",
            ),
            input_tokens=input_tokens,
            output_tokens=output_tokens,
        )

    def test_mixed_judgments(self):
        results = [
            self.make_result("c1", "supported"),
            self.make_result("c2", "supported"),
            self.make_result("c3", "contradicted"),
            self.make_result("c4", "insufficient_evidence"),
        ]

        scorecard = build_claim_scorecard(results)

        self.assertEqual(scorecard.total_claims, 4)
        self.assertEqual(scorecard.supported, 2)
        self.assertEqual(scorecard.contradicted, 1)
        self.assertEqual(scorecard.insufficient_evidence, 1)

        self.assertAlmostEqual(scorecard.support_rate, 0.5)
        self.assertAlmostEqual(scorecard.contradiction_rate, 0.25)
        self.assertAlmostEqual(scorecard.insufficient_rate, 0.25)

    def test_token_aggregation(self):
        results = [
            self.make_result("c1", "supported", 120, 30),
            self.make_result("c2", "supported", 150, 40),
        ]

        scorecard = build_claim_scorecard(results)

        self.assertEqual(scorecard.input_tokens, 270)
        self.assertEqual(scorecard.output_tokens, 70)

    def test_empty_results(self):
        scorecard = build_claim_scorecard([])

        self.assertEqual(scorecard.total_claims, 0)
        self.assertEqual(scorecard.support_rate, 0.0)
        self.assertEqual(scorecard.input_tokens, 0)

    def test_duplicate_claim_ids_rejected(self):
        results = [
            self.make_result("c1", "supported"),
            self.make_result("c1", "contradicted"),
        ]

        with self.assertRaisesRegex(
            ValueError,
            "Duplicate claim IDs",
        ):
            build_claim_scorecard(results)

    def test_all_supported(self):
        results = [
            self.make_result("c1", "supported"),
            self.make_result("c2", "supported"),
        ]

        scorecard = build_claim_scorecard(results)

        self.assertEqual(scorecard.support_rate, 1.0)
        self.assertEqual(scorecard.contradiction_rate, 0.0)
        self.assertEqual(scorecard.insufficient_rate, 0.0)


if __name__ == "__main__":
    unittest.main()
