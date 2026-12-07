
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from incident_assistant.evaluation.evaluate_claims import (
    ClaimJudgment,
)
from incident_assistant.evaluation.report_claim_judge import (
    ReportClaimResult,
)
from incident_assistant.evaluation.evaluation_store import (
    load_claim_evaluation,
    save_claim_evaluation,
)
from incident_assistant.evaluation.compare_claim_evaluations import (
    compare_evaluations,
    compare_saved_evaluations,
    format_delta,
)


class TestCompareClaimEvaluations(unittest.TestCase):

    def make_results(self, labels):
        results = []

        for index, label in enumerate(labels, start=1):
            results.append(
                ReportClaimResult(
                    claim_id=f"finding-{index:03d}",
                    claim=f"Example claim {index}",
                    source_ids=["log-003"],
                    judgment=ClaimJudgment(
                        label=label,
                        explanation="Test evaluation",
                    ),
                    input_tokens=100,
                    output_tokens=20,
                )
            )

        return results

    def save_pair(self, output_dir, single_labels, multi_labels):
        save_claim_evaluation(
            architecture="single_agent",
            model="test-model",
            results=self.make_results(single_labels),
            output_dir=output_dir,
        )

        save_claim_evaluation(
            architecture="multi_agent",
            model="test-model",
            results=self.make_results(multi_labels),
            output_dir=output_dir,
        )

    def test_quality_rate_differences(self):
        with TemporaryDirectory() as directory:
            output_dir = Path(directory)

            self.save_pair(
                output_dir,
                ["supported", "contradicted"],
                ["supported", "supported"],
            )

            result = compare_saved_evaluations(output_dir)

            self.assertAlmostEqual(
                result.support_rate_delta,
                0.5,
            )
            self.assertAlmostEqual(
                result.contradiction_rate_delta,
                -0.5,
            )
            self.assertAlmostEqual(
                result.insufficient_rate_delta,
                0.0,
            )

    def test_token_differences(self):
        with TemporaryDirectory() as directory:
            output_dir = Path(directory)

            self.save_pair(
                output_dir,
                ["supported"],
                ["supported", "supported"],
            )

            result = compare_saved_evaluations(output_dir)

            self.assertEqual(result.single_judge_tokens, 120)
            self.assertEqual(result.multi_judge_tokens, 240)
            self.assertEqual(result.judge_token_delta, 120)

    def test_empty_evaluation_returns_no_rate_delta(self):
        with TemporaryDirectory() as directory:
            output_dir = Path(directory)

            self.save_pair(
                output_dir,
                [],
                ["supported"],
            )

            result = compare_saved_evaluations(output_dir)

            self.assertIsNone(result.support_rate_delta)
            self.assertIsNone(result.contradiction_rate_delta)
            self.assertEqual(format_delta(None), "N/A")

    def test_wrong_architecture_rejected(self):
        with TemporaryDirectory() as directory:
            output_dir = Path(directory)

            self.save_pair(
                output_dir,
                ["supported"],
                ["supported"],
            )

            single = load_claim_evaluation(
                "single_agent", output_dir
            )
            multi = load_claim_evaluation(
                "multi_agent", output_dir
            )

            with self.assertRaises(ValueError):
                compare_evaluations(multi, single)

    def test_missing_evaluation_file(self):
        with TemporaryDirectory() as directory:
            with self.assertRaises(FileNotFoundError):
                compare_saved_evaluations(Path(directory))


if __name__ == "__main__":
    unittest.main()
