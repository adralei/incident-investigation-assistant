
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from pydantic import ValidationError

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


class TestEvaluationStore(unittest.TestCase):

    def make_results(self):
        return [
            ReportClaimResult(
                claim_id="finding-001",
                claim="GET /orders returned HTTP 500",
                source_ids=["log-003"],
                judgment=ClaimJudgment(
                    label="supported",
                    explanation="The log confirms HTTP 500.",
                ),
                input_tokens=120,
                output_tokens=30,
            )
        ]

    def test_save_and_load(self):
        with TemporaryDirectory() as directory:
            output_dir = Path(directory)

            path = save_claim_evaluation(
                architecture="single_agent",
                model="test-model",
                results=self.make_results(),
                output_dir=output_dir,
            )

            self.assertTrue(path.exists())

            loaded = load_claim_evaluation(
                "single_agent",
                output_dir,
            )

            self.assertEqual(loaded.model, "test-model")
            self.assertEqual(loaded.scorecard.supported, 1)
            self.assertEqual(loaded.scorecard.total_claims, 1)
            self.assertEqual(
                loaded.results[0].claim_id,
                "finding-001",
            )

    def test_unknown_architecture_rejected(self):
        with TemporaryDirectory() as directory:
            with self.assertRaises(ValueError):
                save_claim_evaluation(
                    "../invalid",
                    "test-model",
                    self.make_results(),
                    Path(directory),
                )

    def test_missing_file_raises_error(self):
        with TemporaryDirectory() as directory:
            with self.assertRaises(FileNotFoundError):
                load_claim_evaluation(
                    "multi_agent",
                    Path(directory),
                )

    def test_invalid_json_rejected(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "single_agent_evaluation.json"
            path.write_text(
                '{"invalid": true}',
                encoding="utf-8",
            )

            with self.assertRaises(ValidationError):
                load_claim_evaluation(
                    "single_agent",
                    Path(directory),
                )

    def test_scorecard_mismatch_rejected(self):
        with TemporaryDirectory() as directory:
            output_dir = Path(directory)

            path = save_claim_evaluation(
                "single_agent",
                "test-model",
                self.make_results(),
                output_dir,
            )

            data = json.loads(
                path.read_text(encoding="utf-8")
            )
            data["scorecard"]["supported"] = 0

            path.write_text(
                json.dumps(data),
                encoding="utf-8",
            )

            with self.assertRaisesRegex(
                ValueError,
                "scorecard mismatch",
            ):
                load_claim_evaluation(
                    "single_agent",
                    output_dir,
                )


if __name__ == "__main__":
    unittest.main()
