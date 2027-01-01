
import io
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from incident_assistant.evaluation.run_three_role_evaluation import (
    main,
)


MODULE = (
    "incident_assistant.evaluation."
    "run_three_role_evaluation"
)


class TestRunThreeRoleEvaluation(unittest.TestCase):

    def make_result(self):
        preflight = SimpleNamespace(
            factual_atoms=[object(), object()],
            epistemic_atoms=[object()],
            absence_atoms=[object()],
        )

        execution = SimpleNamespace(
            preflight=preflight
        )

        metrics = SimpleNamespace(
            epistemic_tokens=125,
        )

        semantic_result = SimpleNamespace(
            execution=execution,
            runners=SimpleNamespace(
                metrics=metrics
            ),
            semantic_tokens=90,
        )

        return SimpleNamespace(
            architecture="single_agent",
            parents=[object(), object()],
            atoms=[object()] * 4,
            total_verified=4,
            decomposition_tokens=100,
            classification_tokens=80,
            known_tokens=395,
            semantic_result=semantic_result,
            status="three_role_semantically_verified",
        )

    def run_cli(self, args):
        output = io.StringIO()

        with redirect_stdout(output):
            code = main(args)

        return code, output.getvalue()

    @patch(f"{MODULE}.OpenAI")
    @patch(
        f"{MODULE}.execute_and_save_three_role_evaluation"
    )
    def test_successful_cli(
        self,
        mock_execute,
        mock_openai,
    ):
        with tempfile.TemporaryDirectory() as directory:
            target = Path(directory) / (
                "single_agent_three_role_evaluation.json"
            )

            mock_execute.return_value = (
                self.make_result(),
                target,
            )

            code, output = self.run_cli([
                "--architecture",
                "single_agent",
                "--output-dir",
                directory,
            ])

        self.assertEqual(code, 0)
        self.assertIn(
            "VERIFICATION SUMMARY",
            output,
        )
        self.assertIn(
            "Known token subtotal: 395",
            output,
        )
        self.assertIn(
            "Evaluation saved:",
            output,
        )

        mock_openai.assert_called_once()
        mock_execute.assert_called_once()

    @patch(f"{MODULE}.OpenAI")
    @patch(
        f"{MODULE}.execute_and_save_three_role_evaluation"
    )
    def test_existing_snapshot_blocks_execution(
        self,
        mock_execute,
        mock_openai,
    ):
        with tempfile.TemporaryDirectory() as directory:
            target = Path(directory) / (
                "single_agent_three_role_evaluation.json"
            )

            target.write_text(
                '{"existing": true}',
                encoding="utf-8",
            )

            code, output = self.run_cli([
                "--architecture",
                "single_agent",
                "--output-dir",
                directory,
            ])

            self.assertEqual(code, 1)
            self.assertIn(
                "snapshot already exists",
                output,
            )
            self.assertEqual(
                target.read_text(encoding="utf-8"),
                '{"existing": true}',
            )

        mock_openai.assert_not_called()
        mock_execute.assert_not_called()

    @patch(f"{MODULE}.OpenAI")
    @patch(
        f"{MODULE}.execute_and_save_three_role_evaluation"
    )
    def test_preflight_failure_reports_error(
        self,
        mock_execute,
        mock_openai,
    ):
        mock_execute.side_effect = ValueError(
            "Explicit record scope not extractable"
        )

        with tempfile.TemporaryDirectory() as directory:
            code, output = self.run_cli([
                "--architecture",
                "multi_agent",
                "--output-dir",
                directory,
            ])

        self.assertEqual(code, 1)
        self.assertIn(
            "EVALUATION FAILED",
            output,
        )
        self.assertIn(
            "Explicit record scope not extractable",
            output,
        )
        self.assertNotIn(
            "Evaluation saved:",
            output,
        )

    @patch(f"{MODULE}.OpenAI")
    @patch(
        f"{MODULE}.execute_and_save_three_role_evaluation"
    )
    def test_semantic_failure_reports_error(
        self,
        mock_execute,
        mock_openai,
    ):
        mock_execute.side_effect = ValueError(
            "Semantic preservation failed"
        )

        with tempfile.TemporaryDirectory() as directory:
            code, output = self.run_cli([
                "--architecture",
                "single_agent",
                "--output-dir",
                directory,
            ])

        self.assertEqual(code, 1)
        self.assertIn(
            "Semantic preservation failed",
            output,
        )

    @patch(f"{MODULE}.OpenAI")
    @patch(
        f"{MODULE}.execute_and_save_three_role_evaluation"
    )
    def test_missing_api_credentials_fails_safely(
        self,
        mock_execute,
        mock_openai,
    ):
        mock_openai.side_effect = RuntimeError(
            "API credentials unavailable"
        )

        with tempfile.TemporaryDirectory() as directory:
            code, output = self.run_cli([
                "--architecture",
                "single_agent",
                "--output-dir",
                directory,
            ])

        self.assertEqual(code, 1)
        self.assertIn(
            "API credentials unavailable",
            output,
        )
        mock_execute.assert_not_called()

    @patch(f"{MODULE}.OpenAI")
    @patch(
        f"{MODULE}.execute_and_save_three_role_evaluation"
    )
    def test_architecture_specific_output_path(
        self,
        mock_execute,
        mock_openai,
    ):
        mock_execute.side_effect = ValueError(
            "Test execution stopped"
        )

        with tempfile.TemporaryDirectory() as directory:
            code, output = self.run_cli([
                "--architecture",
                "multi_agent",
                "--output-dir",
                directory,
            ])

        self.assertEqual(code, 1)
        self.assertIn(
            "multi_agent_three_role_evaluation.json",
            output,
        )

    def test_invalid_architecture_rejected(self):
        with redirect_stdout(io.StringIO()):
            with self.assertRaises(SystemExit) as caught:
                main([
                    "--architecture",
                    "invalid",
                ])

        self.assertEqual(caught.exception.code, 2)


if __name__ == "__main__":
    unittest.main()
