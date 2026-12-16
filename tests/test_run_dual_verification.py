
import io
import unittest
from contextlib import redirect_stdout
from types import SimpleNamespace
from unittest.mock import patch
from pathlib import Path

from incident_assistant.evaluation.run_dual_verification import (
    execute_dual_verification,
    print_dual_verification_result,
)


class TestRunDualVerification(unittest.TestCase):
    """Dual verification komutunun çalıştırma, kayıt ve çıktı testleri."""

    @patch(
        "incident_assistant.evaluation."
        "run_dual_verification.run_dual_verified_pipeline"
    )
    @patch(
        "incident_assistant.evaluation."
        "run_dual_verification.collect_evidence_records"
    )
    def test_single_agent_execution(
        self, mock_collect, mock_pipeline
    ):
        sources = {"log-003": {"status_code": 500}}
        mock_collect.return_value = sources

        expected = object()
        mock_pipeline.return_value = expected

        client = object()

        result = execute_dual_verification(
            client,
            "single_agent",
        )

        self.assertIs(result, expected)
        mock_pipeline.assert_called_once_with(
            client,
            "single_agent",
            sources,
        )

    @patch(
        "incident_assistant.evaluation."
        "run_dual_verification.run_dual_verified_pipeline"
    )
    @patch(
        "incident_assistant.evaluation."
        "run_dual_verification.collect_evidence_records"
    )
    def test_multi_agent_execution(
        self, mock_collect, mock_pipeline
    ):
        mock_collect.return_value = {}
        mock_pipeline.return_value = object()

        execute_dual_verification(
            object(),
            "multi_agent",
        )

        self.assertEqual(
            mock_pipeline.call_args.args[1],
            "multi_agent",
        )

    @patch(
        "incident_assistant.evaluation."
        "run_dual_verification.run_dual_verified_pipeline"
    )
    @patch(
        "incident_assistant.evaluation."
        "run_dual_verification.collect_evidence_records"
    )
    def test_collection_failure_prevents_pipeline(
        self, mock_collect, mock_pipeline
    ):
        mock_collect.side_effect = RuntimeError(
            "Evidence unavailable"
        )

        with self.assertRaisesRegex(
            RuntimeError,
            "Evidence unavailable",
        ):
            execute_dual_verification(
                object(),
                "single_agent",
            )

        mock_pipeline.assert_not_called()

    def test_unknown_architecture_rejected(self):
        with self.assertRaisesRegex(
            ValueError,
            "Unknown architecture",
        ):
            execute_dual_verification(
                object(),
                "invalid",
            )

    def test_success_output(self):
        original = SimpleNamespace(
            atom_id="finding-001.a1",
            source_ids=["log-002"],
        )

        corrected = SimpleNamespace(
            atom_id="finding-001.a1",
            claim="GET /orders returned HTTP 500.",
            source_ids=["log-003"],
        )

        evidence_result = SimpleNamespace(
            judgment=SimpleNamespace(label="supported")
        )

        semantic_result = SimpleNamespace(
            parent_claim_id="finding-001",
            verdict="preserved",
            no_hallucination=True,
            no_omission=True,
            no_meaning_drift=True,
            explanation="All facts preserved.",
        )

        atomic_result = SimpleNamespace(
            architecture="single_agent",
            parents=[object()],
            original_atoms=[original],
            corrected_atoms=[corrected],
            workflow=SimpleNamespace(
                failed_atom_ids=["finding-001.a1"]
            ),
            repaired_count=1,
            repair_result=SimpleNamespace(
                final_results=[evidence_result],
                applied_sources={
                    "finding-001.a1": "log-003"
                },
            ),
            decomposition_input_tokens=250,
            decomposition_output_tokens=80,
            total_judge_tokens=400,
        )

        result = SimpleNamespace(
            atomic_result=atomic_result,
            semantic_batch=SimpleNamespace(
                judgments=[semantic_result]
            ),
            semantic_tokens=150,
            total_tokens=880,
        )

        output = io.StringIO()

        with redirect_stdout(output):
            print_dual_verification_result(result)

        text = output.getvalue()

        self.assertIn("Repaired atoms: 1", text)
        self.assertIn("Final sources: ['log-003']", text)
        self.assertIn("Semantic preservation: PRESERVED", text)
        self.assertIn("Overall status: DUAL VERIFIED", text)
        self.assertIn("Total tokens: 880", text)

    @patch(
        "incident_assistant.evaluation."
        "run_dual_verification.print_dual_verification_result"
    )
    @patch(
        "incident_assistant.evaluation."
        "run_dual_verification.save_dual_evaluation"
    )
    @patch(
        "incident_assistant.evaluation."
        "run_dual_verification.execute_dual_verification"
    )
    @patch(
        "incident_assistant.evaluation."
        "run_dual_verification.OpenAI"
    )
    def test_successful_result_saved(
        self,
        mock_openai,
        mock_execute,
        mock_save,
        mock_print,
    ):
        from incident_assistant.evaluation.run_dual_verification import (
            main,
        )

        expected_result = object()
        saved_path = Path(
            "evals/results/single_agent_dual_evaluation.json"
        )

        mock_execute.return_value = expected_result
        mock_save.return_value = saved_path

        output = io.StringIO()

        with redirect_stdout(output):
            main(["--architecture", "single_agent"])

        mock_execute.assert_called_once_with(
            mock_openai.return_value,
            "single_agent",
        )
        mock_save.assert_called_once_with(expected_result)
        mock_print.assert_called_once_with(expected_result)

        self.assertIn(
            "Evaluation saved:",
            output.getvalue(),
        )

    @patch(
        "incident_assistant.evaluation."
        "run_dual_verification.save_dual_evaluation"
    )
    @patch(
        "incident_assistant.evaluation."
        "run_dual_verification.execute_dual_verification"
    )
    @patch(
        "incident_assistant.evaluation."
        "run_dual_verification.OpenAI"
    )
    def test_verification_failure_prevents_save(
        self,
        mock_openai,
        mock_execute,
        mock_save,
    ):
        from incident_assistant.evaluation.run_dual_verification import (
            main,
        )

        mock_execute.side_effect = RuntimeError(
            "Semantic preservation failed"
        )

        with self.assertRaisesRegex(
            RuntimeError,
            "Semantic preservation failed",
        ):
            main(["--architecture", "single_agent"])

        mock_save.assert_not_called()

    @patch(
        "incident_assistant.evaluation."
        "run_dual_verification.print_dual_verification_result"
    )
    @patch(
        "incident_assistant.evaluation."
        "run_dual_verification.save_dual_evaluation"
    )
    @patch(
        "incident_assistant.evaluation."
        "run_dual_verification.execute_dual_verification"
    )
    @patch(
        "incident_assistant.evaluation."
        "run_dual_verification.OpenAI"
    )
    def test_save_failure_prevents_success_output(
        self,
        mock_openai,
        mock_execute,
        mock_save,
        mock_print,
    ):
        from incident_assistant.evaluation.run_dual_verification import (
            main,
        )

        mock_execute.return_value = object()
        mock_save.side_effect = OSError(
            "Unable to write evaluation"
        )

        with self.assertRaisesRegex(
            OSError,
            "Unable to write evaluation",
        ):
            main(["--architecture", "single_agent"])

        mock_print.assert_not_called()


if __name__ == "__main__":
    unittest.main()
