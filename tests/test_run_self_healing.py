
import io
import unittest
from contextlib import redirect_stdout
from types import SimpleNamespace
from unittest.mock import patch

from incident_assistant.evaluation.run_self_healing import (
    execute_self_healing_report,
    print_self_healing_result,
)


class TestRunSelfHealing(unittest.TestCase):

    @patch(
        "incident_assistant.evaluation."
        "run_self_healing.run_self_healing_atomic_pipeline"
    )
    @patch(
        "incident_assistant.evaluation."
        "run_self_healing.collect_evidence_records"
    )
    def test_single_agent_execution(
        self, mock_collect, mock_pipeline
    ):
        sources = {"log-003": {"status_code": 500}}
        mock_collect.return_value = sources

        expected = object()
        mock_pipeline.return_value = expected

        client = object()

        result = execute_self_healing_report(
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
        "run_self_healing.run_self_healing_atomic_pipeline"
    )
    @patch(
        "incident_assistant.evaluation."
        "run_self_healing.collect_evidence_records"
    )
    def test_multi_agent_execution(
        self, mock_collect, mock_pipeline
    ):
        mock_collect.return_value = {}
        mock_pipeline.return_value = object()

        execute_self_healing_report(
            object(),
            "multi_agent",
        )

        self.assertEqual(
            mock_pipeline.call_args.args[1],
            "multi_agent",
        )

    @patch(
        "incident_assistant.evaluation."
        "run_self_healing.run_self_healing_atomic_pipeline"
    )
    @patch(
        "incident_assistant.evaluation."
        "run_self_healing.collect_evidence_records"
    )
    def test_source_failure_prevents_pipeline(
        self, mock_collect, mock_pipeline
    ):
        mock_collect.side_effect = RuntimeError(
            "Evidence collection failed"
        )

        with self.assertRaisesRegex(
            RuntimeError,
            "Evidence collection failed",
        ):
            execute_self_healing_report(
                object(),
                "single_agent",
            )

        mock_pipeline.assert_not_called()

    def test_unknown_architecture_rejected(self):
        with self.assertRaisesRegex(
            ValueError,
            "Unknown architecture",
        ):
            execute_self_healing_report(
                object(),
                "unknown",
            )

    def test_success_output_contains_verification(self):
        atom = SimpleNamespace(
            atom_id="finding-001.a1",
            claim="GET /orders returned HTTP 500.",
            source_ids=["log-003"],
        )
        original = SimpleNamespace(
            atom_id="finding-001.a1",
            source_ids=["log-002"],
        )
        judgment = SimpleNamespace(
            judgment=SimpleNamespace(
                label="supported",
                explanation="Evidence supports the claim.",
            )
        )

        result = SimpleNamespace(
            architecture="single_agent",
            parents=[object()],
            original_atoms=[original],
            corrected_atoms=[atom],
            workflow=SimpleNamespace(
                failed_atom_ids=["finding-001.a1"]
            ),
            repair_result=SimpleNamespace(
                final_results=[judgment],
                applied_sources={
                    "finding-001.a1": "log-003"
                },
            ),
            repaired_count=1,
            decomposition_input_tokens=250,
            decomposition_output_tokens=80,
            total_judge_tokens=400,
            total_tokens=730,
        )

        output = io.StringIO()

        with redirect_stdout(output):
            print_self_healing_result(result)

        text = output.getvalue()

        self.assertIn("Repaired atoms: 1", text)
        self.assertIn("Final sources: ['log-003']", text)
        self.assertIn("Evidence verification: VERIFIED", text)
        self.assertIn(
            "Parent-child semantic coverage: NOT VERIFIED",
            text,
        )


if __name__ == "__main__":
    unittest.main()
