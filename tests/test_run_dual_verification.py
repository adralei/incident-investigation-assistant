
import io
import unittest
from contextlib import redirect_stdout
from types import SimpleNamespace
from unittest.mock import patch

from incident_assistant.evaluation.run_dual_verification import (
    execute_dual_verification,
    print_dual_verification_result,
)


class TestRunDualVerification(unittest.TestCase):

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


if __name__ == "__main__":
    unittest.main()
