
import io
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from incident_assistant.evaluation.run_role_aware_verification import (
    execute_role_aware_verification,
    print_role_aware_result,
    main,
)


MODULE = "incident_assistant.evaluation.run_role_aware_verification"


class TestRunRoleAwareVerification(unittest.TestCase):

    @patch(f"{MODULE}.run_role_aware_dual_pipeline")
    @patch(f"{MODULE}.collect_evidence_records")
    def test_multi_agent_execution(
        self, mock_collect, mock_pipeline
    ):
        sources = {"dep-001": {"status": "succeeded"}}
        mock_collect.return_value = sources

        expected = object()
        mock_pipeline.return_value = expected

        client = object()

        result = execute_role_aware_verification(
            client, "multi_agent"
        )

        self.assertIs(result, expected)

        mock_pipeline.assert_called_once_with(
            client,
            "multi_agent",
            sources,
        )

    @patch(f"{MODULE}.run_role_aware_dual_pipeline")
    @patch(f"{MODULE}.collect_evidence_records")
    def test_single_agent_execution(
        self, mock_collect, mock_pipeline
    ):
        mock_collect.return_value = {}
        mock_pipeline.return_value = object()

        execute_role_aware_verification(
            object(), "single_agent"
        )

        self.assertEqual(
            mock_pipeline.call_args.args[1],
            "single_agent",
        )

    @patch(f"{MODULE}.run_role_aware_dual_pipeline")
    @patch(f"{MODULE}.collect_evidence_records")
    def test_collection_failure_prevents_pipeline(
        self, mock_collect, mock_pipeline
    ):
        mock_collect.side_effect = RuntimeError(
            "Evidence unavailable"
        )

        with self.assertRaisesRegex(
            RuntimeError, "Evidence unavailable"
        ):
            execute_role_aware_verification(
                object(), "multi_agent"
            )

        mock_pipeline.assert_not_called()

    def test_unknown_architecture_rejected(self):
        with self.assertRaisesRegex(
            ValueError, "Unknown architecture"
        ):
            execute_role_aware_verification(
                object(), "unknown"
            )

    @patch(f"{MODULE}.print_role_aware_result")
    @patch(f"{MODULE}.save_role_aware_evaluation")
    @patch(f"{MODULE}.execute_role_aware_verification")
    @patch(f"{MODULE}.OpenAI")
    def test_successful_result_saved(
        self, mock_openai, mock_execute,
        mock_save, mock_print
    ):
        expected = object()
        mock_execute.return_value = expected
        mock_save.return_value = Path(
            "evals/results/multi_agent_role_aware_evaluation.json"
        )

        output = io.StringIO()

        with redirect_stdout(output):
            main(["--architecture", "multi_agent"])

        mock_execute.assert_called_once_with(
            mock_openai.return_value,
            "multi_agent",
        )
        mock_save.assert_called_once_with(expected)
        mock_print.assert_called_once_with(expected)

        self.assertIn(
            "Evaluation saved:",
            output.getvalue(),
        )

    @patch(f"{MODULE}.save_role_aware_evaluation")
    @patch(f"{MODULE}.execute_role_aware_verification")
    @patch(f"{MODULE}.OpenAI")
    def test_verification_failure_prevents_save(
        self, mock_openai, mock_execute, mock_save
    ):
        mock_execute.side_effect = RuntimeError(
            "Epistemic validation failed"
        )

        with redirect_stdout(io.StringIO()):
            with self.assertRaisesRegex(
                RuntimeError,
                "Epistemic validation failed",
            ):
                main(["--architecture", "multi_agent"])

        mock_save.assert_not_called()

    @patch(f"{MODULE}.print_role_aware_result")
    @patch(f"{MODULE}.save_role_aware_evaluation")
    @patch(f"{MODULE}.execute_role_aware_verification")
    @patch(f"{MODULE}.OpenAI")
    def test_save_failure_prevents_success_output(
        self, mock_openai, mock_execute,
        mock_save, mock_print
    ):
        mock_execute.return_value = object()
        mock_save.side_effect = OSError(
            "Unable to write snapshot"
        )

        with redirect_stdout(io.StringIO()):
            with self.assertRaisesRegex(
                OSError, "Unable to write snapshot"
            ):
                main(["--architecture", "multi_agent"])

        mock_print.assert_not_called()

    def test_mixed_result_output(self):
        original_factual = SimpleNamespace(
            atom_id="finding-004.a1",
            source_ids=["dep-001"],
        )
        original_epistemic = SimpleNamespace(
            atom_id="finding-004.a2",
            source_ids=["dep-001"],
        )

        factual = SimpleNamespace(
            atom_id="finding-004.a1",
            claim="Deployment succeeded.",
            source_ids=["dep-002"],
        )
        epistemic = SimpleNamespace(
            atom_id="finding-004.a2",
            claim="Temporal order does not prove causality.",
            source_ids=["dep-001"],
        )

        factual_result = SimpleNamespace(
            claim_id="finding-004.a1",
            judgment=SimpleNamespace(
                label="supported",
                explanation="Supported by deployment record.",
            ),
        )
        epistemic_result = SimpleNamespace(
            atom_id="finding-004.a2",
            status="valid",
            reasoning_valid=True,
            context_consistent=True,
            no_unwarranted_certainty=True,
            explanation="Appropriate causal uncertainty.",
        )

        semantic_result = SimpleNamespace(
            parent_claim_id="finding-004",
            verdict="preserved",
            no_hallucination=True,
            no_omission=True,
            no_meaning_drift=True,
            explanation="Meaning preserved.",
        )

        result = SimpleNamespace(
            architecture="multi_agent",
            parents=[object()],
            original_atoms=[
                original_factual, original_epistemic
            ],
            corrected_atoms=[factual, epistemic],
            role_batch=SimpleNamespace(
                roles=[
                    SimpleNamespace(
                        atom_id="finding-004.a1",
                        role="factual_claim",
                    ),
                    SimpleNamespace(
                        atom_id="finding-004.a2",
                        role="epistemic_caveat",
                    ),
                ]
            ),
            verification=SimpleNamespace(
                factual_repair=SimpleNamespace(
                    final_results=[factual_result],
                    applied_sources={
                        "finding-004.a1": "dep-002",
                    },
                ),
                epistemic_batch=SimpleNamespace(
                    judgments=[epistemic_result]
                ),
            ),
            semantic_batch=SimpleNamespace(
                judgments=[semantic_result]
            ),
            factual_count=1,
            epistemic_count=1,
            decomposition_tokens=100,
            classification_tokens=50,
            factual_verification_tokens=200,
            epistemic_tokens=80,
            semantic_tokens=70,
            total_tokens=500,
        )

        output = io.StringIO()

        with redirect_stdout(output):
            print_role_aware_result(result)

        text = output.getvalue()

        self.assertIn("Factual atoms: 1", text)
        self.assertIn("Epistemic atoms: 1", text)
        self.assertIn("Verification: supported", text)
        self.assertIn("Verification: valid", text)
        self.assertIn("finding-004.a1 -> dep-002", text)
        self.assertIn("Total tokens: 500", text)
        self.assertIn(
            "Overall status: ROLE-AWARE VERIFIED",
            text,
        )


if __name__ == "__main__":
    unittest.main()
