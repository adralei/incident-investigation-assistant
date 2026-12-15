
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from incident_assistant.evaluation.semantic_preservation import (
    SemanticPreservationBatch,
    SemanticPreservationError,
    SemanticPreservationJudgment,
)
from incident_assistant.evaluation.dual_verified_pipeline import (
    run_dual_verified_pipeline,
)


class TestDualVerifiedPipeline(unittest.TestCase):

    def setUp(self):
        self.client = object()
        self.sources = {
            "log-003": {"status_code": 500},
        }

        self.parents = [object()]
        self.corrected_atoms = [object()]

        self.atomic_result = SimpleNamespace(
            parents=self.parents,
            corrected_atoms=self.corrected_atoms,
            total_tokens=1000,
        )

        self.semantic_batch = SemanticPreservationBatch(
            judgments=[
                SemanticPreservationJudgment(
                    parent_claim_id="finding-001",
                    verdict="preserved",
                    no_hallucination=True,
                    no_omission=True,
                    no_meaning_drift=True,
                    explanation="Meaning preserved.",
                )
            ]
        )

    @patch(
        "incident_assistant.evaluation."
        "dual_verified_pipeline.judge_semantic_preservation"
    )
    @patch(
        "incident_assistant.evaluation."
        "dual_verified_pipeline.run_self_healing_atomic_pipeline"
    )
    def test_successful_dual_verification(
        self, mock_atomic, mock_semantic
    ):
        mock_atomic.return_value = self.atomic_result
        mock_semantic.return_value = (
            self.semantic_batch,
            300,
            100,
        )

        result = run_dual_verified_pipeline(
            self.client,
            "single_agent",
            self.sources,
        )

        self.assertIs(
            result.atomic_result,
            self.atomic_result,
        )
        self.assertEqual(
            result.semantic_batch.judgments[0].verdict,
            "preserved",
        )

        mock_atomic.assert_called_once_with(
            self.client,
            "single_agent",
            self.sources,
        )

        mock_semantic.assert_called_once_with(
            self.client,
            self.parents,
            self.corrected_atoms,
        )

    @patch(
        "incident_assistant.evaluation."
        "dual_verified_pipeline.judge_semantic_preservation"
    )
    @patch(
        "incident_assistant.evaluation."
        "dual_verified_pipeline.run_self_healing_atomic_pipeline"
    )
    def test_atomic_failure_skips_semantic_judge(
        self, mock_atomic, mock_semantic
    ):
        mock_atomic.side_effect = RuntimeError(
            "Final evidence verification failed"
        )

        with self.assertRaisesRegex(
            RuntimeError,
            "Final evidence verification failed",
        ):
            run_dual_verified_pipeline(
                self.client,
                "single_agent",
                self.sources,
            )

        mock_semantic.assert_not_called()

    @patch(
        "incident_assistant.evaluation."
        "dual_verified_pipeline.judge_semantic_preservation"
    )
    @patch(
        "incident_assistant.evaluation."
        "dual_verified_pipeline.run_self_healing_atomic_pipeline"
    )
    def test_semantic_failure_propagates(
        self, mock_atomic, mock_semantic
    ):
        mock_atomic.return_value = self.atomic_result
        mock_semantic.side_effect = (
            SemanticPreservationError(
                "Semantic preservation failed"
            )
        )

        with self.assertRaises(
            SemanticPreservationError
        ):
            run_dual_verified_pipeline(
                self.client,
                "single_agent",
                self.sources,
            )

    @patch(
        "incident_assistant.evaluation."
        "dual_verified_pipeline.judge_semantic_preservation"
    )
    @patch(
        "incident_assistant.evaluation."
        "dual_verified_pipeline.run_self_healing_atomic_pipeline"
    )
    def test_token_aggregation(
        self, mock_atomic, mock_semantic
    ):
        mock_atomic.return_value = self.atomic_result
        mock_semantic.return_value = (
            self.semantic_batch,
            300,
            100,
        )

        result = run_dual_verified_pipeline(
            self.client,
            "single_agent",
            self.sources,
        )

        self.assertEqual(result.semantic_tokens, 400)
        self.assertEqual(result.total_tokens, 1400)

    @patch(
        "incident_assistant.evaluation."
        "dual_verified_pipeline.judge_semantic_preservation"
    )
    @patch(
        "incident_assistant.evaluation."
        "dual_verified_pipeline.run_self_healing_atomic_pipeline"
    )
    def test_multi_agent_supported(
        self, mock_atomic, mock_semantic
    ):
        mock_atomic.return_value = self.atomic_result
        mock_semantic.return_value = (
            self.semantic_batch,
            100,
            50,
        )

        run_dual_verified_pipeline(
            self.client,
            "multi_agent",
            self.sources,
        )

        self.assertEqual(
            mock_atomic.call_args.args[1],
            "multi_agent",
        )

    @patch(
        "incident_assistant.evaluation."
        "dual_verified_pipeline.judge_semantic_preservation"
    )
    @patch(
        "incident_assistant.evaluation."
        "dual_verified_pipeline.run_self_healing_atomic_pipeline"
    )
    def test_semantic_api_error_propagates(
        self, mock_atomic, mock_semantic
    ):
        mock_atomic.return_value = self.atomic_result
        mock_semantic.side_effect = RuntimeError(
            "Semantic API unavailable"
        )

        with self.assertRaisesRegex(
            RuntimeError,
            "Semantic API unavailable",
        ):
            run_dual_verified_pipeline(
                self.client,
                "single_agent",
                self.sources,
            )


if __name__ == "__main__":
    unittest.main()
