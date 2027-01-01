
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from incident_assistant.evaluation.three_role_end_to_end_pipeline import (
    ThreeRolePipelineError,
    run_three_role_end_to_end,
    execute_and_save_three_role_evaluation,
)


MODULE = (
    "incident_assistant.evaluation."
    "three_role_end_to_end_pipeline"
)


class TestThreeRoleEndToEndPipeline(unittest.TestCase):

    def setUp(self):
        self.client = Mock()

        self.parents = [
            SimpleNamespace(
                claim_id="finding-001",
                claim="HTTP 500 occurred.",
                source_ids=["log-003"],
            )
        ]

        self.atoms = [
            SimpleNamespace(
                atom_id="finding-001.a1",
                parent_claim_id="finding-001",
                claim="HTTP 500 occurred.",
                source_ids=["log-003"],
            )
        ]

        self.roles = SimpleNamespace(roles=[])

        self.sources = {
            "log-003": {
                "timestamp": "2026-10-20T09:07:00Z",
                "status_code": 500,
                "message": "GET /orders failed",
            }
        }

        self.prepared = SimpleNamespace(
            absence_claims={},
            scope_quotes={},
        )

        self.semantic_result = SimpleNamespace(
            total_verified=1,
            status="three_role_semantically_verified",
            semantic_tokens=140,
            runners=SimpleNamespace(
                metrics=SimpleNamespace(
                    epistemic_tokens=60,
                )
            ),
        )

    def run_with_mocks(
        self,
        architecture="single_agent",
    ):
        with (
            patch(
                f"{MODULE}.run_decomposition",
                return_value=(
                    self.parents,
                    self.atoms,
                    100,
                    30,
                ),
            ) as mock_decomposition,
            patch(
                f"{MODULE}.classify_atomic_claim_roles",
                return_value=(
                    self.roles,
                    80,
                    20,
                ),
            ) as mock_classification,
            patch(
                f"{MODULE}.prepare_three_role_inputs",
                return_value=self.prepared,
            ) as mock_prepare,
            patch(
                f"{MODULE}.run_three_role_semantic_pipeline",
                return_value=self.semantic_result,
            ) as mock_semantic,
        ):
            result = run_three_role_end_to_end(
                self.client,
                architecture,
                sources=self.sources,
            )

        return (
            result,
            mock_decomposition,
            mock_classification,
            mock_prepare,
            mock_semantic,
        )

    def test_successful_end_to_end_execution(self):
        result, _, _, _, _ = self.run_with_mocks()

        self.assertEqual(
            result.status,
            "three_role_semantically_verified",
        )

        self.assertEqual(result.total_verified, 1)

        self.assertEqual(
            result.decomposition_tokens,
            130,
        )
        self.assertEqual(
            result.classification_tokens,
            100,
        )
        self.assertEqual(
            result.known_tokens,
            430,
        )

    def test_pipeline_execution_order(self):
        result, decomposition, classification, prepare, semantic = (
            self.run_with_mocks()
        )

        decomposition.assert_called_once_with(
            self.client,
            "single_agent",
        )

        classification.assert_called_once_with(
            self.client,
            self.parents,
            self.atoms,
        )

        prepare.assert_called_once_with(
            parents=self.parents,
            atoms=self.atoms,
            roles=self.roles,
            sources=self.sources,
        )

        semantic.assert_called_once_with(
            client=self.client,
            parents=self.parents,
            atoms=self.atoms,
            roles=self.roles,
            sources=self.sources,
            absence_claims={},
            scope_quotes={},
        )

    def test_invalid_architecture_rejected(self):
        with self.assertRaisesRegex(
            ThreeRolePipelineError,
            "Unknown architecture",
        ):
            run_three_role_end_to_end(
                self.client,
                "unknown",
                sources=self.sources,
            )

    @patch(f"{MODULE}.run_three_role_semantic_pipeline")
    @patch(f"{MODULE}.prepare_three_role_inputs")
    @patch(f"{MODULE}.classify_atomic_claim_roles")
    @patch(f"{MODULE}.run_decomposition")
    def test_preflight_failure_blocks_semantic_execution(
        self,
        mock_decomposition,
        mock_classification,
        mock_prepare,
        mock_semantic,
    ):
        mock_decomposition.return_value = (
            self.parents,
            self.atoms,
            10,
            10,
        )

        mock_classification.return_value = (
            self.roles,
            10,
            10,
        )

        mock_prepare.side_effect = ValueError(
            "Explicit record scope not extractable"
        )

        with self.assertRaisesRegex(
            ValueError,
            "Explicit record scope",
        ):
            run_three_role_end_to_end(
                self.client,
                "multi_agent",
                sources=self.sources,
            )

        mock_semantic.assert_not_called()

    @patch(f"{MODULE}.save_three_role_evaluation")
    @patch(f"{MODULE}.build_three_role_snapshot")
    @patch(f"{MODULE}.run_three_role_end_to_end")
    def test_successful_result_saved(
        self,
        mock_run,
        mock_build,
        mock_save,
    ):
        mock_run.return_value = SimpleNamespace(
            architecture="single_agent",
            parents=self.parents,
            atoms=self.atoms,
            roles=self.roles,
            semantic_result=self.semantic_result,
        )

        with tempfile.TemporaryDirectory() as directory:
            target = Path(directory) / (
                "single_agent_three_role_evaluation.json"
            )

            mock_save.return_value = target

            result, path = execute_and_save_three_role_evaluation(
                self.client,
                "single_agent",
                output_dir=Path(directory),
                sources=self.sources,
            )

            self.assertEqual(path, target)
            self.assertIs(
                result,
                mock_run.return_value,
            )

            mock_build.assert_called_once()
            mock_save.assert_called_once()

    @patch(f"{MODULE}.save_three_role_evaluation")
    @patch(f"{MODULE}.build_three_role_snapshot")
    @patch(f"{MODULE}.run_three_role_end_to_end")
    def test_failed_snapshot_never_saved(
        self,
        mock_run,
        mock_build,
        mock_save,
    ):
        mock_run.return_value = SimpleNamespace(
            architecture="multi_agent",
            parents=self.parents,
            atoms=self.atoms,
            roles=self.roles,
            semantic_result=self.semantic_result,
        )

        mock_build.side_effect = ValueError(
            "Semantic preservation failed"
        )

        with self.assertRaisesRegex(
            ValueError,
            "Semantic preservation failed",
        ):
            execute_and_save_three_role_evaluation(
                self.client,
                "multi_agent",
                sources=self.sources,
            )

        mock_save.assert_not_called()


if __name__ == "__main__":
    unittest.main()
