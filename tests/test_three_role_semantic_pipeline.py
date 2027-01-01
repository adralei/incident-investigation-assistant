
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from incident_assistant.evaluation.three_role_semantic_pipeline import (
    ThreeRoleSemanticError,
    run_three_role_semantic_pipeline,
)


MODULE = (
    "incident_assistant.evaluation."
    "three_role_semantic_pipeline"
)


class TestThreeRoleSemanticPipeline(unittest.TestCase):

    def setUp(self):
        self.client = Mock()

        self.parents = [
            SimpleNamespace(
                claim_id="finding-001",
                claim="An HTTP 500 event occurred.",
                source_ids=["log-003"],
            )
        ]

        self.atoms = [
            SimpleNamespace(
                atom_id="finding-001.a1",
                parent_claim_id="finding-001",
                claim="An HTTP 500 event occurred.",
                source_ids=["log-003"],
            )
        ]

        self.roles = Mock()
        self.sources = {
            "log-003": {
                "status_code": 500,
            }
        }

        self.corrected_atoms = tuple(self.atoms)

        self.execution = SimpleNamespace(
            corrected_atoms=self.corrected_atoms,
            total_verified=1,
        )

        self.runners = SimpleNamespace(
            factual_runner=Mock(),
            epistemic_runner=Mock(),
            metrics=SimpleNamespace(),
        )

        self.judgment = SimpleNamespace(
            parent_claim_id="finding-001",
            verdict="preserved",
            no_hallucination=True,
            no_omission=True,
            no_meaning_drift=True,
        )

        self.semantic_batch = SimpleNamespace(
            judgments=[self.judgment]
        )

    def execute(self):
        return run_three_role_semantic_pipeline(
            self.client,
            self.parents,
            self.atoms,
            self.roles,
            self.sources,
            absence_claims={},
            scope_quotes={},
        )

    def test_successful_pipeline(self):
        with (
            patch(
                f"{MODULE}.create_live_verification_runners",
                return_value=self.runners,
            ),
            patch(
                f"{MODULE}.run_three_role_execution",
                return_value=self.execution,
            ),
            patch(
                f"{MODULE}.judge_semantic_preservation",
                return_value=(
                    self.semantic_batch,
                    180,
                    40,
                ),
            ) as mock_semantic,
        ):
            result = self.execute()

        self.assertEqual(
            result.status,
            "three_role_semantically_verified",
        )
        self.assertEqual(result.total_verified, 1)
        self.assertEqual(result.semantic_tokens, 220)

        mock_semantic.assert_called_once_with(
            self.client,
            self.parents,
            list(self.corrected_atoms),
        )

    def test_failed_execution_skips_semantic_judge(self):
        with (
            patch(
                f"{MODULE}.create_live_verification_runners",
                return_value=self.runners,
            ),
            patch(
                f"{MODULE}.run_three_role_execution",
                side_effect=ValueError(
                    "Preflight rejected absence claim"
                ),
            ),
            patch(
                f"{MODULE}.judge_semantic_preservation",
            ) as mock_semantic,
        ):
            with self.assertRaisesRegex(
                ValueError,
                "Preflight rejected",
            ):
                self.execute()

        mock_semantic.assert_not_called()

    def test_semantic_omission_rejected(self):
        self.judgment.no_omission = False

        with (
            patch(
                f"{MODULE}.create_live_verification_runners",
                return_value=self.runners,
            ),
            patch(
                f"{MODULE}.run_three_role_execution",
                return_value=self.execution,
            ),
            patch(
                f"{MODULE}.judge_semantic_preservation",
                return_value=(
                    self.semantic_batch,
                    100,
                    20,
                ),
            ),
        ):
            with self.assertRaisesRegex(
                ThreeRoleSemanticError,
                "Semantic preservation failed",
            ):
                self.execute()

    def test_missing_parent_judgment_rejected(self):
        self.semantic_batch.judgments = []

        with (
            patch(
                f"{MODULE}.create_live_verification_runners",
                return_value=self.runners,
            ),
            patch(
                f"{MODULE}.run_three_role_execution",
                return_value=self.execution,
            ),
            patch(
                f"{MODULE}.judge_semantic_preservation",
                return_value=(
                    self.semantic_batch,
                    100,
                    20,
                ),
            ),
        ):
            with self.assertRaisesRegex(
                ThreeRoleSemanticError,
                "Semantic parent coverage mismatch",
            ):
                self.execute()

    def test_duplicate_semantic_judgment_rejected(self):
        self.semantic_batch.judgments = [
            self.judgment,
            self.judgment,
        ]

        with (
            patch(
                f"{MODULE}.create_live_verification_runners",
                return_value=self.runners,
            ),
            patch(
                f"{MODULE}.run_three_role_execution",
                return_value=self.execution,
            ),
            patch(
                f"{MODULE}.judge_semantic_preservation",
                return_value=(
                    self.semantic_batch,
                    100,
                    20,
                ),
            ),
        ):
            with self.assertRaisesRegex(
                ThreeRoleSemanticError,
                "Semantic parent coverage mismatch",
            ):
                self.execute()


if __name__ == "__main__":
    unittest.main()
