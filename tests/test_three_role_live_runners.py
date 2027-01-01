
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from incident_assistant.evaluation.atomic_claims import (
    AtomicClaim,
)
from incident_assistant.evaluation.atomic_claim_roles import (
    AtomicClaimRole,
    AtomicClaimRoleBatch,
)
from incident_assistant.evaluation.claim_extractor import (
    ExtractedClaim,
)
from incident_assistant.evaluation.controlled_source_repair import (
    ControlledRepairError,
)
from incident_assistant.evaluation.three_role_live_runners import (
    LiveRunnerError,
    create_live_verification_runners,
)


MODULE = (
    "incident_assistant.evaluation."
    "three_role_live_runners"
)


class TestThreeRoleLiveRunners(unittest.TestCase):

    def setUp(self):
        self.client = Mock()

        self.parents = [
            ExtractedClaim(
                claim_id="finding-001",
                claim="HTTP 500 occurred.",
                source_ids=["log-003"],
                claim_type="finding",
            ),
            ExtractedClaim(
                claim_id="finding-002",
                claim="Temporal order does not prove causality.",
                source_ids=["dep-001"],
                claim_type="finding",
            ),
        ]

        self.factual = AtomicClaim(
            atom_id="finding-001.a1",
            parent_claim_id="finding-001",
            claim="HTTP 500 occurred.",
            source_ids=["log-003"],
        )

        self.epistemic = AtomicClaim(
            atom_id="finding-002.a1",
            parent_claim_id="finding-002",
            claim="Temporal order does not prove causality.",
            source_ids=["dep-001"],
        )

        self.roles = AtomicClaimRoleBatch(
            roles=[
                AtomicClaimRole(
                    atom_id="finding-001.a1",
                    parent_claim_id="finding-001",
                    role="factual_claim",
                    explanation="Operational fact.",
                ),
                AtomicClaimRole(
                    atom_id="finding-002.a1",
                    parent_claim_id="finding-002",
                    role="epistemic_caveat",
                    explanation="Causal limitation.",
                ),
            ]
        )

        self.sources = {
            "log-003": {
                "timestamp": "2026-10-20T09:07:00Z",
                "status_code": 500,
                "message": "GET /orders failed",
            },
            "dep-001": {
                "timestamp": "2026-10-20T09:05:00Z",
                "status": "succeeded",
                "version": "v1.5.1",
            },
        }

    @patch(f"{MODULE}.execute_controlled_repair")
    @patch(f"{MODULE}.run_atomic_repair_workflow")
    def test_factual_runner_uses_real_workflow_contract(
        self,
        mock_workflow,
        mock_repair,
    ):
        workflow = SimpleNamespace(
            unresolved_atom_ids=[],
        )

        repair = SimpleNamespace(
            corrected_atoms=[self.factual],
            final_results=[],
            applied_sources={},
        )

        mock_workflow.return_value = workflow
        mock_repair.return_value = repair

        runners = create_live_verification_runners(
            self.client,
            self.roles,
        )

        result = runners.factual_runner(
            self.parents,
            [self.factual],
            self.sources,
        )

        self.assertIs(result, repair)

        mock_workflow.assert_called_once_with(
            self.client,
            [self.parents[0]],
            [self.factual],
            self.sources,
        )

        mock_repair.assert_called_once_with(
            self.client,
            [self.parents[0]],
            [self.factual],
            workflow,
            self.sources,
        )

        self.assertIs(
            runners.metrics.factual_workflow,
            workflow,
        )

    @patch(f"{MODULE}.validate_epistemic_claims")
    def test_epistemic_runner_filters_roles(
        self,
        mock_validate,
    ):
        batch = SimpleNamespace(judgments=[])

        mock_validate.return_value = (
            batch,
            120,
            30,
        )

        runners = create_live_verification_runners(
            self.client,
            self.roles,
        )

        result = runners.epistemic_runner(
            self.parents,
            [self.epistemic],
            self.sources,
        )

        self.assertIs(result, batch)

        args = mock_validate.call_args.args

        self.assertIs(args[0], self.client)
        self.assertEqual(args[1], [self.parents[1]])
        self.assertEqual(args[2], [self.epistemic])
        self.assertEqual(
            [role.role for role in args[3].roles],
            ["epistemic_caveat"],
        )

        self.assertEqual(
            runners.metrics.epistemic_tokens,
            150,
        )

    @patch(f"{MODULE}.describe_unresolved_repairs")
    @patch(f"{MODULE}.execute_controlled_repair")
    @patch(f"{MODULE}.run_atomic_repair_workflow")
    def test_unresolved_repair_blocks_execution(
        self,
        mock_workflow,
        mock_repair,
        mock_diagnostics,
    ):
        mock_diagnostics.return_value = (
            "Unresolved atomic repairs: finding-001.a1"
        )
        mock_workflow.return_value = SimpleNamespace(
            unresolved_atom_ids=["finding-001.a1"],
            initial_results=[],
            repair_decisions=[],
        )

        runners = create_live_verification_runners(
            self.client,
            self.roles,
        )

        with self.assertRaises(
            ControlledRepairError
        ):
            runners.factual_runner(
                self.parents,
                [self.factual],
                self.sources,
            )

        mock_repair.assert_not_called()

    def test_invalid_epistemic_role_rejected(self):
        runners = create_live_verification_runners(
            self.client,
            self.roles,
        )

        with self.assertRaisesRegex(
            LiveRunnerError,
            "Invalid epistemic role binding",
        ):
            runners.epistemic_runner(
                self.parents,
                [self.factual],
                self.sources,
            )

    def test_missing_parent_rejected(self):
        runners = create_live_verification_runners(
            self.client,
            self.roles,
        )

        with self.assertRaisesRegex(
            LiveRunnerError,
            "Missing parent",
        ):
            runners.factual_runner(
                [self.parents[1]],
                [self.factual],
                self.sources,
            )

    def test_empty_runner_input_rejected(self):
        runners = create_live_verification_runners(
            self.client,
            self.roles,
        )

        with self.assertRaisesRegex(
            LiveRunnerError,
            "no atoms",
        ):
            runners.factual_runner(
                self.parents,
                [],
                self.sources,
            )

        with self.assertRaisesRegex(
            LiveRunnerError,
            "no atoms",
        ):
            runners.epistemic_runner(
                self.parents,
                [],
                self.sources,
            )


if __name__ == "__main__":
    unittest.main()
