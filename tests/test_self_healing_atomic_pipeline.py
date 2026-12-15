
import unittest
from unittest.mock import patch

from incident_assistant.evaluation.atomic_claims import AtomicClaim
from incident_assistant.evaluation.claim_extractor import ExtractedClaim
from incident_assistant.evaluation.evaluate_claims import ClaimJudgment
from incident_assistant.evaluation.report_claim_judge import (
    ReportClaimResult,
)
from incident_assistant.evaluation.atomic_repair_workflow import (
    AtomicRepairWorkflowResult,
)
from incident_assistant.evaluation.controlled_source_repair import (
    ControlledRepairError,
    ControlledRepairResult,
)
from incident_assistant.evaluation.self_healing_atomic_pipeline import (
    SelfHealingAtomicResult,
    run_self_healing_atomic_pipeline,
)


class TestSelfHealingAtomicPipeline(unittest.TestCase):

    def setUp(self):
        self.parent = ExtractedClaim(
            claim_id="finding-003",
            claim="GET /orders failed.",
            source_ids=["log-002", "log-003"],
            claim_type="finding",
        )

        self.atom = AtomicClaim(
            atom_id="finding-003.a1",
            parent_claim_id="finding-003",
            claim="GET /orders returned HTTP 500.",
            source_ids=["log-002"],
        )

        self.sources = {
            "log-002": {"status_code": 200},
            "log-003": {"status_code": 500},
        }

    def make_judgment(self, source_id, label):
        return ReportClaimResult(
            claim_id=self.atom.atom_id,
            claim=self.atom.claim,
            source_ids=[source_id],
            judgment=ClaimJudgment(
                label=label,
                explanation="Evidence evaluated.",
            ),
            input_tokens=100,
            output_tokens=20,
        )

    def make_workflow(self, failed=False):
        return AtomicRepairWorkflowResult(
            initial_results=[
                self.make_judgment(
                    "log-002",
                    "insufficient_evidence" if failed else "supported",
                )
            ],
            repair_decisions=[],
            failed_atom_ids=[self.atom.atom_id] if failed else [],
            unresolved_atom_ids=[],
        )

    @patch(
        "incident_assistant.evaluation."
        "self_healing_atomic_pipeline.execute_controlled_repair"
    )
    @patch(
        "incident_assistant.evaluation."
        "self_healing_atomic_pipeline.run_atomic_repair_workflow"
    )
    @patch(
        "incident_assistant.evaluation."
        "self_healing_atomic_pipeline.run_decomposition"
    )
    def test_success_without_repair(
        self, mock_decompose, mock_workflow, mock_execute
    ):
        mock_decompose.return_value = (
            [self.parent], [self.atom], 250, 80
        )
        mock_workflow.return_value = self.make_workflow()

        mock_execute.return_value = ControlledRepairResult(
            corrected_atoms=[self.atom],
            final_results=[
                self.make_judgment("log-002", "supported")
            ],
            applied_sources={},
        )

        result = run_self_healing_atomic_pipeline(
            object(), "single_agent", self.sources
        )

        self.assertEqual(result.repaired_count, 0)
        self.assertEqual(result.total_judge_tokens, 120)
        self.assertEqual(result.total_tokens, 450)
        mock_execute.assert_called_once()

    @patch(
        "incident_assistant.evaluation."
        "self_healing_atomic_pipeline.execute_controlled_repair"
    )
    @patch(
        "incident_assistant.evaluation."
        "self_healing_atomic_pipeline.run_atomic_repair_workflow"
    )
    @patch(
        "incident_assistant.evaluation."
        "self_healing_atomic_pipeline.run_decomposition"
    )
    def test_successful_repair(
        self, mock_decompose, mock_workflow, mock_execute
    ):
        mock_decompose.return_value = (
            [self.parent], [self.atom], 250, 80
        )
        mock_workflow.return_value = self.make_workflow(
            failed=True
        )

        corrected = self.atom.model_copy(
            update={"source_ids": ["log-003"]}
        )

        mock_execute.return_value = ControlledRepairResult(
            corrected_atoms=[corrected],
            final_results=[
                self.make_judgment("log-003", "supported")
            ],
            applied_sources={self.atom.atom_id: "log-003"},
        )

        result = run_self_healing_atomic_pipeline(
            object(), "single_agent", self.sources
        )

        self.assertEqual(result.repaired_count, 1)
        self.assertEqual(result.total_judge_tokens, 240)
        self.assertEqual(
            result.corrected_atoms[0].source_ids,
            ["log-003"],
        )
        self.assertEqual(self.atom.source_ids, ["log-002"])

    @patch(
        "incident_assistant.evaluation."
        "self_healing_atomic_pipeline.execute_controlled_repair"
    )
    @patch(
        "incident_assistant.evaluation."
        "self_healing_atomic_pipeline.run_atomic_repair_workflow"
    )
    @patch(
        "incident_assistant.evaluation."
        "self_healing_atomic_pipeline.run_decomposition"
    )
    def test_unresolved_repair_propagates(
        self, mock_decompose, mock_workflow, mock_execute
    ):
        mock_decompose.return_value = (
            [self.parent], [self.atom], 250, 80
        )
        mock_workflow.return_value = self.make_workflow(
            failed=True
        )
        mock_execute.side_effect = ControlledRepairError(
            "Unresolved atomic repairs"
        )

        with self.assertRaises(ControlledRepairError):
            run_self_healing_atomic_pipeline(
                object(), "single_agent", self.sources
            )

    @patch(
        "incident_assistant.evaluation."
        "self_healing_atomic_pipeline.execute_controlled_repair"
    )
    @patch(
        "incident_assistant.evaluation."
        "self_healing_atomic_pipeline.run_atomic_repair_workflow"
    )
    @patch(
        "incident_assistant.evaluation."
        "self_healing_atomic_pipeline.run_decomposition"
    )
    def test_final_mismatch_rejected(
        self, mock_decompose, mock_workflow, mock_execute
    ):
        mock_decompose.return_value = (
            [self.parent], [self.atom], 250, 80
        )
        mock_workflow.return_value = self.make_workflow()

        mock_execute.return_value = ControlledRepairResult(
            corrected_atoms=[self.atom],
            final_results=[
                self.make_judgment(
                    "log-002", "insufficient_evidence"
                )
            ],
            applied_sources={},
        )

        with self.assertRaisesRegex(
            RuntimeError,
            "Final atomic verification mismatch",
        ):
            run_self_healing_atomic_pipeline(
                object(), "single_agent", self.sources
            )

    @patch(
        "incident_assistant.evaluation."
        "self_healing_atomic_pipeline.run_atomic_repair_workflow"
    )
    @patch(
        "incident_assistant.evaluation."
        "self_healing_atomic_pipeline.run_decomposition"
    )
    def test_empty_claims_rejected(
        self, mock_decompose, mock_workflow
    ):
        mock_decompose.return_value = ([], [], 0, 0)

        with self.assertRaisesRegex(
            ValueError,
            "requires report claims",
        ):
            run_self_healing_atomic_pipeline(
                object(), "single_agent", self.sources
            )

        mock_workflow.assert_not_called()


if __name__ == "__main__":
    unittest.main()
