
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
from incident_assistant.evaluation.source_repair_verification import (
    SourceRepairDecision,
)
from incident_assistant.evaluation.controlled_source_repair import (
    ControlledRepairError,
    apply_controlled_repairs,
    execute_controlled_repair,
)


class TestControlledSourceRepair(unittest.TestCase):

    def setUp(self):
        self.parent = ExtractedClaim(
            claim_id="finding-003",
            claim="GET /orders failed at 09:07.",
            source_ids=["log-002", "log-003"],
            claim_type="finding",
        )
        self.atom = AtomicClaim(
            atom_id="finding-003.a1",
            parent_claim_id="finding-003",
            claim="GET /orders returned HTTP 500 at 09:07.",
            source_ids=["log-002"],
        )
        self.sources = {
            "log-002": {"status_code": 200},
            "log-003": {"status_code": 500},
        }

    def make_result(self, source_id, label, claim_id=None):
        return ReportClaimResult(
            claim_id=claim_id or self.atom.atom_id,
            claim=self.atom.claim,
            source_ids=[source_id],
            judgment=ClaimJudgment(
                label=label,
                explanation="Evidence evaluated.",
            ),
            input_tokens=100,
            output_tokens=20,
        )

    def make_workflow(self):
        candidate_result = self.make_result(
            "log-003",
            "supported",
            "finding-003.a1.candidate-001",
        )
        decision = SourceRepairDecision(
            atom_id=self.atom.atom_id,
            status="proposed",
            selected_source_id="log-003",
            candidate_results=[candidate_result],
        )
        return AtomicRepairWorkflowResult(
            initial_results=[
                self.make_result(
                    "log-002",
                    "insufficient_evidence",
                )
            ],
            repair_decisions=[decision],
            failed_atom_ids=[self.atom.atom_id],
            unresolved_atom_ids=[],
        )

    def test_valid_repair_creates_corrected_copy(self):
        workflow = self.make_workflow()

        corrected, applied = apply_controlled_repairs(
            [self.parent],
            [self.atom],
            workflow,
            self.sources,
        )

        self.assertEqual(corrected[0].source_ids, ["log-003"])
        self.assertEqual(self.atom.source_ids, ["log-002"])
        self.assertEqual(
            applied,
            {"finding-003.a1": "log-003"},
        )

    def test_unresolved_repair_rejected(self):
        workflow = self.make_workflow()
        workflow.unresolved_atom_ids = [self.atom.atom_id]

        with self.assertRaisesRegex(
            ControlledRepairError,
            "Unresolved atomic repairs",
        ):
            apply_controlled_repairs(
                [self.parent], [self.atom],
                workflow, self.sources,
            )

    def test_unverified_proposal_rejected(self):
        workflow = self.make_workflow()
        workflow.repair_decisions[0].candidate_results = []

        with self.assertRaisesRegex(
            ControlledRepairError,
            "Unverified repair proposal",
        ):
            apply_controlled_repairs(
                [self.parent], [self.atom],
                workflow, self.sources,
            )

    def test_source_outside_parent_rejected(self):
        workflow = self.make_workflow()
        workflow.repair_decisions[0].selected_source_id = "log-999"

        with self.assertRaisesRegex(
            ControlledRepairError,
            "Invalid repair source",
        ):
            apply_controlled_repairs(
                [self.parent], [self.atom],
                workflow, self.sources,
            )

    @patch(
        "incident_assistant.evaluation."
        "controlled_source_repair.verify_atomic_evidence"
    )
    def test_repair_is_reverified(self, mock_verify):
        workflow = self.make_workflow()
        mock_verify.return_value = [
            self.make_result("log-003", "supported")
        ]

        result = execute_controlled_repair(
            object(),
            [self.parent],
            [self.atom],
            workflow,
            self.sources,
        )

        self.assertEqual(
            result.corrected_atoms[0].source_ids,
            ["log-003"],
        )
        self.assertEqual(len(result.final_results), 1)
        mock_verify.assert_called_once()

    @patch(
        "incident_assistant.evaluation."
        "controlled_source_repair.verify_atomic_evidence"
    )
    def test_final_verification_failure_propagates(
        self, mock_verify
    ):
        workflow = self.make_workflow()
        mock_verify.side_effect = RuntimeError(
            "Final evidence verification failed"
        )

        with self.assertRaisesRegex(
            RuntimeError,
            "Final evidence verification failed",
        ):
            execute_controlled_repair(
                object(),
                [self.parent],
                [self.atom],
                workflow,
                self.sources,
            )


if __name__ == "__main__":
    unittest.main()
