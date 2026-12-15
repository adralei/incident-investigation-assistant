
import unittest
from unittest.mock import patch

from incident_assistant.evaluation.atomic_claims import (
    AtomicClaim,
)
from incident_assistant.evaluation.claim_extractor import (
    ExtractedClaim,
)
from incident_assistant.evaluation.evaluate_claims import (
    ClaimJudgment,
)
from incident_assistant.evaluation.report_claim_judge import (
    ReportClaimResult,
)
from incident_assistant.evaluation.source_repair_verification import (
    SourceRepairDecision,
)
from incident_assistant.evaluation.atomic_repair_workflow import (
    run_atomic_repair_workflow,
)


class TestAtomicRepairWorkflow(unittest.TestCase):

    def setUp(self):
        self.parent = ExtractedClaim(
            claim_id="finding-003",
            claim="HTTP requests were recorded.",
            source_ids=["log-002", "log-003", "log-004"],
            claim_type="finding",
        )

        self.atom = AtomicClaim(
            atom_id="finding-003.a1",
            parent_claim_id="finding-003",
            claim="GET /orders returned HTTP 500 at 09:07.",
            source_ids=["log-002"],
        )

        self.sources = {
            "log-002": {
                "log_id": "log-002",
                "status_code": 200,
            },
            "log-003": {
                "log_id": "log-003",
                "status_code": 500,
            },
            "log-004": {
                "log_id": "log-004",
                "status_code": 500,
            },
        }

    def make_result(self, label):
        return ReportClaimResult(
            claim_id=self.atom.atom_id,
            claim=self.atom.claim,
            source_ids=list(self.atom.source_ids),
            judgment=ClaimJudgment(
                label=label,
                explanation="Evidence checked.",
            ),
            input_tokens=100,
            output_tokens=20,
        )

    def make_decision(self, status, source_id=None):
        return SourceRepairDecision(
            atom_id=self.atom.atom_id,
            status=status,
            selected_source_id=source_id,
            candidate_results=[],
        )

    @patch(
        "incident_assistant.evaluation."
        "atomic_repair_workflow.verify_source_repair_candidates"
    )
    @patch(
        "incident_assistant.evaluation."
        "atomic_repair_workflow.judge_evidence_packets"
    )
    def test_supported_atom_skips_repair(
        self, mock_judge, mock_repair
    ):
        mock_judge.return_value = [
            self.make_result("supported")
        ]

        result = run_atomic_repair_workflow(
            object(),
            [self.parent],
            [self.atom],
            self.sources,
        )

        self.assertEqual(result.failed_atom_ids, [])
        self.assertEqual(result.repair_decisions, [])
        self.assertEqual(result.unresolved_atom_ids, [])
        mock_repair.assert_not_called()

    @patch(
        "incident_assistant.evaluation."
        "atomic_repair_workflow.verify_source_repair_candidates"
    )
    @patch(
        "incident_assistant.evaluation."
        "atomic_repair_workflow.judge_evidence_packets"
    )
    def test_wrong_source_generates_proposal(
        self, mock_judge, mock_repair
    ):
        mock_judge.return_value = [
            self.make_result("insufficient_evidence")
        ]
        mock_repair.return_value = [
            self.make_decision("proposed", "log-003")
        ]

        original_sources = list(self.atom.source_ids)

        result = run_atomic_repair_workflow(
            object(),
            [self.parent],
            [self.atom],
            self.sources,
        )

        self.assertEqual(
            result.failed_atom_ids,
            ["finding-003.a1"],
        )
        self.assertEqual(
            result.repair_decisions[0].selected_source_id,
            "log-003",
        )
        self.assertEqual(result.unresolved_atom_ids, [])

        # Orijinal atom değiştirilmemiş olmalı.
        self.assertEqual(
            self.atom.source_ids,
            original_sources,
        )

        candidate_args = mock_repair.call_args.args[1]
        self.assertEqual(
            [item.candidate_source_id for item in candidate_args],
            ["log-003", "log-004"],
        )

    @patch(
        "incident_assistant.evaluation."
        "atomic_repair_workflow.verify_source_repair_candidates"
    )
    @patch(
        "incident_assistant.evaluation."
        "atomic_repair_workflow.judge_evidence_packets"
    )
    def test_ambiguous_repair_stays_unresolved(
        self, mock_judge, mock_repair
    ):
        mock_judge.return_value = [
            self.make_result("insufficient_evidence")
        ]
        mock_repair.return_value = [
            self.make_decision("ambiguous")
        ]

        result = run_atomic_repair_workflow(
            object(),
            [self.parent],
            [self.atom],
            self.sources,
        )

        self.assertEqual(
            result.unresolved_atom_ids,
            ["finding-003.a1"],
        )

    @patch(
        "incident_assistant.evaluation."
        "atomic_repair_workflow.verify_source_repair_candidates"
    )
    @patch(
        "incident_assistant.evaluation."
        "atomic_repair_workflow.judge_evidence_packets"
    )
    def test_no_alternatives_stays_unresolved(
        self, mock_judge, mock_repair
    ):
        parent = self.parent.model_copy(
            update={"source_ids": ["log-002"]}
        )

        mock_judge.return_value = [
            self.make_result("insufficient_evidence")
        ]
        mock_repair.return_value = []

        result = run_atomic_repair_workflow(
            object(),
            [parent],
            [self.atom],
            self.sources,
        )

        self.assertEqual(result.repair_decisions, [])
        self.assertEqual(
            result.unresolved_atom_ids,
            ["finding-003.a1"],
        )
        mock_repair.assert_called_once_with(
            unittest.mock.ANY,
            [],
        )

    @patch(
        "incident_assistant.evaluation."
        "atomic_repair_workflow.judge_evidence_packets"
    )
    def test_initial_judge_mismatch_rejected(
        self, mock_judge
    ):
        wrong = self.make_result("supported")
        wrong.claim = "Different claim."

        mock_judge.return_value = [wrong]

        with self.assertRaisesRegex(
            RuntimeError,
            "Initial atomic evaluation mismatch",
        ):
            run_atomic_repair_workflow(
                object(),
                [self.parent],
                [self.atom],
                self.sources,
            )


if __name__ == "__main__":
    unittest.main()
