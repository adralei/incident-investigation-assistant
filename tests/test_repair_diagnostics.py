
import unittest
from types import SimpleNamespace

from incident_assistant.evaluation.atomic_claims import AtomicClaim

from incident_assistant.evaluation.repair_diagnostics import (
    describe_unresolved_repairs,
)


class TestRepairDiagnostics(unittest.TestCase):

    def setUp(self):
        self.atom = AtomicClaim(
            atom_id="finding-004.a2",
            parent_claim_id="finding-004",
            claim=(
                "Temporal order does not establish causality."
            ),
            source_ids=["dep-001"],
        )

    def make_workflow(self, decisions):
        initial = SimpleNamespace(
            claim_id="finding-004.a2",
            judgment=SimpleNamespace(
                label="insufficient_evidence",
                explanation="Deployment data does not prove causality.",
            ),
        )

        return SimpleNamespace(
            unresolved_atom_ids=["finding-004.a2"],
            initial_results=[initial],
            repair_decisions=decisions,
        )

    def test_no_candidates_explained(self):
        workflow = self.make_workflow([])

        report = describe_unresolved_repairs(
            [self.atom],
            workflow,
        )

        self.assertIn("finding-004.a2", report)
        self.assertIn(
            "Temporal order does not establish causality",
            report,
        )
        self.assertIn("No candidates available", report)
        self.assertIn("insufficient_evidence", report)

    def test_no_match_explained(self):
        candidate = SimpleNamespace(
            source_ids=["log-003"],
            judgment=SimpleNamespace(
                label="insufficient_evidence",
                explanation="No direct support.",
            ),
        )

        decision = SimpleNamespace(
            atom_id="finding-004.a2",
            status="no_match",
            candidate_results=[candidate],
        )

        report = describe_unresolved_repairs(
            [self.atom],
            self.make_workflow([decision]),
        )

        self.assertIn("Repair decision: no_match", report)
        self.assertIn("log-003", report)
        self.assertIn("No direct support.", report)

    def test_ambiguous_decision_explained(self):
        decision = SimpleNamespace(
            atom_id="finding-004.a2",
            status="ambiguous",
            candidate_results=[],
        )

        report = describe_unresolved_repairs(
            [self.atom],
            self.make_workflow([decision]),
        )

        self.assertIn("Repair decision: ambiguous", report)

    def test_unknown_atom_handled(self):
        workflow = SimpleNamespace(
            unresolved_atom_ids=["missing-atom"],
            initial_results=[],
            repair_decisions=[],
        )

        report = describe_unresolved_repairs(
            [self.atom],
            workflow,
        )

        self.assertIn("Unknown atom", report)


if __name__ == "__main__":
    unittest.main()
