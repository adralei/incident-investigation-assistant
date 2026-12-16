
import unittest
from datetime import datetime, timezone
from unittest.mock import patch

from incident_assistant.evaluation.dual_evaluation_store import (
    AtomicEvaluationSnapshot,
    DualEvaluationSnapshot,
    SemanticEvaluationSnapshot,
)
from incident_assistant.evaluation.compare_dual_evaluations import (
    compare_dual_evaluations,
    compare_saved_dual_evaluations,
    extract_architecture_metrics,
)


class TestCompareDualEvaluations(unittest.TestCase):
    """Dual evaluation metrikleri ve mimari karşılaştırma testleri."""

    def make_snapshot(
        self,
        architecture,
        failed=1,
        repaired=1,
        total_tokens=1000,
    ):
        atoms = []

        for index in range(1, 5):
            atom_id = f"finding-001.a{index}"

            changed = index <= repaired

            atoms.append(
                AtomicEvaluationSnapshot(
                    atom_id=atom_id,
                    parent_claim_id="finding-001",
                    claim=f"Fact {index}",
                    original_source_ids=[
                        "log-002" if changed else "log-003"
                    ],
                    final_source_ids=["log-003"],
                    judgment="supported",
                )
            )

        applied = {
            atom.atom_id: "log-003"
            for atom in atoms[:repaired]
        }

        return DualEvaluationSnapshot(
            architecture=architecture,
            model="test-model",
            evaluated_at=datetime.now(timezone.utc),
            original_findings=1,
            atomic_claims=4,
            initially_failed=failed,
            repaired_atoms=repaired,
            decomposition_tokens=200,
            evidence_tokens=total_tokens - 300,
            semantic_tokens=100,
            total_tokens=total_tokens,
            atoms=atoms,
            semantics=[
                SemanticEvaluationSnapshot(
                    parent_claim_id="finding-001",
                    verdict="preserved",
                    no_hallucination=True,
                    no_omission=True,
                    no_meaning_drift=True,
                    explanation="Meaning preserved.",
                )
            ],
            applied_sources=applied,
            status="dual_verified",
        )

    def test_metric_calculation(self):
        snapshot = self.make_snapshot(
            "single_agent",
            failed=2,
            repaired=1,
        )

        metrics = extract_architecture_metrics(snapshot)

        self.assertEqual(metrics.atomic_claims, 4)
        self.assertEqual(metrics.initial_failure_rate, 0.5)
        self.assertEqual(metrics.repair_rate, 0.5)

    def test_comparison_deltas(self):
        single = self.make_snapshot(
            "single_agent",
            failed=2,
            repaired=1,
            total_tokens=1000,
        )

        multi = self.make_snapshot(
            "multi_agent",
            failed=1,
            repaired=1,
            total_tokens=1500,
        )

        result = compare_dual_evaluations(single, multi)

        self.assertEqual(result.atomic_claim_delta, 0)
        self.assertAlmostEqual(
            result.initial_failure_rate_delta,
            -0.25,
        )
        self.assertAlmostEqual(
            result.repair_rate_delta,
            0.5,
        )
        self.assertEqual(result.total_token_delta, 500)

    def test_no_failures_has_undefined_repair_rate(self):
        snapshot = self.make_snapshot(
            "single_agent",
            failed=0,
            repaired=0,
        )

        metrics = extract_architecture_metrics(snapshot)

        self.assertEqual(metrics.initial_failure_rate, 0)
        self.assertIsNone(metrics.repair_rate)

    def test_invalid_repair_count_rejected(self):
        snapshot = self.make_snapshot(
            "single_agent",
            failed=1,
            repaired=1,
        )
        snapshot.repaired_atoms = 2

        with self.assertRaisesRegex(
            ValueError,
            "Invalid repair metrics",
        ):
            extract_architecture_metrics(snapshot)

    def test_wrong_architecture_rejected(self):
        single = self.make_snapshot("multi_agent")
        multi = self.make_snapshot("single_agent")

        with self.assertRaisesRegex(
            ValueError,
            "Expected single_agent",
        ):
            compare_dual_evaluations(single, multi)

    @patch(
        "incident_assistant.evaluation."
        "compare_dual_evaluations.load_dual_evaluation"
    )
    def test_saved_comparison_loads_both(self, mock_load):
        single = self.make_snapshot("single_agent")
        multi = self.make_snapshot("multi_agent")

        mock_load.side_effect = [single, multi]

        result = compare_saved_dual_evaluations()

        self.assertEqual(result.single.architecture, "single_agent")
        self.assertEqual(result.multi.architecture, "multi_agent")
        self.assertEqual(mock_load.call_count, 2)


if __name__ == "__main__":
    unittest.main()
