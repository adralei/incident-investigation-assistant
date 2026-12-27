
import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path

from incident_assistant.evaluation.compare_role_aware_evaluations import (
    compare_role_aware_evaluations,
    load_role_aware_comparison,
)
from incident_assistant.evaluation.role_aware_evaluation_store import (
    RoleAwareAtomSnapshot,
    RoleAwareSemanticSnapshot,
    RoleAwareEvaluationSnapshot,
)


class TestCompareRoleAwareEvaluations(unittest.TestCase):
    """Tests paired role-aware evaluation metrics and snapshot loading."""

    def make_snapshot(
        self,
        architecture,
        factual_count=2,
        epistemic_count=1,
        total_tokens=1000,
        model="gpt-6-luna",
        parent_id="finding-001",
    ):
        atoms = []

        for index in range(factual_count):
            atoms.append(
                RoleAwareAtomSnapshot(
                    atom_id=f"{parent_id}.f{index + 1}",
                    parent_claim_id=parent_id,
                    claim=f"Factual claim {index + 1}",
                    role="factual_claim",
                    verification_status="supported",
                    original_source_ids=["log-003"],
                    final_source_ids=["log-003"],
                    explanation="Supported.",
                )
            )

        for index in range(epistemic_count):
            atoms.append(
                RoleAwareAtomSnapshot(
                    atom_id=f"{parent_id}.e{index + 1}",
                    parent_claim_id=parent_id,
                    claim=f"Epistemic claim {index + 1}",
                    role="epistemic_caveat",
                    verification_status="valid",
                    original_source_ids=["log-003"],
                    final_source_ids=["log-003"],
                    explanation="Valid caveat.",
                )
            )

        return RoleAwareEvaluationSnapshot(
            architecture=architecture,
            model=model,
            evaluated_at=datetime.now(timezone.utc),
            original_findings=1,
            atomic_claims=len(atoms),
            factual_count=factual_count,
            epistemic_count=epistemic_count,
            repaired_atoms=0,
            decomposition_tokens=total_tokens,
            classification_tokens=0,
            factual_verification_tokens=0,
            epistemic_tokens=0,
            semantic_tokens=0,
            total_tokens=total_tokens,
            atoms=atoms,
            semantics=[
                RoleAwareSemanticSnapshot(
                    parent_claim_id=parent_id,
                    verdict="preserved",
                    no_hallucination=True,
                    no_omission=True,
                    no_meaning_drift=True,
                    explanation="Meaning preserved.",
                )
            ],
            applied_sources={},
            status="role_aware_verified",
        )

    def test_comparison_metrics(self):
        single = self.make_snapshot(
            "single_agent",
            factual_count=2,
            epistemic_count=1,
            total_tokens=1000,
        )

        multi = self.make_snapshot(
            "multi_agent",
            factual_count=3,
            epistemic_count=2,
            total_tokens=1500,
        )

        result = compare_role_aware_evaluations(
            single,
            multi,
        )

        self.assertEqual(result.atomic_claim_delta, 2)
        self.assertEqual(result.factual_delta, 1)
        self.assertEqual(result.epistemic_delta, 1)
        self.assertEqual(result.token_delta, 500)
        self.assertEqual(result.token_change_percent, 50.0)
        self.assertEqual(result.token_savings, -500)
        self.assertAlmostEqual(
            result.single_tokens_per_atom,
            1000 / 3,
        )
        self.assertEqual(
            result.multi_tokens_per_atom,
            300.0,
        )

    def test_lower_multi_agent_cost(self):
        single = self.make_snapshot(
            "single_agent",
            total_tokens=2000,
        )
        multi = self.make_snapshot(
            "multi_agent",
            total_tokens=1500,
        )

        result = compare_role_aware_evaluations(
            single,
            multi,
        )

        self.assertEqual(result.token_delta, -500)
        self.assertEqual(result.token_savings, 500)
        self.assertEqual(
            result.token_change_percent,
            -25.0,
        )

    def test_zero_baseline_tokens(self):
        single = self.make_snapshot(
            "single_agent",
            total_tokens=0,
        )
        multi = self.make_snapshot(
            "multi_agent",
            total_tokens=100,
        )

        result = compare_role_aware_evaluations(
            single,
            multi,
        )

        self.assertIsNone(
            result.token_change_percent
        )

    def test_no_factual_atoms_has_no_repair_rate(self):
        single = self.make_snapshot(
            "single_agent",
            factual_count=0,
            epistemic_count=1,
        )
        multi = self.make_snapshot(
            "multi_agent",
            factual_count=0,
            epistemic_count=1,
        )

        result = compare_role_aware_evaluations(
            single,
            multi,
        )

        self.assertIsNone(result.single_repair_rate)
        self.assertIsNone(result.multi_repair_rate)

    def test_wrong_architecture_rejected(self):
        single = self.make_snapshot(
            "multi_agent",
        )
        multi = self.make_snapshot(
            "single_agent",
        )

        with self.assertRaisesRegex(
            ValueError,
            "requires single_agent and multi_agent",
        ):
            compare_role_aware_evaluations(
                single,
                multi,
            )

    def test_different_models_rejected(self):
        single = self.make_snapshot(
            "single_agent",
            model="model-a",
        )
        multi = self.make_snapshot(
            "multi_agent",
            model="model-b",
        )

        with self.assertRaisesRegex(
            ValueError,
            "model mismatch",
        ):
            compare_role_aware_evaluations(
                single,
                multi,
            )

    def test_different_parent_coverage_rejected(self):
        single = self.make_snapshot(
            "single_agent",
            parent_id="finding-001",
        )
        multi = self.make_snapshot(
            "multi_agent",
            parent_id="finding-002",
        )

        with self.assertRaisesRegex(
            ValueError,
            "Parent finding coverage mismatch",
        ):
            compare_role_aware_evaluations(
                single,
                multi,
            )

    def test_loads_persisted_snapshots(self):
        single = self.make_snapshot(
            "single_agent",
            total_tokens=1000,
        )
        multi = self.make_snapshot(
            "multi_agent",
            total_tokens=800,
        )

        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)

            for snapshot in [single, multi]:
                target = folder / (
                    f"{snapshot.architecture}"
                    "_role_aware_evaluation.json"
                )
                target.write_text(
                    snapshot.model_dump_json(indent=2),
                    encoding="utf-8",
                )

            comparison = load_role_aware_comparison(
                folder
            )

        self.assertEqual(
            comparison.token_delta,
            -200,
        )
        self.assertEqual(
            comparison.token_savings,
            200,
        )


if __name__ == "__main__":
    unittest.main()
