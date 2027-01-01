
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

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
from incident_assistant.evaluation.three_role_evaluation_store import (
    ThreeRoleEvaluationStoreError,
    build_three_role_snapshot,
    save_three_role_evaluation,
    load_three_role_evaluation,
)


class TestThreeRoleEvaluationStore(unittest.TestCase):

    def setUp(self):
        self.parent = ExtractedClaim(
            claim_id="finding-001",
            claim="GET /orders returned HTTP 500.",
            source_ids=["log-002", "log-003"],
            claim_type="finding",
        )

        self.original = AtomicClaim(
            atom_id="finding-001.a1",
            parent_claim_id="finding-001",
            claim="GET /orders returned HTTP 500.",
            source_ids=["log-002"],
        )

        self.corrected = AtomicClaim(
            atom_id="finding-001.a1",
            parent_claim_id="finding-001",
            claim=self.original.claim,
            source_ids=["log-003"],
        )

        self.roles = AtomicClaimRoleBatch(
            roles=[
                AtomicClaimRole(
                    atom_id="finding-001.a1",
                    parent_claim_id="finding-001",
                    role="factual_claim",
                    explanation="Operational fact.",
                )
            ]
        )

        self.semantic = SimpleNamespace(
            parent_claim_id="finding-001",
            verdict="preserved",
            no_hallucination=True,
            no_omission=True,
            no_meaning_drift=True,
            explanation="Meaning preserved.",
        )

        verification = SimpleNamespace(
            atom_statuses=(
                ("finding-001.a1", "supported"),
            )
        )

        integration = SimpleNamespace(
            verification=verification,
            repaired_atom_ids=("finding-001.a1",),
        )

        execution = SimpleNamespace(
            integration=integration,
            status="three_role_verified",
        )

        metrics = SimpleNamespace(
            epistemic_input_tokens=0,
            epistemic_output_tokens=0,
        )

        self.result = SimpleNamespace(
            status="three_role_semantically_verified",
            execution=execution,
            runners=SimpleNamespace(metrics=metrics),
            corrected_atoms=(self.corrected,),
            total_verified=1,
            semantic_batch=SimpleNamespace(
                judgments=[self.semantic]
            ),
            semantic_input_tokens=100,
            semantic_output_tokens=25,
        )

    def build(self):
        return build_three_role_snapshot(
            "single_agent",
            [self.parent],
            [self.original],
            self.roles,
            self.result,
        )

    def test_successful_snapshot(self):
        snapshot = self.build()

        self.assertEqual(
            snapshot["status"],
            "three_role_semantically_verified",
        )

        self.assertEqual(
            snapshot["factual_count"],
            1,
        )
        self.assertEqual(
            snapshot["repaired_atom_ids"],
            ["finding-001.a1"],
        )
        self.assertEqual(
            snapshot["atoms"][0]["final_source_ids"],
            ["log-003"],
        )

    def test_incomplete_token_accounting_explicit(self):
        snapshot = self.build()
        metrics = snapshot["token_metrics"]

        self.assertIsNone(
            metrics["factual_verification_tokens"]
        )
        self.assertIsNone(
            metrics["total_pipeline_tokens"]
        )
        self.assertFalse(
            metrics["accounting_complete"]
        )
        self.assertEqual(
            metrics["semantic_tokens"],
            125,
        )

    def test_wrong_verification_status_rejected(self):
        self.result.execution.integration.verification.atom_statuses = (
            ("finding-001.a1", "valid"),
        )

        with self.assertRaisesRegex(
            ThreeRoleEvaluationStoreError,
            "Wrong verification status",
        ):
            self.build()

    def test_outside_parent_sources_rejected(self):
        self.corrected.source_ids = ["log-999"]

        with self.assertRaisesRegex(
            ThreeRoleEvaluationStoreError,
            "Invalid final sources",
        ):
            self.build()

    def test_semantic_failure_rejected(self):
        self.semantic.no_omission = False

        with self.assertRaisesRegex(
            ThreeRoleEvaluationStoreError,
            "Semantic preservation failed",
        ):
            self.build()

    def test_save_and_load_snapshot(self):
        with tempfile.TemporaryDirectory() as directory:
            path = save_three_role_evaluation(
                "single_agent",
                [self.parent],
                [self.original],
                self.roles,
                self.result,
                Path(directory),
            )

            self.assertTrue(path.exists())
            self.assertEqual(
                path.name,
                "single_agent_three_role_evaluation.json",
            )

            snapshot = load_three_role_evaluation(
                "single_agent",
                Path(directory),
            )

            self.assertEqual(
                snapshot["atomic_claims"],
                1,
            )
            self.assertEqual(
                snapshot["atoms"][0]["verification_status"],
                "supported",
            )


if __name__ == "__main__":
    unittest.main()
