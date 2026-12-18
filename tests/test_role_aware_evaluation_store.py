
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from pydantic import ValidationError

from incident_assistant.evaluation.atomic_claims import AtomicClaim
from incident_assistant.evaluation.atomic_claim_roles import (
    AtomicClaimRole,
    AtomicClaimRoleBatch,
)
from incident_assistant.evaluation.claim_extractor import ExtractedClaim
from incident_assistant.evaluation.epistemic_claim_validator import (
    EpistemicJudgment,
    EpistemicJudgmentBatch,
)
from incident_assistant.evaluation.semantic_preservation import (
    SemanticPreservationBatch,
    SemanticPreservationJudgment,
)
from incident_assistant.evaluation.role_aware_evaluation_store import (
    RoleAwareEvaluationSnapshot,
    build_role_aware_snapshot,
    load_role_aware_evaluation,
    save_role_aware_evaluation,
)


class TestRoleAwareEvaluationStore(unittest.TestCase):
    """Rol ayrımlı değerlendirme snapshot'larının saklama testleri."""

    def make_result(self):
        parent = ExtractedClaim(
            claim_id="finding-004",
            claim=(
                "Deployment succeeded. "
                "Temporal order alone does not prove causality."
            ),
            source_ids=["dep-001", "dep-002"],
            claim_type="finding",
        )

        factual = AtomicClaim(
            atom_id="finding-004.a1",
            parent_claim_id="finding-004",
            claim="Deployment succeeded.",
            source_ids=["dep-001"],
        )

        epistemic = AtomicClaim(
            atom_id="finding-004.a2",
            parent_claim_id="finding-004",
            claim="Temporal order alone does not prove causality.",
            source_ids=["dep-001"],
        )

        corrected_factual = factual.model_copy(
            deep=True,
            update={"source_ids": ["dep-002"]},
        )

        roles = AtomicClaimRoleBatch(
            roles=[
                AtomicClaimRole(
                    atom_id=factual.atom_id,
                    parent_claim_id=parent.claim_id,
                    role="factual_claim",
                    explanation="Operational fact.",
                ),
                AtomicClaimRole(
                    atom_id=epistemic.atom_id,
                    parent_claim_id=parent.claim_id,
                    role="epistemic_caveat",
                    explanation="Inference limitation.",
                ),
            ]
        )

        factual_judgment = SimpleNamespace(
            claim_id=factual.atom_id,
            claim=factual.claim,
            source_ids=["dep-002"],
            judgment=SimpleNamespace(
                label="supported",
                explanation="Deployment record supports the claim.",
            ),
        )

        epistemic_judgment = EpistemicJudgment(
            atom_id=epistemic.atom_id,
            status="valid",
            reasoning_valid=True,
            context_consistent=True,
            no_unwarranted_certainty=True,
            explanation="Causality is not established.",
        )

        semantic_judgment = SemanticPreservationJudgment(
            parent_claim_id=parent.claim_id,
            verdict="preserved",
            no_hallucination=True,
            no_omission=True,
            no_meaning_drift=True,
            explanation="Meaning preserved.",
        )

        verification = SimpleNamespace(
            factual_repair=SimpleNamespace(
                final_results=[factual_judgment],
                applied_sources={
                    factual.atom_id: "dep-002",
                },
            ),
            epistemic_batch=EpistemicJudgmentBatch(
                judgments=[epistemic_judgment]
            ),
        )

        return SimpleNamespace(
            architecture="multi_agent",
            parents=[parent],
            original_atoms=[factual, epistemic],
            corrected_atoms=[corrected_factual, epistemic],
            role_batch=roles,
            verification=verification,
            semantic_batch=SemanticPreservationBatch(
                judgments=[semantic_judgment]
            ),
            factual_count=1,
            epistemic_count=1,
            decomposition_tokens=100,
            classification_tokens=50,
            factual_verification_tokens=200,
            epistemic_tokens=80,
            semantic_tokens=70,
            total_tokens=500,
        )

    def test_valid_mixed_snapshot(self):
        snapshot = build_role_aware_snapshot(
            self.make_result()
        )

        self.assertEqual(snapshot.atomic_claims, 2)
        self.assertEqual(snapshot.factual_count, 1)
        self.assertEqual(snapshot.epistemic_count, 1)
        self.assertEqual(snapshot.repaired_atoms, 1)
        self.assertEqual(snapshot.total_tokens, 500)

        self.assertEqual(
            snapshot.atoms[0].verification_status,
            "supported",
        )
        self.assertEqual(
            snapshot.atoms[1].verification_status,
            "valid",
        )

    def test_save_and_load(self):
        with tempfile.TemporaryDirectory() as directory:
            path = save_role_aware_evaluation(
                self.make_result(),
                Path(directory),
            )

            self.assertTrue(path.exists())
            self.assertEqual(
                path.name,
                "multi_agent_role_aware_evaluation.json",
            )

            loaded = load_role_aware_evaluation(
                "multi_agent",
                Path(directory),
            )

            self.assertEqual(loaded.schema_version, 1)
            self.assertEqual(loaded.factual_count, 1)
            self.assertEqual(loaded.epistemic_count, 1)
            self.assertEqual(
                loaded.atoms[0].final_source_ids,
                ["dep-002"],
            )

    def test_wrong_factual_judgment_rejected(self):
        result = self.make_result()

        result.verification.factual_repair.final_results[
            0
        ].judgment.label = "insufficient_evidence"

        with self.assertRaisesRegex(
            ValueError,
            "Invalid factual judgment",
        ):
            build_role_aware_snapshot(result)

    def test_invalid_epistemic_judgment_rejected(self):
        result = self.make_result()

        result.verification.epistemic_batch.judgments[
            0
        ].no_unwarranted_certainty = False

        with self.assertRaisesRegex(
            ValueError,
            "Invalid epistemic judgment",
        ):
            build_role_aware_snapshot(result)

    def test_modified_epistemic_source_rejected(self):
        result = self.make_result()

        result.corrected_atoms[1] = (
            result.corrected_atoms[1].model_copy(
                deep=True,
                update={"source_ids": ["dep-002"]},
            )
        )

        with self.assertRaisesRegex(
            ValueError,
            "Invalid epistemic judgment",
        ):
            build_role_aware_snapshot(result)

    def test_tampered_snapshot_rejected(self):
        snapshot = build_role_aware_snapshot(
            self.make_result()
        )

        data = snapshot.model_dump()
        data["atoms"][1]["verification_status"] = "supported"

        with self.assertRaises(ValidationError):
            RoleAwareEvaluationSnapshot.model_validate(data)

    def test_token_mismatch_rejected(self):
        result = self.make_result()
        result.total_tokens = 999

        with self.assertRaisesRegex(
            ValidationError,
            "Token total mismatch",
        ):
            build_role_aware_snapshot(result)


if __name__ == "__main__":
    unittest.main()
