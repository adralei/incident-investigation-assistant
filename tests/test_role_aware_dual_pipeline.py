
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from incident_assistant.evaluation.atomic_claims import AtomicClaim
from incident_assistant.evaluation.atomic_claim_roles import (
    AtomicClaimRole,
    AtomicClaimRoleBatch,
)
from incident_assistant.evaluation.claim_extractor import ExtractedClaim
from incident_assistant.evaluation.semantic_preservation import (
    SemanticPreservationBatch,
    SemanticPreservationError,
    SemanticPreservationJudgment,
)
from incident_assistant.evaluation.role_aware_dual_pipeline import (
    run_role_aware_dual_pipeline,
)


MODULE = "incident_assistant.evaluation.role_aware_dual_pipeline"


class TestRoleAwareDualPipeline(unittest.TestCase):
    """Rol ayrımlı çift doğrulama hattının davranış testleri."""

    def setUp(self):
        self.client = object()
        self.sources = {
            "dep-001": {"status": "succeeded"},
        }

        self.parent = ExtractedClaim(
            claim_id="finding-004",
            claim=(
                "Deployment succeeded. "
                "Temporal order alone does not prove causality."
            ),
            source_ids=["dep-001"],
            claim_type="finding",
        )

        self.factual = AtomicClaim(
            atom_id="finding-004.a1",
            parent_claim_id="finding-004",
            claim="Deployment succeeded.",
            source_ids=["dep-001"],
        )

        self.epistemic = AtomicClaim(
            atom_id="finding-004.a2",
            parent_claim_id="finding-004",
            claim="Temporal order alone does not prove causality.",
            source_ids=["dep-001"],
        )

        self.atoms = [self.factual, self.epistemic]

        self.roles = AtomicClaimRoleBatch(
            roles=[
                AtomicClaimRole(
                    atom_id="finding-004.a1",
                    parent_claim_id="finding-004",
                    role="factual_claim",
                    explanation="Operational event.",
                ),
                AtomicClaimRole(
                    atom_id="finding-004.a2",
                    parent_claim_id="finding-004",
                    role="epistemic_caveat",
                    explanation="Inference boundary.",
                ),
            ]
        )

        self.semantic_batch = SemanticPreservationBatch(
            judgments=[
                SemanticPreservationJudgment(
                    parent_claim_id="finding-004",
                    verdict="preserved",
                    no_hallucination=True,
                    no_omission=True,
                    no_meaning_drift=True,
                    explanation="Meaning preserved.",
                )
            ]
        )

    def make_result(self, claim_id, input_tokens, output_tokens):
        return SimpleNamespace(
            claim_id=claim_id,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
        )

    def make_verification(self, repaired=True):
        initial = self.make_result(
            "finding-004.a1", 10, 5
        )

        candidate = self.make_result(
            "candidate-001", 20, 5
        )

        final = self.make_result(
            "finding-004.a1", 30, 5
        )

        workflow = SimpleNamespace(
            initial_results=[initial],
            repair_decisions=[
                SimpleNamespace(
                    candidate_results=[candidate]
                )
            ] if repaired else [],
        )

        repair = SimpleNamespace(
            applied_sources={
                "finding-004.a1": "dep-001"
            } if repaired else {},
            final_results=[final] if repaired else [initial],
        )

        return SimpleNamespace(
            corrected_atoms=[
                atom.model_copy(deep=True)
                for atom in self.atoms
            ],
            factual_workflow=workflow,
            factual_repair=repair,
            factual_count=1,
            epistemic_count=1,
            epistemic_tokens=40,
        )

    def configure_mocks(
        self,
        mock_decompose,
        mock_classify,
        mock_verify,
        mock_semantic,
        verification=None,
    ):
        mock_decompose.return_value = (
            [self.parent],
            self.atoms,
            100,
            20,
        )

        mock_classify.return_value = (
            self.roles,
            60,
            10,
        )

        mock_verify.return_value = (
            verification
            if verification is not None
            else self.make_verification()
        )

        mock_semantic.return_value = (
            self.semantic_batch,
            80,
            20,
        )

    @patch(f"{MODULE}.judge_semantic_preservation")
    @patch(f"{MODULE}.run_role_aware_verification")
    @patch(f"{MODULE}.classify_atomic_claim_roles")
    @patch(f"{MODULE}.run_decomposition")
    def test_successful_mixed_pipeline(
        self, mock_decompose, mock_classify,
        mock_verify, mock_semantic
    ):
        self.configure_mocks(
            mock_decompose, mock_classify,
            mock_verify, mock_semantic,
        )

        result = run_role_aware_dual_pipeline(
            self.client,
            "multi_agent",
            self.sources,
        )

        self.assertEqual(result.factual_count, 1)
        self.assertEqual(result.epistemic_count, 1)

        self.assertEqual(result.decomposition_tokens, 120)
        self.assertEqual(result.classification_tokens, 70)
        self.assertEqual(result.factual_verification_tokens, 75)
        self.assertEqual(result.epistemic_tokens, 40)
        self.assertEqual(result.semantic_tokens, 100)
        self.assertEqual(result.total_tokens, 405)

        mock_verify.assert_called_once_with(
            self.client,
            [self.parent],
            self.atoms,
            self.roles,
            self.sources,
        )

        mock_semantic.assert_called_once_with(
            self.client,
            [self.parent],
            result.corrected_atoms,
        )

    @patch(f"{MODULE}.judge_semantic_preservation")
    @patch(f"{MODULE}.run_role_aware_verification")
    @patch(f"{MODULE}.classify_atomic_claim_roles")
    @patch(f"{MODULE}.run_decomposition")
    def test_no_repair_avoids_double_counting(
        self, mock_decompose, mock_classify,
        mock_verify, mock_semantic
    ):
        self.configure_mocks(
            mock_decompose, mock_classify,
            mock_verify, mock_semantic,
            verification=self.make_verification(
                repaired=False
            ),
        )

        result = run_role_aware_dual_pipeline(
            self.client, "single_agent", self.sources
        )

        self.assertEqual(
            result.factual_verification_tokens, 15
        )
        self.assertEqual(result.total_tokens, 345)

    @patch(f"{MODULE}.judge_semantic_preservation")
    @patch(f"{MODULE}.run_role_aware_verification")
    @patch(f"{MODULE}.classify_atomic_claim_roles")
    @patch(f"{MODULE}.run_decomposition")
    def test_epistemic_only_pipeline(
        self, mock_decompose, mock_classify,
        mock_verify, mock_semantic
    ):
        only_epistemic = [self.epistemic]

        role_batch = AtomicClaimRoleBatch(
            roles=[self.roles.roles[1]]
        )

        mock_decompose.return_value = (
            [self.parent], only_epistemic, 10, 5
        )
        mock_classify.return_value = (
            role_batch, 8, 2
        )

        mock_verify.return_value = SimpleNamespace(
            corrected_atoms=[
                self.epistemic.model_copy(deep=True)
            ],
            factual_workflow=None,
            factual_repair=None,
            factual_count=0,
            epistemic_count=1,
            epistemic_tokens=25,
        )

        mock_semantic.return_value = (
            self.semantic_batch, 15, 5
        )

        result = run_role_aware_dual_pipeline(
            self.client, "multi_agent", self.sources
        )

        self.assertEqual(result.factual_count, 0)
        self.assertEqual(result.factual_verification_tokens, 0)
        self.assertEqual(result.total_tokens, 70)

    @patch(f"{MODULE}.judge_semantic_preservation")
    @patch(f"{MODULE}.run_role_aware_verification")
    @patch(f"{MODULE}.classify_atomic_claim_roles")
    @patch(f"{MODULE}.run_decomposition")
    def test_verification_failure_skips_semantic(
        self, mock_decompose, mock_classify,
        mock_verify, mock_semantic
    ):
        self.configure_mocks(
            mock_decompose, mock_classify,
            mock_verify, mock_semantic,
        )

        mock_verify.side_effect = RuntimeError(
            "Factual verification failed"
        )

        with self.assertRaisesRegex(
            RuntimeError, "Factual verification failed"
        ):
            run_role_aware_dual_pipeline(
                self.client, "multi_agent", self.sources
            )

        mock_semantic.assert_not_called()

    @patch(f"{MODULE}.judge_semantic_preservation")
    @patch(f"{MODULE}.run_role_aware_verification")
    @patch(f"{MODULE}.classify_atomic_claim_roles")
    @patch(f"{MODULE}.run_decomposition")
    def test_semantic_failure_propagates(
        self, mock_decompose, mock_classify,
        mock_verify, mock_semantic
    ):
        self.configure_mocks(
            mock_decompose, mock_classify,
            mock_verify, mock_semantic,
        )

        mock_semantic.side_effect = (
            SemanticPreservationError(
                "Semantic preservation failed"
            )
        )

        with self.assertRaises(SemanticPreservationError):
            run_role_aware_dual_pipeline(
                self.client, "multi_agent", self.sources
            )

    @patch(f"{MODULE}.judge_semantic_preservation")
    @patch(f"{MODULE}.run_role_aware_verification")
    @patch(f"{MODULE}.classify_atomic_claim_roles")
    @patch(f"{MODULE}.run_decomposition")
    def test_modified_atomic_claim_rejected(
        self, mock_decompose, mock_classify,
        mock_verify, mock_semantic
    ):
        verification = self.make_verification()

        verification.corrected_atoms[0].claim = (
            "Deployment caused the incident."
        )

        self.configure_mocks(
            mock_decompose, mock_classify,
            mock_verify, mock_semantic,
            verification=verification,
        )

        with self.assertRaisesRegex(
            RuntimeError, "atomic identity mismatch"
        ):
            run_role_aware_dual_pipeline(
                self.client, "multi_agent", self.sources
            )

        mock_semantic.assert_not_called()


if __name__ == "__main__":
    unittest.main()
