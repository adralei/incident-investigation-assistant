
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from incident_assistant.evaluation.atomic_claims import AtomicClaim
from incident_assistant.evaluation.atomic_claim_roles import (
    AtomicClaimRole,
    AtomicClaimRoleBatch,
)
from incident_assistant.evaluation.claim_extractor import ExtractedClaim
from incident_assistant.evaluation.epistemic_claim_validator import (
    EpistemicJudgment,
    EpistemicJudgmentBatch,
    EpistemicValidationError,
)
from incident_assistant.evaluation.role_aware_verification import (
    run_role_aware_verification,
)

from incident_assistant.evaluation.controlled_source_repair import (
    ControlledRepairError,
)


MODULE = "incident_assistant.evaluation.role_aware_verification"


class TestRoleAwareVerification(unittest.TestCase):
    """Factual ve epistemik atomlara göre doğrulama akışı testleri."""

    def setUp(self):
        self.client = object()

        self.parent = ExtractedClaim(
            claim_id="finding-004",
            claim=(
                "Deployment succeeded. "
                "Temporal order alone does not prove causality."
            ),
            source_ids=["dep-001", "dep-002"],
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

        self.sources = {
            "dep-001": {"status": "failed"},
            "dep-002": {"status": "succeeded"},
        }

    def prepare_workflow_mock(self, mock_workflow):
        mock_workflow.return_value = SimpleNamespace(
            unresolved_atom_ids=[],
            initial_results=[],
            repair_decisions=[],
        )

    def make_roles(self, atoms, epistemic_ids):
        return AtomicClaimRoleBatch(
            roles=[
                AtomicClaimRole(
                    atom_id=atom.atom_id,
                    parent_claim_id=atom.parent_claim_id,
                    role=(
                        "epistemic_caveat"
                        if atom.atom_id in epistemic_ids
                        else "factual_claim"
                    ),
                    explanation="Role assigned.",
                )
                for atom in atoms
            ]
        )

    def make_repair(self, factual_atoms):
        corrected = [
            atom.model_copy(
                deep=True,
                update={"source_ids": ["dep-002"]},
            )
            for atom in factual_atoms
        ]

        final_results = [
            SimpleNamespace(
                claim_id=atom.atom_id,
                claim=atom.claim,
                source_ids=atom.source_ids,
                judgment=SimpleNamespace(label="supported"),
            )
            for atom in corrected
        ]

        return SimpleNamespace(
            corrected_atoms=corrected,
            final_results=final_results,
        )

    def make_epistemic_batch(self, atoms):
        return EpistemicJudgmentBatch(
            judgments=[
                EpistemicJudgment(
                    atom_id=atom.atom_id,
                    status="valid",
                    reasoning_valid=True,
                    context_consistent=True,
                    no_unwarranted_certainty=True,
                    explanation="Valid caveat.",
                )
                for atom in atoms
            ]
        )

    @patch(f"{MODULE}.validate_epistemic_claims")
    @patch(f"{MODULE}.execute_controlled_repair")
    @patch(f"{MODULE}.run_atomic_repair_workflow")
    def test_mixed_roles_verified(
        self, mock_workflow, mock_repair, mock_epistemic
    ):
        self.prepare_workflow_mock(mock_workflow)
        atoms = [self.factual, self.epistemic]
        roles = self.make_roles(
            atoms, {"finding-004.a2"}
        )

        mock_repair.return_value = self.make_repair(
            [self.factual]
        )
        mock_epistemic.return_value = (
            self.make_epistemic_batch([self.epistemic]),
            100,
            30,
        )

        result = run_role_aware_verification(
            self.client,
            [self.parent],
            atoms,
            roles,
            self.sources,
        )

        self.assertEqual(result.factual_count, 1)
        self.assertEqual(result.epistemic_count, 1)
        self.assertEqual(result.epistemic_tokens, 130)

        self.assertEqual(
            [a.atom_id for a in result.corrected_atoms],
            ["finding-004.a1", "finding-004.a2"],
        )

        self.assertEqual(
            result.corrected_atoms[0].source_ids,
            ["dep-002"],
        )
        self.assertEqual(
            result.corrected_atoms[1].source_ids,
            ["dep-001"],
        )
        self.assertEqual(self.factual.source_ids, ["dep-001"])

        factual_args = mock_workflow.call_args.args
        self.assertEqual(
            [a.atom_id for a in factual_args[2]],
            ["finding-004.a1"],
        )
        mock_repair.assert_called_once()
        mock_epistemic.assert_called_once()

    @patch(f"{MODULE}.validate_epistemic_claims")
    @patch(f"{MODULE}.execute_controlled_repair")
    @patch(f"{MODULE}.run_atomic_repair_workflow")
    def test_only_epistemic_skips_factual_pipeline(
        self, mock_workflow, mock_repair, mock_epistemic
    ):
        self.prepare_workflow_mock(mock_workflow)
        atoms = [self.epistemic]
        roles = self.make_roles(
            atoms, {"finding-004.a2"}
        )

        mock_epistemic.return_value = (
            self.make_epistemic_batch(atoms),
            40,
            10,
        )

        result = run_role_aware_verification(
            self.client, [self.parent], atoms,
            roles, self.sources,
        )

        self.assertEqual(result.factual_count, 0)
        self.assertEqual(result.epistemic_count, 1)
        self.assertIsNone(result.factual_repair)
        mock_workflow.assert_not_called()
        mock_repair.assert_not_called()

    @patch(f"{MODULE}.validate_epistemic_claims")
    @patch(f"{MODULE}.execute_controlled_repair")
    @patch(f"{MODULE}.run_atomic_repair_workflow")
    def test_only_factual_skips_epistemic_api(
        self, mock_workflow, mock_repair, mock_epistemic
    ):
        self.prepare_workflow_mock(mock_workflow)
        atoms = [self.factual]
        roles = self.make_roles(atoms, set())

        mock_repair.return_value = self.make_repair(atoms)
        mock_epistemic.return_value = (
            EpistemicJudgmentBatch(judgments=[]),
            0,
            0,
        )

        result = run_role_aware_verification(
            self.client, [self.parent], atoms,
            roles, self.sources,
        )

        self.assertEqual(result.factual_count, 1)
        self.assertEqual(result.epistemic_count, 0)
        self.assertEqual(result.epistemic_tokens, 0)
        mock_repair.assert_called_once()

    @patch(f"{MODULE}.validate_epistemic_claims")
    @patch(f"{MODULE}.execute_controlled_repair")
    @patch(f"{MODULE}.run_atomic_repair_workflow")
    def test_factual_failure_skips_epistemic(
        self, mock_workflow, mock_repair, mock_epistemic
    ):
        self.prepare_workflow_mock(mock_workflow)
        atoms = [self.factual, self.epistemic]
        roles = self.make_roles(
            atoms, {"finding-004.a2"}
        )

        mock_repair.side_effect = RuntimeError(
            "Unresolved factual repair"
        )

        with self.assertRaisesRegex(
            RuntimeError, "Unresolved factual repair"
        ):
            run_role_aware_verification(
                self.client, [self.parent], atoms,
                roles, self.sources,
            )

        mock_epistemic.assert_not_called()

    @patch(f"{MODULE}.validate_epistemic_claims")
    @patch(f"{MODULE}.execute_controlled_repair")
    @patch(f"{MODULE}.run_atomic_repair_workflow")
    def test_epistemic_failure_propagates(
        self, mock_workflow, mock_repair, mock_epistemic
    ):
        self.prepare_workflow_mock(mock_workflow)
        atoms = [self.factual, self.epistemic]
        roles = self.make_roles(
            atoms, {"finding-004.a2"}
        )

        mock_repair.return_value = self.make_repair(
            [self.factual]
        )
        mock_epistemic.side_effect = (
            EpistemicValidationError(
                "Epistemic validation failed"
            )
        )

        with self.assertRaises(EpistemicValidationError):
            run_role_aware_verification(
                self.client, [self.parent], atoms,
                roles, self.sources,
            )

    @patch(f"{MODULE}.validate_epistemic_claims")
    @patch(f"{MODULE}.execute_controlled_repair")
    @patch(f"{MODULE}.run_atomic_repair_workflow")
    def test_unsupported_factual_result_rejected(
        self, mock_workflow, mock_repair, mock_epistemic
    ):
        self.prepare_workflow_mock(mock_workflow)
        atoms = [self.factual, self.epistemic]
        roles = self.make_roles(
            atoms, {"finding-004.a2"}
        )

        repair = self.make_repair([self.factual])
        repair.final_results[0].judgment.label = (
            "insufficient_evidence"
        )
        mock_repair.return_value = repair

        with self.assertRaisesRegex(
            RuntimeError, "Factual verification mismatch"
        ):
            run_role_aware_verification(
                self.client, [self.parent], atoms,
                roles, self.sources,
            )

        mock_epistemic.assert_not_called()

    @patch(f"{MODULE}.validate_epistemic_claims")
    @patch(f"{MODULE}.execute_controlled_repair")
    @patch(f"{MODULE}.run_atomic_repair_workflow")
    def test_unresolved_repair_has_diagnostics(
        self, mock_workflow, mock_repair, mock_epistemic
    ):
        """Reports unresolved atoms before attempting controlled repair."""
        self.prepare_workflow_mock(mock_workflow)
        atoms = [self.factual, self.epistemic]
        roles = self.make_roles(
            atoms, {"finding-004.a2"}
        )

        mock_workflow.return_value = SimpleNamespace(
            unresolved_atom_ids=["finding-004.a1"],
            initial_results=[
                SimpleNamespace(
                    claim_id="finding-004.a1",
                    judgment=SimpleNamespace(
                        label="insufficient_evidence",
                        explanation="Source does not support claim.",
                    ),
                )
            ],
            repair_decisions=[],
        )

        with self.assertRaisesRegex(
            ControlledRepairError,
            "No candidates available",
        ) as context:
            run_role_aware_verification(
                self.client,
                [self.parent],
                atoms,
                roles,
                self.sources,
            )

        message = str(context.exception)

        self.assertIn("finding-004.a1", message)
        self.assertIn("Deployment succeeded.", message)
        self.assertIn("insufficient_evidence", message)

        mock_repair.assert_not_called()
        mock_epistemic.assert_not_called()



if __name__ == "__main__":
    unittest.main()
