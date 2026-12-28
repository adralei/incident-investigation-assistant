
import json
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock

from incident_assistant.evaluation.atomic_claims import (
    AtomicClaim,
)
from incident_assistant.evaluation.atomic_claim_roles import (
    AtomicClaimRole,
    AtomicClaimRoleBatch,
    AtomicClaimRoleError,
    partition_atomic_claims,
)
from incident_assistant.evaluation.claim_extractor import (
    ExtractedClaim,
)
from incident_assistant.evaluation.llm_claim_role_classifier import (
    classify_atomic_claim_roles,
)

from incident_assistant.evaluation.llm_claim_role_classifier import (
    ROLE_CLASSIFIER_INSTRUCTIONS,
)


class TestLLMClaimRoleClassifier(unittest.TestCase):
    """LLM ile atomik iddia rolleri sınıflandırma testleri."""

    def setUp(self):
        self.client = MagicMock()

        self.parent = ExtractedClaim(
            claim_id="finding-004",
            claim=(
                "Deployment succeeded at 09:05 UTC. "
                "Temporal order alone does not prove causality."
            ),
            source_ids=["dep-001"],
            claim_type="finding",
        )

        self.atoms = [
            AtomicClaim(
                atom_id="finding-004.a1",
                parent_claim_id="finding-004",
                claim="Deployment succeeded at 09:05 UTC.",
                source_ids=["dep-001"],
            ),
            AtomicClaim(
                atom_id="finding-004.a2",
                parent_claim_id="finding-004",
                claim=(
                    "Temporal order alone "
                    "does not prove causality."
                ),
                source_ids=["dep-001"],
            ),
        ]

    def make_role(
        self,
        atom_id,
        role,
        parent_claim_id="finding-004",
    ):
        return AtomicClaimRole(
            atom_id=atom_id,
            parent_claim_id=parent_claim_id,
            role=role,
            explanation="Classification completed.",
        )

    def make_batch(self):
        return AtomicClaimRoleBatch(
            roles=[
                self.make_role(
                    "finding-004.a1",
                    "factual_claim",
                ),
                self.make_role(
                    "finding-004.a2",
                    "epistemic_caveat",
                ),
            ]
        )

    def mock_response(self, batch, usage=None):
        self.client.responses.parse.return_value = (
            SimpleNamespace(
                output_parsed=batch,
                usage=usage,
            )
        )

    def test_valid_classification(self):
        self.mock_response(
            self.make_batch(),
            SimpleNamespace(
                input_tokens=200,
                output_tokens=50,
            ),
        )

        batch, input_tokens, output_tokens = (
            classify_atomic_claim_roles(
                self.client,
                [self.parent],
                self.atoms,
            )
        )

        factual, epistemic = partition_atomic_claims(
            [self.parent],
            self.atoms,
            batch,
        )

        self.assertEqual(len(factual), 1)
        self.assertEqual(len(epistemic), 1)
        self.assertEqual(input_tokens, 200)
        self.assertEqual(output_tokens, 50)

        self.client.responses.parse.assert_called_once()

    def test_parent_context_sent_to_model(self):
        self.mock_response(self.make_batch())

        classify_atomic_claim_roles(
            self.client,
            [self.parent],
            self.atoms,
        )

        kwargs = self.client.responses.parse.call_args.kwargs

        payload = json.loads(
            kwargs["input"][0]["content"]
        )

        self.assertEqual(
            payload["atomic_claims"][0]["parent_claim"],
            self.parent.claim,
        )
        self.assertEqual(
            len(payload["atomic_claims"]),
            2,
        )

    def test_missing_role_rejected(self):
        incomplete = AtomicClaimRoleBatch(
            roles=[
                self.make_role(
                    "finding-004.a1",
                    "factual_claim",
                )
            ]
        )

        self.mock_response(incomplete)

        with self.assertRaisesRegex(
            AtomicClaimRoleError,
            "coverage mismatch",
        ):
            classify_atomic_claim_roles(
                self.client,
                [self.parent],
                self.atoms,
            )

    def test_duplicate_role_rejected(self):
        role = self.make_role(
            "finding-004.a1",
            "factual_claim",
        )

        self.mock_response(
            AtomicClaimRoleBatch(
                roles=[role, role],
            )
        )

        with self.assertRaisesRegex(
            AtomicClaimRoleError,
            "Duplicate atomic claim role IDs",
        ):
            classify_atomic_claim_roles(
                self.client,
                [self.parent],
                self.atoms,
            )

    def test_wrong_parent_rejected(self):
        batch = self.make_batch()

        batch.roles[1].parent_claim_id = "finding-999"

        self.mock_response(batch)

        with self.assertRaisesRegex(
            AtomicClaimRoleError,
            "parent mismatch",
        ):
            classify_atomic_claim_roles(
                self.client,
                [self.parent],
                self.atoms,
            )

    def test_missing_output_rejected(self):
        self.mock_response(None)

        with self.assertRaisesRegex(
            RuntimeError,
            "did not return atomic claim roles",
        ):
            classify_atomic_claim_roles(
                self.client,
                [self.parent],
                self.atoms,
            )

    def test_invalid_atoms_prevent_api_call(self):
        invalid = self.atoms[0].model_copy(
            update={
                "parent_claim_id": "finding-999",
            }
        )

        with self.assertRaises(ValueError):
            classify_atomic_claim_roles(
                self.client,
                [self.parent],
                [invalid],
            )

        self.client.responses.parse.assert_not_called()

    def test_api_error_propagates(self):
        self.client.responses.parse.side_effect = (
            RuntimeError("API unavailable")
        )

        with self.assertRaisesRegex(
            RuntimeError,
            "API unavailable",
        ):
            classify_atomic_claim_roles(
                self.client,
                [self.parent],
                self.atoms,
            )


    
    def test_absence_role_supported_by_classifier_contract(self):
        self.assertIn(
            "evidence_absence_claim",
            ROLE_CLASSIFIER_INSTRUCTIONS,
        )

        batch = AtomicClaimRoleBatch(
            roles=[
                self.make_role(
                    "finding-004.a1",
                    "factual_claim",
                ),
                self.make_role(
                    "finding-004.a2",
                    "evidence_absence_claim",
                ),
            ]
        )

        self.mock_response(batch)

        result, _, _ = classify_atomic_claim_roles(
            self.client,
            [self.parent],
            self.atoms,
        )

        self.assertEqual(
            result.roles[1].role,
            "evidence_absence_claim",
        )



if __name__ == "__main__":
    unittest.main()
