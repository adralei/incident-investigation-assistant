
import unittest

from pydantic import ValidationError

from incident_assistant.evaluation.atomic_claims import AtomicClaim
from incident_assistant.evaluation.claim_extractor import ExtractedClaim

from incident_assistant.evaluation.atomic_claim_roles import (
    AtomicClaimRole,
    AtomicClaimRoleBatch,
    AtomicClaimRoleError,
    partition_atomic_claims,
    validate_atomic_claim_roles,
    partition_atomic_claims_three_way,
)


class TestAtomicClaimRoles(unittest.TestCase):
    """Atomik iddia rolleri, doğrulama ve bölümleme testleri."""

    def setUp(self):
        self.parent = ExtractedClaim(
            claim_id="finding-004",
            claim=(
                "Deployment succeeded. "
                "Temporal order alone does not prove causality."
            ),
            source_ids=["dep-001"],
            claim_type="finding",
        )

        self.atoms = [
            AtomicClaim(
                atom_id="finding-004.a1",
                parent_claim_id="finding-004",
                claim="Deployment succeeded.",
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

    def make_role(self, atom_id, role):
        return AtomicClaimRole(
            atom_id=atom_id,
            parent_claim_id="finding-004",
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

    def test_valid_classification_accepted(self):
        validate_atomic_claim_roles(
            [self.parent],
            self.atoms,
            self.make_batch(),
        )

    def test_correct_partition(self):
        factual, epistemic = partition_atomic_claims(
            [self.parent],
            self.atoms,
            self.make_batch(),
        )

        self.assertEqual(len(factual), 1)
        self.assertEqual(len(epistemic), 1)

        self.assertEqual(
            factual[0].atom_id,
            "finding-004.a1",
        )
        self.assertEqual(
            epistemic[0].atom_id,
            "finding-004.a2",
        )

        self.assertEqual(
            self.atoms[1].source_ids,
            ["dep-001"],
        )

    def test_missing_classification_rejected(self):
        batch = AtomicClaimRoleBatch(
            roles=[
                self.make_role(
                    "finding-004.a1",
                    "factual_claim",
                ),
            ]
        )

        with self.assertRaisesRegex(
            AtomicClaimRoleError,
            "coverage mismatch",
        ):
            validate_atomic_claim_roles(
                [self.parent],
                self.atoms,
                batch,
            )

    def test_duplicate_classification_rejected(self):
        role = self.make_role(
            "finding-004.a1",
            "factual_claim",
        )

        batch = AtomicClaimRoleBatch(
            roles=[role, role],
        )

        with self.assertRaisesRegex(
            AtomicClaimRoleError,
            "Duplicate atomic claim role IDs",
        ):
            validate_atomic_claim_roles(
                [self.parent],
                self.atoms,
                batch,
            )

    def test_wrong_parent_rejected(self):
        batch = self.make_batch()

        batch.roles[1].parent_claim_id = (
            "finding-999"
        )

        with self.assertRaisesRegex(
            AtomicClaimRoleError,
            "parent mismatch",
        ):
            validate_atomic_claim_roles(
                [self.parent],
                self.atoms,
                batch,
            )

    def test_unknown_role_rejected(self):
        with self.assertRaises(ValidationError):
            AtomicClaimRole(
                atom_id="finding-004.a2",
                parent_claim_id="finding-004",
                role="automatically_supported",
                explanation="Invalid role.",
            )

    
    def test_three_way_partition(self):
        atoms = [
            self.atoms[0],
            self.atoms[1],
            AtomicClaim(
                atom_id="finding-004.a3",
                parent_claim_id="finding-004",
                claim="The provided records lack error details.",
                source_ids=["dep-001"],
            ),
        ]

        batch = AtomicClaimRoleBatch(
            roles=[
                self.make_role(
                    "finding-004.a1",
                    "factual_claim",
                ),
                self.make_role(
                    "finding-004.a2",
                    "epistemic_caveat",
                ),
                self.make_role(
                    "finding-004.a3",
                    "evidence_absence_claim",
                ),
            ]
        )

        factual, epistemic, absence = (
            partition_atomic_claims_three_way(
                [self.parent],
                atoms,
                batch,
            )
        )

        self.assertEqual(len(factual), 1)
        self.assertEqual(len(epistemic), 1)
        self.assertEqual(len(absence), 1)

        self.assertEqual(
            absence[0].atom_id,
            "finding-004.a3",
        )

    def test_legacy_partition_rejects_absence_role(self):
        batch = self.make_batch()

        batch.roles[1].role = "evidence_absence_claim"

        with self.assertRaisesRegex(
            AtomicClaimRoleError,
            "three-way verification routing",
        ):
            partition_atomic_claims(
                [self.parent],
                self.atoms,
                batch,
            )

    def test_three_way_partition_preserves_order(self):
        atoms = [
            self.atoms[1],
            self.atoms[0],
        ]

        batch = AtomicClaimRoleBatch(
            roles=[
                self.make_role(
                    "finding-004.a1",
                    "evidence_absence_claim",
                ),
                self.make_role(
                    "finding-004.a2",
                    "evidence_absence_claim",
                ),
            ]
        )

        factual, epistemic, absence = (
            partition_atomic_claims_three_way(
                [self.parent],
                atoms,
                batch,
            )
        )

        self.assertEqual(factual, [])
        self.assertEqual(epistemic, [])

        self.assertEqual(
            [atom.atom_id for atom in absence],
            ["finding-004.a2", "finding-004.a1"],
        )

    def test_missing_absence_role_rejected(self):
        batch = AtomicClaimRoleBatch(
            roles=[
                self.make_role(
                    "finding-004.a1",
                    "factual_claim",
                ),
            ]
        )

        with self.assertRaisesRegex(
            AtomicClaimRoleError,
            "coverage mismatch",
        ):
            partition_atomic_claims_three_way(
                [self.parent],
                self.atoms,
                batch,
            )


if __name__ == "__main__":
    unittest.main()
