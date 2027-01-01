
import unittest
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
from incident_assistant.evaluation.evidence_absence_claims import (
    EvidenceAbsenceClaim,
)
from incident_assistant.evaluation.absence_scope_binding import (
    AbsenceScopeBindingError,
)
from incident_assistant.evaluation.three_role_verified_integration import (
    ThreeRoleIntegrationError,
    integrate_verified_three_role_results,
)
from incident_assistant.evaluation.three_role_verification_adapters import (
    VerificationAdapterError,
)


class TestThreeRoleVerifiedIntegration(unittest.TestCase):

    def setUp(self):
        self.quote = (
            "İncelenen log-003 ve log-004 kayıtlarında"
        )

        self.absence_text = (
            self.quote
            + " yapılandırılmış hata diagnostik "
            "bilgisi bulunmuyor."
        )

        self.parents = [
            ExtractedClaim(
                claim_id="finding-002",
                claim=(
                    "09:07 UTC'de GET /orders HTTP 500 "
                    "döndürdü. "
                    + self.absence_text
                    + " Zaman sıralaması tek başına "
                    "nedenselliği kanıtlamaz."
                ),
                source_ids=["log-002", "log-003", "log-004"],
                claim_type="finding",
            )
        ]

        self.factual = AtomicClaim(
            atom_id="finding-002.a1",
            parent_claim_id="finding-002",
            claim="09:07 UTC'de GET /orders HTTP 500 döndürdü.",
            source_ids=["log-002"],
        )

        self.epistemic = AtomicClaim(
            atom_id="finding-002.a2",
            parent_claim_id="finding-002",
            claim=(
                "Zaman sıralaması tek başına "
                "nedenselliği kanıtlamaz."
            ),
            source_ids=["log-003"],
        )

        self.absence = AtomicClaim(
            atom_id="finding-002.a3",
            parent_claim_id="finding-002",
            claim=self.absence_text,
            source_ids=["log-003", "log-004"],
        )

        self.atoms = [
            self.factual,
            self.epistemic,
            self.absence,
        ]

        self.roles = AtomicClaimRoleBatch(
            roles=[
                AtomicClaimRole(
                    atom_id="finding-002.a1",
                    parent_claim_id="finding-002",
                    role="factual_claim",
                    explanation="Operational fact.",
                ),
                AtomicClaimRole(
                    atom_id="finding-002.a2",
                    parent_claim_id="finding-002",
                    role="epistemic_caveat",
                    explanation="Reasoning limitation.",
                ),
                AtomicClaimRole(
                    atom_id="finding-002.a3",
                    parent_claim_id="finding-002",
                    role="evidence_absence_claim",
                    explanation="Scoped absence.",
                ),
            ]
        )

        self.sources = {
            "log-002": {
                "timestamp": "2026-10-20T09:03:00Z",
                "status_code": 200,
                "message": "GET /orders succeeded",
            },
            "log-003": {
                "timestamp": "2026-10-20T09:07:00Z",
                "status_code": 500,
                "message": "GET /orders failed",
            },
            "log-004": {
                "timestamp": "2026-10-20T09:08:00Z",
                "status_code": 500,
                "message": "POST /checkout failed",
            },
        }

        self.corrected = AtomicClaim(
            atom_id=self.factual.atom_id,
            parent_claim_id=self.factual.parent_claim_id,
            claim=self.factual.claim,
            source_ids=["log-003"],
        )

        self.factual_repair = SimpleNamespace(
            corrected_atoms=[self.corrected],
            final_results=[
                SimpleNamespace(
                    claim_id=self.factual.atom_id,
                    claim=self.factual.claim,
                    source_ids=["log-003"],
                    judgment=SimpleNamespace(
                        label="supported",
                    ),
                )
            ],
        )

        self.epistemic_batch = SimpleNamespace(
            judgments=[
                SimpleNamespace(
                    atom_id=self.epistemic.atom_id,
                    status="valid",
                    reasoning_valid=True,
                    context_consistent=True,
                    no_unwarranted_certainty=True,
                )
            ]
        )

        self.absence_claim = EvidenceAbsenceClaim(
            atom_id=self.absence.atom_id,
            parent_claim_id=self.absence.parent_claim_id,
            claim=self.absence.claim,
            evidence_scope="provided_records",
            absence_target="structured_diagnostics",
            source_ids=["log-003", "log-004"],
            scope_explanation="Explicit records only.",
        )

    def execute(
        self,
        *,
        factual_repair="default",
        epistemic_batch="default",
        absence_claims=None,
        scope_quotes=None,
    ):
        if factual_repair == "default":
            factual_repair = self.factual_repair

        if epistemic_batch == "default":
            epistemic_batch = self.epistemic_batch

        return integrate_verified_three_role_results(
            parents=self.parents,
            atoms=self.atoms,
            roles=self.roles,
            sources=self.sources,
            factual_repair=factual_repair,
            epistemic_batch=epistemic_batch,
            absence_claims=(
                {self.absence.atom_id: self.absence_claim}
                if absence_claims is None
                else absence_claims
            ),
            scope_quotes=(
                {self.absence.atom_id: self.quote}
                if scope_quotes is None
                else scope_quotes
            ),
        )

    def test_three_roles_verified_together(self):
        result = self.execute()

        self.assertEqual(
            result.status,
            "three_role_verified",
        )
        self.assertEqual(result.total_verified, 3)
        self.assertEqual(
            result.verification.factual_count,
            1,
        )
        self.assertEqual(
            result.verification.epistemic_count,
            1,
        )
        self.assertEqual(
            result.verification.absence_count,
            1,
        )

    def test_factual_repair_preserved(self):
        result = self.execute()

        self.assertEqual(
            result.repaired_atom_ids,
            ("finding-002.a1",),
        )

        self.assertEqual(
            result.corrected_atoms[0].source_ids,
            ["log-003"],
        )

    def test_epistemic_and_absence_sources_unchanged(self):
        result = self.execute()

        self.assertEqual(
            result.corrected_atoms[1].source_ids,
            ["log-003"],
        )

        self.assertEqual(
            result.corrected_atoms[2].source_ids,
            ["log-003", "log-004"],
        )

    def test_missing_factual_result_rejected(self):
        with self.assertRaisesRegex(
            ThreeRoleIntegrationError,
            "Missing factual verification result",
        ):
            self.execute(factual_repair=None)

    def test_missing_epistemic_result_rejected(self):
        with self.assertRaisesRegex(
            ThreeRoleIntegrationError,
            "Missing epistemic verification result",
        ):
            self.execute(epistemic_batch=None)

    def test_invalid_final_evidence_rejected(self):
        self.corrected.source_ids = ["log-999"]

        with self.assertRaisesRegex(
            VerificationAdapterError,
            "Invalid final evidence scope",
        ):
            self.execute()

    def test_ambiguous_absence_rejected(self):
        self.absence.claim = (
            "Kayıtlarda hata ayrıntısı bulunmuyor."
        )
        self.absence_claim.claim = self.absence.claim

        with self.assertRaises(
            AbsenceScopeBindingError
        ):
            self.execute(
                scope_quotes={
                    self.absence.atom_id:
                    self.absence.claim,
                }
            )

    def test_corrected_atom_order_preserved(self):
        result = self.execute()

        self.assertEqual(
            [
                atom.atom_id
                for atom in result.corrected_atoms
            ],
            [
                "finding-002.a1",
                "finding-002.a2",
                "finding-002.a3",
            ],
        )


if __name__ == "__main__":
    unittest.main()
