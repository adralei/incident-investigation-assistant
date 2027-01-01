
import unittest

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
from incident_assistant.evaluation.three_role_preflight import (
    ThreeRolePreflightError,
    run_three_role_preflight,
)


class TestThreeRolePreflight(unittest.TestCase):

    def setUp(self):
        self.quote = (
            "İncelenen log-003 ve log-004 kayıtlarında"
        )

        self.absence_text = (
            self.quote
            + " yapılandırılmış hata diagnostik "
            "bilgisi bulunmuyor."
        )

        self.parent = ExtractedClaim(
            claim_id="finding-002",
            claim=(
                "09:07 UTC'de HTTP 500 kaydı var. "
                + self.absence_text
            ),
            source_ids=["log-003", "log-004"],
            claim_type="finding",
        )

        self.factual = AtomicClaim(
            atom_id="finding-002.a1",
            parent_claim_id="finding-002",
            claim="09:07 UTC'de HTTP 500 kaydı var.",
            source_ids=["log-003"],
        )

        self.absence = AtomicClaim(
            atom_id="finding-002.a2",
            parent_claim_id="finding-002",
            claim=self.absence_text,
            source_ids=["log-003", "log-004"],
        )

        self.atoms = [
            self.factual,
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
                    role="evidence_absence_claim",
                    explanation="Record-scoped absence.",
                ),
            ]
        )

        self.sources = {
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

        self.claim = EvidenceAbsenceClaim(
            atom_id=self.absence.atom_id,
            parent_claim_id=self.parent.claim_id,
            claim=self.absence.claim,
            evidence_scope="provided_records",
            absence_target="structured_diagnostics",
            source_ids=list(self.absence.source_ids),
            scope_explanation="Explicit records.",
        )

    def execute(
        self,
        *,
        atoms=None,
        roles=None,
        claims=None,
        quotes=None,
    ):
        return run_three_role_preflight(
            parents=[self.parent],
            atoms=self.atoms if atoms is None else atoms,
            roles=self.roles if roles is None else roles,
            sources=self.sources,
            absence_claims=(
                {self.absence.atom_id: self.claim}
                if claims is None
                else claims
            ),
            scope_quotes=(
                {self.absence.atom_id: self.quote}
                if quotes is None
                else quotes
            ),
        )

    def test_valid_preflight(self):
        result = self.execute()

        self.assertEqual(result.total_atoms, 2)
        self.assertTrue(
            result.requires_factual_verification
        )
        self.assertFalse(
            result.requires_epistemic_verification
        )

        self.assertEqual(
            result.absence_result.verified_count,
            1,
        )

    def test_empty_atoms_rejected(self):
        empty_roles = AtomicClaimRoleBatch(
            roles=[]
        )

        with self.assertRaisesRegex(
            ThreeRolePreflightError,
            "empty atomic claim batch",
        ):
            self.execute(
                atoms=[],
                roles=empty_roles,
                claims={},
                quotes={},
            )

    def test_missing_source_rejected(self):
        del self.sources["log-004"]

        with self.assertRaisesRegex(
            ThreeRolePreflightError,
            "Missing evidence source",
        ):
            self.execute()

    
    def test_source_outside_parent_rejected(self):
        self.sources["log-999"] = {
            "timestamp": "2026-10-20T09:09:00Z",
            "status_code": 500,
            "message": "Unexpected error",
        }

        self.factual.source_ids = ["log-999"]

        with self.assertRaisesRegex(
            ValueError,
            "Unknown evidence sources",
        ):
            self.execute()


    
    def test_duplicate_sources_rejected(self):
        self.factual.source_ids = [
            "log-003",
            "log-003",
        ]

        with self.assertRaisesRegex(
            ValueError,
            "Duplicate evidence sources",
        ):
            self.execute()


    def test_ambiguous_absence_rejected(self):
        self.absence.claim = (
            "Kayıtlarda hata ayrıntısı bulunmuyor."
        )
        self.claim.claim = self.absence.claim

        with self.assertRaises(
            AbsenceScopeBindingError
        ):
            self.execute(
                quotes={
                    self.absence.atom_id:
                    self.absence.claim,
                }
            )

    def test_missing_absence_contract_rejected(self):
        with self.assertRaisesRegex(
            ValueError,
            "Absence claim coverage mismatch",
        ):
            self.execute(claims={})

    def test_factual_only_requires_no_absence(self):
        factual_roles = AtomicClaimRoleBatch(
            roles=[self.roles.roles[0]]
        )

        result = self.execute(
            atoms=[self.factual],
            roles=factual_roles,
            claims={},
            quotes={},
        )

        self.assertEqual(result.total_atoms, 1)
        self.assertEqual(
            result.absence_result.verified_count,
            0,
        )
        self.assertTrue(
            result.requires_factual_verification
        )
        self.assertFalse(
            result.requires_epistemic_verification
        )


if __name__ == "__main__":
    unittest.main()
