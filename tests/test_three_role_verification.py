
import unittest
from unittest.mock import Mock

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
from incident_assistant.evaluation.absence_verification_branch import (
    AbsenceVerificationBranchError,
)
from incident_assistant.evaluation.absence_scope_binding import (
    AbsenceScopeBindingError,
)
from incident_assistant.evaluation.three_role_verification import (
    ThreeRoleVerificationError,
    run_three_role_verification,
)


class TestThreeRoleVerification(unittest.TestCase):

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
                + " Zaman sıralaması nedenselliği "
                "kanıtlamaz."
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

        self.epistemic = AtomicClaim(
            atom_id="finding-002.a2",
            parent_claim_id="finding-002",
            claim="Zaman sıralaması nedenselliği kanıtlamaz.",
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
                    explanation="Operational event.",
                ),
                AtomicClaimRole(
                    atom_id="finding-002.a2",
                    parent_claim_id="finding-002",
                    role="epistemic_caveat",
                    explanation="Causal limitation.",
                ),
                AtomicClaimRole(
                    atom_id="finding-002.a3",
                    parent_claim_id="finding-002",
                    role="evidence_absence_claim",
                    explanation="Scoped absence.",
                ),
            ]
        )

        self.claim = EvidenceAbsenceClaim(
            atom_id="finding-002.a3",
            parent_claim_id="finding-002",
            claim=self.absence_text,
            evidence_scope="provided_records",
            absence_target="structured_diagnostics",
            source_ids=["log-003", "log-004"],
            scope_explanation="Explicit log scope.",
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

        self.factual_verifier = Mock(
            return_value={"finding-002.a1": "supported"}
        )
        self.epistemic_verifier = Mock(
            return_value={"finding-002.a2": "valid"}
        )

    def run_pipeline(
        self,
        *,
        atoms=None,
        roles=None,
        claims=None,
        quotes=None,
    ):
        return run_three_role_verification(
            parents=[self.parent],
            atoms=self.atoms if atoms is None else atoms,
            roles=self.roles if roles is None else roles,
            sources=self.sources,
            factual_verifier=self.factual_verifier,
            epistemic_verifier=self.epistemic_verifier,
            absence_claims=(
                {"finding-002.a3": self.claim}
                if claims is None
                else claims
            ),
            scope_quotes=(
                {"finding-002.a3": self.quote}
                if quotes is None
                else quotes
            ),
        )

    def test_three_roles_verified(self):
        result = self.run_pipeline()

        self.assertEqual(
            result.status,
            "three_role_verified",
        )
        self.assertEqual(result.total_verified, 3)
        self.assertEqual(result.factual_count, 1)
        self.assertEqual(result.epistemic_count, 1)
        self.assertEqual(result.absence_count, 1)

        self.assertEqual(
            result.atom_statuses,
            (
                ("finding-002.a1", "supported"),
                ("finding-002.a2", "valid"),
                (
                    "finding-002.a3",
                    "scoped_absence_verified",
                ),
            ),
        )

    def test_factual_failure_rejected(self):
        self.factual_verifier.return_value = {
            "finding-002.a1": "insufficient_evidence"
        }

        with self.assertRaisesRegex(
            ThreeRoleVerificationError,
            "factual verification failed",
        ):
            self.run_pipeline()

    def test_epistemic_failure_rejected(self):
        self.epistemic_verifier.return_value = {
            "finding-002.a2": "invalid"
        }

        with self.assertRaisesRegex(
            ThreeRoleVerificationError,
            "epistemic verification failed",
        ):
            self.run_pipeline()

    def test_missing_factual_result_rejected(self):
        self.factual_verifier.return_value = {}

        with self.assertRaisesRegex(
            ThreeRoleVerificationError,
            "factual verification coverage mismatch",
        ):
            self.run_pipeline()

    def test_extra_epistemic_result_rejected(self):
        self.epistemic_verifier.return_value = {
            "finding-002.a2": "valid",
            "finding-999.a1": "valid",
        }

        with self.assertRaisesRegex(
            ThreeRoleVerificationError,
            "epistemic verification coverage mismatch",
        ):
            self.run_pipeline()

    def test_missing_absence_claim_rejected(self):
        with self.assertRaises(
            AbsenceVerificationBranchError
        ):
            self.run_pipeline(claims={})

    def test_ambiguous_absence_rejected(self):
        self.absence.claim = (
            "Kayıtlarda hata ayrıntısı bulunmuyor."
        )
        self.claim.claim = self.absence.claim

        with self.assertRaises(
            AbsenceScopeBindingError
        ):
            self.run_pipeline(
                quotes={
                    "finding-002.a3":
                    self.absence.claim,
                }
            )

    def test_only_factual_skips_unused_branches(self):
        roles = AtomicClaimRoleBatch(
            roles=[self.roles.roles[0]]
        )

        result = self.run_pipeline(
            atoms=[self.factual],
            roles=roles,
            claims={},
            quotes={},
        )

        self.assertEqual(result.total_verified, 1)
        self.assertEqual(result.factual_count, 1)
        self.assertEqual(result.epistemic_count, 0)
        self.assertEqual(result.absence_count, 0)

        self.epistemic_verifier.assert_not_called()


if __name__ == "__main__":
    unittest.main()
