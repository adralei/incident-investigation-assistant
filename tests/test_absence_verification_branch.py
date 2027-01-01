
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
from incident_assistant.evaluation.absence_verification_branch import (
    AbsenceVerificationBranchError,
    verify_absence_branch,
)


class TestAbsenceVerificationBranch(unittest.TestCase):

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
            claim=self.absence_text,
            source_ids=["log-003", "log-004"],
            claim_type="finding",
        )

        self.factual_atom = AtomicClaim(
            atom_id="finding-002.a1",
            parent_claim_id="finding-002",
            claim=(
                "09:07 UTC'de GET /orders "
                "HTTP 500 döndürdü."
            ),
            source_ids=["log-003"],
        )

        self.absence_atom = AtomicClaim(
            atom_id="finding-002.a2",
            parent_claim_id="finding-002",
            claim=self.absence_text,
            source_ids=["log-003", "log-004"],
        )

        self.atoms = [
            self.factual_atom,
            self.absence_atom,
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
                    role="evidence_absence_claim",
                    explanation="Absence in scoped logs.",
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
            atom_id="finding-002.a2",
            parent_claim_id="finding-002",
            claim=self.absence_text,
            evidence_scope="provided_records",
            absence_target="structured_diagnostics",
            source_ids=["log-003", "log-004"],
            scope_explanation="Limited to identified logs.",
        )

    def run_branch(
        self,
        *,
        atoms=None,
        roles=None,
        claims=None,
        quotes=None,
    ):
        return verify_absence_branch(
            parents=[self.parent],
            atoms=self.atoms if atoms is None else atoms,
            roles=self.roles if roles is None else roles,
            sources=self.sources,
            absence_claims=(
                {"finding-002.a2": self.claim}
                if claims is None
                else claims
            ),
            scope_quotes=(
                {"finding-002.a2": self.quote}
                if quotes is None
                else quotes
            ),
        )

    def test_mixed_batch_verifies_absence_only(self):
        result = self.run_branch()

        self.assertEqual(result.verified_count, 1)
        self.assertEqual(
            result.verified_atom_ids,
            ("finding-002.a2",),
        )
        self.assertEqual(
            result.results[0].verification.status,
            "scoped_absence_verified",
        )

    def test_missing_absence_claim_rejected(self):
        with self.assertRaisesRegex(
            AbsenceVerificationBranchError,
            "Absence claim coverage mismatch",
        ):
            self.run_branch(claims={})

    def test_extra_absence_claim_rejected(self):
        with self.assertRaisesRegex(
            AbsenceVerificationBranchError,
            "Absence claim coverage mismatch",
        ):
            self.run_branch(
                claims={
                    "finding-002.a2": self.claim,
                    "finding-999.a1": self.claim,
                }
            )

    def test_missing_scope_quote_rejected(self):
        with self.assertRaisesRegex(
            AbsenceVerificationBranchError,
            "scope quote coverage mismatch",
        ):
            self.run_branch(quotes={})

    def test_ambiguous_scope_fails_closed(self):
        self.absence_atom.claim = (
            "Kayıtlarda hata ayrıntısı bulunmuyor."
        )

        self.claim.claim = self.absence_atom.claim

        with self.assertRaises(
            AbsenceScopeBindingError
        ):
            self.run_branch(
                quotes={
                    "finding-002.a2":
                    self.absence_atom.claim,
                }
            )

    def test_no_absence_atoms_returns_empty(self):
        roles = AtomicClaimRoleBatch(
            roles=[
                AtomicClaimRole(
                    atom_id="finding-002.a1",
                    parent_claim_id="finding-002",
                    role="factual_claim",
                    explanation="Operational event.",
                )
            ]
        )

        result = self.run_branch(
            atoms=[self.factual_atom],
            roles=roles,
            claims={},
            quotes={},
        )

        self.assertEqual(result.verified_count, 0)
        self.assertEqual(result.results, ())
        self.assertEqual(result.verified_atom_ids, ())


if __name__ == "__main__":
    unittest.main()
