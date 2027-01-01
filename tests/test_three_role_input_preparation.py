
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
from incident_assistant.evaluation.absence_scope_binding import (
    AbsenceScopeBindingError,
)
from incident_assistant.evaluation.evidence_absence_claims import (
    EvidenceAbsenceClaimError,
)
from incident_assistant.evaluation.three_role_input_preparation import (
    ThreeRoleInputPreparationError,
    prepare_three_role_inputs,
)


class TestThreeRoleInputPreparation(unittest.TestCase):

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

        self.atom = AtomicClaim(
            atom_id="finding-002.a1",
            parent_claim_id="finding-002",
            claim=self.absence_text,
            source_ids=["log-003", "log-004"],
        )

        self.roles = AtomicClaimRoleBatch(
            roles=[
                AtomicClaimRole(
                    atom_id="finding-002.a1",
                    parent_claim_id="finding-002",
                    role="evidence_absence_claim",
                    explanation="Absence in selected records.",
                )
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

    def prepare(self):
        return prepare_three_role_inputs(
            parents=[self.parent],
            atoms=[self.atom],
            roles=self.roles,
            sources=self.sources,
        )

    def test_explicit_scope_prepared(self):
        result = self.prepare()

        self.assertEqual(
            result.scope_quotes[self.atom.atom_id],
            self.quote,
        )
        self.assertEqual(
            result.absence_claims[
                self.atom.atom_id
            ].source_ids,
            ["log-003", "log-004"],
        )
        self.assertEqual(
            result.preflight.absence_result.verified_count,
            1,
        )

    def test_original_claim_not_modified(self):
        original_text = self.atom.claim
        original_sources = list(self.atom.source_ids)

        self.prepare()

        self.assertEqual(
            self.atom.claim,
            original_text,
        )
        self.assertEqual(
            self.atom.source_ids,
            original_sources,
        )

    def test_ambiguous_scope_rejected(self):
        self.atom.claim = (
            "Kayıtlarda hata ayrıntısı bulunmuyor."
        )

        with self.assertRaisesRegex(
            ThreeRoleInputPreparationError,
            "Explicit record scope not extractable",
        ):
            self.prepare()

    def test_source_id_missing_from_claim_rejected(self):
        self.atom.claim = (
            "İncelenen log-003 kayıtlarında "
            "yapılandırılmış hata diagnostik "
            "bilgisi bulunmuyor."
        )

        with self.assertRaisesRegex(
            AbsenceScopeBindingError,
            "Source ID not explicit",
        ):
            self.prepare()

    def test_global_absence_language_rejected(self):
        self.atom.claim = (
            self.absence_text
            + " Ayrıca tüm sistem genelinde "
            "hata ayrıntısı yok."
        )

        with self.assertRaisesRegex(
            AbsenceScopeBindingError,
            "Global absence language",
        ):
            self.prepare()

    def test_present_diagnostics_rejected(self):
        self.sources["log-004"][
            "exception_type"
        ] = "DatabaseTimeout"

        with self.assertRaises(
            EvidenceAbsenceClaimError
        ):
            self.prepare()

    def test_factual_only_requires_no_absence_contract(self):
        self.atom.claim = (
            "09:07 UTC'de HTTP 500 kaydı bulunuyor."
        )

        self.roles.roles[0].role = "factual_claim"

        result = self.prepare()

        self.assertEqual(
            result.absence_claims,
            {},
        )
        self.assertEqual(
            result.scope_quotes,
            {},
        )
        self.assertEqual(
            result.preflight.absence_result.verified_count,
            0,
        )
        self.assertTrue(
            result.preflight.requires_factual_verification
        )


if __name__ == "__main__":
    unittest.main()
