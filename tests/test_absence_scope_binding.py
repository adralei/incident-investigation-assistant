
import unittest

from incident_assistant.evaluation.atomic_claims import (
    AtomicClaim,
)
from incident_assistant.evaluation.claim_extractor import (
    ExtractedClaim,
)
from incident_assistant.evaluation.evidence_absence_claims import (
    EvidenceAbsenceClaim,
    EvidenceAbsenceClaimError,
)
from incident_assistant.evaluation.absence_scope_binding import (
    AbsenceScopeBindingError,
    bind_and_verify_absence_claim,
)
from incident_assistant.evaluation.absence_scope_binding import (
    _normalize_for_matching,
)


class TestAbsenceScopeBinding(unittest.TestCase):

    def setUp(self):
        self.scope_quote = (
            "İncelenen log-003 ve log-004 kayıtlarında"
        )

        self.claim_text = (
            self.scope_quote
            + " yapılandırılmış hata diagnostik "
            "bilgisi bulunmuyor."
        )

        self.parent = ExtractedClaim(
            claim_id="finding-002",
            claim=self.claim_text,
            source_ids=["log-003", "log-004"],
            claim_type="finding",
        )

        self.atom = AtomicClaim(
            atom_id="finding-002.a3",
            parent_claim_id="finding-002",
            claim=self.claim_text,
            source_ids=["log-003", "log-004"],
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

    def make_claim(
        self,
        *,
        scope="provided_records",
        text=None,
        source_ids=None,
    ):
        return EvidenceAbsenceClaim(
            atom_id=self.atom.atom_id,
            parent_claim_id=self.parent.claim_id,
            claim=(
                self.atom.claim
                if text is None
                else text
            ),
            evidence_scope=scope,
            absence_target="structured_diagnostics",
            source_ids=(
                list(self.atom.source_ids)
                if source_ids is None
                else source_ids
            ),
            scope_explanation="Explicit records.",
        )

    def verify(self, claim=None, quote=None):
        return bind_and_verify_absence_claim(
            self.atom,
            self.parent,
            claim if claim is not None else self.make_claim(),
            self.sources,
            scope_quote=(
                self.scope_quote
                if quote is None
                else quote
            ),
        )

    def test_explicit_scoped_claim_verified(self):
        result = self.verify()

        self.assertEqual(
            result.verification.status,
            "scoped_absence_verified",
        )
        self.assertEqual(
            result.verification.records_checked,
            2,
        )
        self.assertEqual(
            result.source_ids,
            ("log-003", "log-004"),
        )

    def test_ambiguous_natural_language_rejected(self):
        ambiguous = (
            "Kayıtlarda hata ayrıntısı bulunmuyor."
        )

        self.atom.claim = ambiguous

        claim = self.make_claim(text=ambiguous)

        with self.assertRaises(
            AbsenceScopeBindingError
        ):
            self.verify(
                claim,
                quote=ambiguous,
            )

    def test_global_scope_rejected(self):
        claim = self.make_claim(scope="global")

        with self.assertRaisesRegex(
            AbsenceScopeBindingError,
            "Global or ambiguous",
        ):
            self.verify(claim)

    
    def test_missing_source_id_in_text_rejected(self):
        incomplete_quote = "İncelenen log-003"

        with self.assertRaisesRegex(
            AbsenceScopeBindingError,
            "Source ID not explicit",
        ):
            self.verify(
                quote=incomplete_quote,
            )


    def test_claim_identity_mismatch_rejected(self):
        claim = self.make_claim(
            text="Different absence statement."
        )

        with self.assertRaisesRegex(
            AbsenceScopeBindingError,
            "identity mismatch",
        ):
            self.verify(claim)

    def test_structured_diagnostics_present_rejected(self):
        self.sources["log-004"][
            "exception_type"
        ] = "DatabaseTimeout"

        with self.assertRaises(
            EvidenceAbsenceClaimError
        ):
            self.verify()

    def test_global_language_inside_claim_rejected(self):
        global_text = (
            self.claim_text
            + " Ayrıca tüm sistem genelinde "
            "hiçbir hata ayrıntısı yok."
        )

        self.atom.claim = global_text

        claim = self.make_claim(text=global_text)

        with self.assertRaisesRegex(
            AbsenceScopeBindingError,
            "Global absence language",
        ):
            self.verify(claim)

    
    def test_turkish_uppercase_i_normalization(self):
        self.assertEqual(
            _normalize_for_matching("İncelenen"),
            "incelenen",
        )

        self.assertEqual(
            _normalize_for_matching("İNCElenen"),
            "incelenen",
        )



if __name__ == "__main__":
    unittest.main()
