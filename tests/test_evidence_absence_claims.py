
import unittest

from pydantic import ValidationError

from incident_assistant.evaluation.evidence_absence_claims import (
    EvidenceAbsenceClaim,
    EvidenceAbsenceClaimError,
    verify_evidence_absence_claim,
)


class TestEvidenceAbsenceClaims(unittest.TestCase):

    def setUp(self):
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

        self.parent_sources = [
            "log-003",
            "log-004",
        ]

    def make_claim(
        self,
        scope="provided_records",
        source_ids=None,
    ):
        if source_ids is None:
            source_ids = [
                "log-003",
                "log-004",
            ]

        return EvidenceAbsenceClaim(
            atom_id="finding-002.a3",
            parent_claim_id="finding-002",
            claim=(
                "The provided records do not contain "
                "structured diagnostic details."
            ),
            evidence_scope=scope,
            absence_target="structured_diagnostics",
            source_ids=source_ids,
            scope_explanation=(
                "The claim is limited to the provided logs."
            ),
        )

    def verify(self, claim):
        return verify_evidence_absence_claim(
            claim,
            parent_source_ids=self.parent_sources,
            sources=self.sources,
        )

    def test_valid_scoped_absence(self):
        result = self.verify(
            self.make_claim()
        )

        self.assertEqual(
            result.status,
            "scoped_absence_verified",
        )
        self.assertEqual(
            result.scope,
            "provided_records",
        )
        self.assertEqual(
            result.records_checked,
            2,
        )
        self.assertTrue(
            result.structured_diagnostics_absent
        )

    def test_global_absence_rejected(self):
        with self.assertRaisesRegex(
            EvidenceAbsenceClaimError,
            "not verifiable",
        ):
            self.verify(
                self.make_claim(scope="global")
            )

    def test_ambiguous_scope_rejected(self):
        with self.assertRaisesRegex(
            EvidenceAbsenceClaimError,
            "not verifiable",
        ):
            self.verify(
                self.make_claim(scope="ambiguous")
            )

    def test_outside_parent_source_rejected(self):
        self.sources["log-999"] = {
            "timestamp": "2026-10-20T09:09:00Z",
            "status_code": 500,
            "message": "Another request failed",
        }

        with self.assertRaisesRegex(
            EvidenceAbsenceClaimError,
            "outside parent scope",
        ):
            self.verify(
                self.make_claim(
                    source_ids=[
                        "log-003",
                        "log-999",
                    ]
                )
            )

    def test_diagnostic_details_present_rejected(self):
        self.sources["log-004"][
            "exception_type"
        ] = "DatabaseTimeout"

        with self.assertRaisesRegex(
            EvidenceAbsenceClaimError,
            "verification failed",
        ):
            self.verify(
                self.make_claim()
            )

    def test_missing_source_rejected(self):
        del self.sources["log-004"]

        with self.assertRaisesRegex(
            EvidenceAbsenceClaimError,
            "Missing evidence source",
        ):
            self.verify(
                self.make_claim()
            )

    def test_invalid_absence_target_rejected(self):
        with self.assertRaises(
            ValidationError
        ):
            EvidenceAbsenceClaim(
                atom_id="finding-002.a3",
                parent_claim_id="finding-002",
                claim="No errors exist anywhere.",
                evidence_scope="provided_records",
                absence_target="all_system_errors",
                source_ids=["log-003"],
                scope_explanation="Invalid target.",
            )

    def test_empty_sources_rejected(self):
        with self.assertRaises(
            ValidationError
        ):
            self.make_claim(source_ids=[])


if __name__ == "__main__":
    unittest.main()
