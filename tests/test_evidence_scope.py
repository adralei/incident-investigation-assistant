
import unittest

from incident_assistant.evaluation.evidence_scope import (
    EvidenceScopeError,
    assess_record_scoped_diagnostics,
    require_structured_diagnostics_absent,
)


class TestEvidenceScope(unittest.TestCase):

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

    def assess(self, source_ids=None, **kwargs):
        if source_ids is None:
            source_ids = ["log-003", "log-004"]

        return assess_record_scoped_diagnostics(
            self.sources,
            source_ids,
            **kwargs,
        )

    def test_scoped_absence_supported(self):
        result = self.assess()

        self.assertEqual(result.records_checked, 2)
        self.assertEqual(
            result.scope,
            "provided_records",
        )
        self.assertTrue(
            result.structured_diagnostics_absent
        )

        require_structured_diagnostics_absent(result)

    def test_global_absence_not_inferred(self):
        with self.assertRaisesRegex(
            EvidenceScopeError,
            "Unsupported evidence scope",
        ):
            self.assess(scope="all_system_logs")

    def test_missing_source_rejected(self):
        with self.assertRaisesRegex(
            EvidenceScopeError,
            "Missing evidence source",
        ):
            self.assess(["log-999"])

    def test_empty_scope_rejected(self):
        with self.assertRaisesRegex(
            EvidenceScopeError,
            "Evidence scope cannot be empty",
        ):
            self.assess([])

    def test_duplicate_source_rejected(self):
        with self.assertRaisesRegex(
            EvidenceScopeError,
            "Invalid or duplicate source IDs",
        ):
            self.assess(["log-003", "log-003"])

    def test_present_diagnostics_reject_absence(self):
        self.sources["log-003"]["stack_trace"] = (
            "Traceback: database connection failed"
        )

        result = self.assess()

        self.assertFalse(
            result.structured_diagnostics_absent
        )

        with self.assertRaisesRegex(
            EvidenceScopeError,
            "diagnostic information",
        ):
            require_structured_diagnostics_absent(
                result
            )

    def test_incomplete_record_rejected(self):
        del self.sources["log-004"]["message"]

        with self.assertRaisesRegex(
            EvidenceScopeError,
            "Incomplete log record",
        ):
            self.assess()


if __name__ == "__main__":
    unittest.main()
