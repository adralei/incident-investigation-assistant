
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from incident_assistant.contracts.report_schema import (
    IncidentReport,
)
from incident_assistant.reports.report_store import (
    save_report,
)
from incident_assistant.evaluation.evidence_packet import (
    MissingEvidenceError,
)
from incident_assistant.evaluation.report_evidence_pipeline import (
    prepare_report_evidence,
)


class TestReportEvidencePipeline(unittest.TestCase):

    def setUp(self):
        self.sources = {
            "log-003": {
                "log_id": "log-003",
                "status_code": 500,
            },
            "dep-001": {
                "deployment_id": "dep-001",
                "version": "v1.5.1",
                "status": "succeeded",
            },
        }

    def make_report(self, source_id="log-003"):
        return IncidentReport.model_validate({
            "service": "checkout-api",
            "findings": [
                {
                    "description": "HTTP 500 observed",
                    "source_ids": [source_id],
                },
            ],
            "hypotheses": [],
            "missing_information": [],
            "recommended_checks": [],
        })

    def test_single_agent_pipeline(self):
        with TemporaryDirectory() as directory:
            output_dir = Path(directory)

            save_report(
                self.make_report(),
                "single_agent",
                output_dir,
            )

            with patch(
                "incident_assistant.evaluation.compare_reports.RESULTS_DIR",
                output_dir,
            ):
                packets = prepare_report_evidence(
                    "single_agent",
                    self.sources,
                )

            self.assertEqual(len(packets), 1)
            self.assertEqual(
                packets[0].evidence[0].record["status_code"],
                500,
            )

    def test_multi_agent_pipeline(self):
        with TemporaryDirectory() as directory:
            output_dir = Path(directory)

            save_report(
                self.make_report("dep-001"),
                "multi_agent",
                output_dir,
            )

            with patch(
                "incident_assistant.evaluation.compare_reports.RESULTS_DIR",
                output_dir,
            ):
                packets = prepare_report_evidence(
                    "multi_agent",
                    self.sources,
                )

            self.assertEqual(len(packets), 1)
            self.assertEqual(
                packets[0].evidence[0].source_id,
                "dep-001",
            )

    def test_missing_evidence_rejected(self):
        with TemporaryDirectory() as directory:
            output_dir = Path(directory)

            save_report(
                self.make_report("log-999"),
                "single_agent",
                output_dir,
            )

            with patch(
                "incident_assistant.evaluation.compare_reports.RESULTS_DIR",
                output_dir,
            ):
                with self.assertRaises(MissingEvidenceError):
                    prepare_report_evidence(
                        "single_agent",
                        self.sources,
                    )

    def test_unknown_architecture_rejected(self):
        with self.assertRaises(ValueError):
            prepare_report_evidence(
                "../invalid",
                self.sources,
            )


if __name__ == "__main__":
    unittest.main()
