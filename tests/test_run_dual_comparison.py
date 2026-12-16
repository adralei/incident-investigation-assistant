
import io
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from incident_assistant.evaluation.run_dual_comparison import (
    format_rate,
    format_delta,
    load_comparison,
    print_comparison,
    main,
)


class TestRunDualComparison(unittest.TestCase):
    """Dual evaluation karşılaştırma komutunun çıktı ve hata testleri."""

    def make_metrics(self, architecture, failure_rate, repair_rate):
        return SimpleNamespace(
            architecture=architecture,
            original_findings=4,
            atomic_claims=8,
            initially_failed=2,
            repaired_atoms=2,
            semantic_passed=4,
            initial_failure_rate=failure_rate,
            repair_rate=repair_rate,
            decomposition_tokens=500,
            evidence_tokens=900,
            semantic_tokens=300,
            total_tokens=1700,
        )

    def make_comparison(self):
        return SimpleNamespace(
            single=self.make_metrics(
                "single_agent", 0.25, 1.0
            ),
            multi=self.make_metrics(
                "multi_agent", 0.125, 0.5
            ),
            atomic_claim_delta=0,
            initial_failure_rate_delta=-0.125,
            repair_rate_delta=-0.5,
            total_token_delta=0,
        )

    def test_undefined_repair_rate(self):
        self.assertEqual(format_rate(None), "N/A")
        self.assertEqual(format_delta(None), "N/A")

    def test_percentage_point_formatting(self):
        self.assertEqual(
            format_delta(-0.125),
            "-12.50 pp",
        )
        self.assertEqual(
            format_rate(0.25),
            "25.00%",
        )

    @patch(
        "incident_assistant.evaluation."
        "run_dual_comparison.load_dual_evaluation"
    )
    @patch(
        "incident_assistant.evaluation."
        "run_dual_comparison.compare_dual_evaluations"
    )
    def test_loads_both_architectures(
        self, mock_compare, mock_load
    ):
        mock_load.side_effect = [
            "single snapshot",
            "multi snapshot",
        ]
        mock_compare.return_value = "comparison"

        result = load_comparison(Path("evals/results"))

        self.assertEqual(result, "comparison")
        self.assertEqual(mock_load.call_count, 2)

        self.assertEqual(
            mock_load.call_args_list[0].args[0],
            "single_agent",
        )
        self.assertEqual(
            mock_load.call_args_list[1].args[0],
            "multi_agent",
        )

    def test_report_output(self):
        output = io.StringIO()

        with redirect_stdout(output):
            print_comparison(self.make_comparison())

        text = output.getvalue()

        self.assertIn(
            "DUAL VERIFICATION BENCHMARK",
            text,
        )
        self.assertIn("Initial failure rate", text)
        self.assertIn("-12.50 pp", text)
        self.assertIn("Total token delta", text)
        self.assertIn("One run per architecture", text)

    @patch(
        "incident_assistant.evaluation."
        "run_dual_comparison.load_comparison"
    )
    def test_missing_file_returns_error_code(self, mock_load):
        mock_load.side_effect = FileNotFoundError(
            2,
            "No such file or directory",
            "multi_agent_dual_evaluation.json",
        )

        output = io.StringIO()

        with redirect_stdout(output):
            exit_code = main([])

        self.assertEqual(exit_code, 1)
        self.assertIn(
            "Evaluation file not found",
            output.getvalue(),
        )


if __name__ == "__main__":
    unittest.main()
