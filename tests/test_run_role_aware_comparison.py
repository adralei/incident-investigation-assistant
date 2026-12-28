
import io
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from incident_assistant.evaluation.run_role_aware_comparison import (
    format_repair_rate,
    format_token_change,
    main,
    print_role_aware_comparison,
)


MODULE = (
    "incident_assistant.evaluation."
    "run_role_aware_comparison"
)


class TestRunRoleAwareComparison(unittest.TestCase):

    def make_snapshot(
        self,
        architecture,
        total_tokens,
        factual_count,
        epistemic_count,
    ):
        return SimpleNamespace(
            architecture=architecture,
            status="role_aware_verified",
            model="gpt-6-luna",
            schema_version=1,
            original_findings=4,
            atomic_claims=(
                factual_count + epistemic_count
            ),
            factual_count=factual_count,
            epistemic_count=epistemic_count,
            repaired_atoms=0,
            decomposition_tokens=100,
            classification_tokens=100,
            factual_verification_tokens=(
                total_tokens - 400
            ),
            epistemic_tokens=100,
            semantic_tokens=100,
            total_tokens=total_tokens,
        )

    def make_comparison(self):
        single = self.make_snapshot(
            "single_agent",
            total_tokens=1200,
            factual_count=6,
            epistemic_count=2,
        )

        multi = self.make_snapshot(
            "multi_agent",
            total_tokens=1000,
            factual_count=8,
            epistemic_count=2,
        )

        return SimpleNamespace(
            single=single,
            multi=multi,
            atomic_claim_delta=2,
            factual_delta=2,
            epistemic_delta=0,
            repair_delta=0,
            token_delta=-200,
            token_change_percent=-(200 / 1200 * 100),
            single_tokens_per_atom=150.0,
            multi_tokens_per_atom=100.0,
            single_repair_rate=0.0,
            multi_repair_rate=0.0,
        )

    def test_repair_rate_formatting(self):
        self.assertEqual(
            format_repair_rate(0.25),
            "25.0%",
        )
        self.assertEqual(
            format_repair_rate(None),
            "N/A",
        )

    def test_token_change_formatting(self):
        self.assertEqual(
            format_token_change(-12.5),
            "-12.5%",
        )
        self.assertEqual(
            format_token_change(10.0),
            "+10.0%",
        )
        self.assertEqual(
            format_token_change(None),
            "N/A",
        )

    def test_report_contains_comparison(self):
        output = io.StringIO()

        with redirect_stdout(output):
            print_role_aware_comparison(
                self.make_comparison()
            )

        report = output.getvalue()

        self.assertIn(
            "ROLE-AWARE BENCHMARK",
            report,
        )
        self.assertIn(
            "Atomic claims",
            report,
        )
        self.assertIn(
            "Total",
            report,
        )
        self.assertIn(
            "Token delta (Multi - Single): -200",
            report,
        )
        self.assertIn(
            "Lower-token architecture in this run: Multi-Agent",
            report,
        )

    @patch(f"{MODULE}.load_role_aware_comparison")
    def test_successful_cli_execution(self, mock_load):
        mock_load.return_value = self.make_comparison()

        output = io.StringIO()

        with redirect_stdout(output):
            exit_code = main([
                "--output-dir",
                "evals/results",
            ])

        self.assertEqual(exit_code, 0)

        mock_load.assert_called_once_with(
            Path("evals/results")
        )

        self.assertIn(
            "ROLE-AWARE BENCHMARK",
            output.getvalue(),
        )

    @patch(f"{MODULE}.load_role_aware_comparison")
    def test_missing_snapshot_returns_error(self, mock_load):
        mock_load.side_effect = FileNotFoundError(
            2,
            "No such file",
            "single_agent_role_aware_evaluation.json",
        )

        output = io.StringIO()

        with redirect_stdout(output):
            exit_code = main([])

        self.assertEqual(exit_code, 1)

        self.assertIn(
            "Missing Role-Aware evaluation snapshot",
            output.getvalue(),
        )

    @patch(f"{MODULE}.load_role_aware_comparison")
    def test_invalid_comparison_returns_error(self, mock_load):
        mock_load.side_effect = ValueError(
            "Parent finding coverage mismatch"
        )

        output = io.StringIO()

        with redirect_stdout(output):
            exit_code = main([])

        self.assertEqual(exit_code, 1)

        self.assertIn(
            "Parent finding coverage mismatch",
            output.getvalue(),
        )


if __name__ == "__main__":
    unittest.main()
