
import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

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
from incident_assistant.evaluation.controlled_source_repair import (
    ControlledRepairError,
)
from incident_assistant.evaluation.role_aware_verification import (
    RoleAwareRepairFailure,
)
from incident_assistant.evaluation.role_aware_failure_diagnostics import (
    build_role_aware_failure_snapshot,
    save_role_aware_failure,
)
from incident_assistant.evaluation.run_role_aware_verification import (
    main,
)


CLI = (
    "incident_assistant.evaluation."
    "run_role_aware_verification"
)


class TestRoleAwareFailureDiagnostics(unittest.TestCase):
    """Tests saved diagnostics and CLI handling for unresolved repairs."""

    def setUp(self):
        self.parent = ExtractedClaim(
            claim_id="finding-002",
            claim=(
                "Two requests returned HTTP 500. "
                "Detailed error information is absent."
            ),
            source_ids=["log-003", "log-004"],
            claim_type="finding",
        )

        self.atom = AtomicClaim(
            atom_id="finding-002.a3",
            parent_claim_id="finding-002",
            claim="Detailed error information is absent.",
            source_ids=["log-003", "log-004"],
        )

        self.roles = AtomicClaimRoleBatch(
            roles=[
                AtomicClaimRole(
                    atom_id="finding-002.a3",
                    parent_claim_id="finding-002",
                    role="factual_claim",
                    explanation="Claim about evidence content.",
                )
            ]
        )

        self.initial = SimpleNamespace(
            claim_id="finding-002.a3",
            source_ids=["log-003", "log-004"],
            judgment=SimpleNamespace(
                label="insufficient_evidence",
                explanation="Evidence scope is not established.",
            ),
            input_tokens=120,
            output_tokens=40,
        )

        self.workflow = SimpleNamespace(
            unresolved_atom_ids=["finding-002.a3"],
            initial_results=[self.initial],
            repair_decisions=[
                SimpleNamespace(
                    atom_id="finding-002.a3",
                    status="no_match",
                    selected_source_id=None,
                    candidate_results=[],
                )
            ],
        )

        self.error = RoleAwareRepairFailure(
            parents=[self.parent],
            atoms=[self.atom],
            roles=self.roles,
            workflow=self.workflow,
        )

    def test_error_preserves_controlled_repair_contract(self):
        self.assertIsInstance(
            self.error,
            ControlledRepairError,
        )

        self.assertIn(
            "finding-002.a3",
            str(self.error),
        )

    def test_snapshot_contains_failure_context(self):
        snapshot = build_role_aware_failure_snapshot(
            self.error,
            "multi_agent",
        )

        self.assertEqual(
            snapshot["status"],
            "failed_unresolved_repair",
        )

        self.assertEqual(
            snapshot["unresolved_atom_ids"],
            ["finding-002.a3"],
        )

        atom = snapshot["atoms"][0]

        self.assertEqual(
            atom["claim"],
            self.atom.claim,
        )
        self.assertEqual(
            atom["parent_claim"],
            self.parent.claim,
        )
        self.assertEqual(
            atom["role"],
            "factual_claim",
        )
        self.assertTrue(atom["unresolved"])

        self.assertEqual(
            atom["initial_judgment"]["label"],
            "insufficient_evidence",
        )

        self.assertEqual(
            atom["repair_decision"]["status"],
            "no_match",
        )

    def test_failure_snapshot_saved_as_json(self):
        with tempfile.TemporaryDirectory() as directory:
            path = save_role_aware_failure(
                self.error,
                "multi_agent",
                Path(directory),
            )

            self.assertEqual(
                path.name,
                "multi_agent_role_aware_failure.json",
            )

            data = json.loads(
                path.read_text(encoding="utf-8")
            )

            self.assertEqual(
                data["unresolved_atom_ids"],
                ["finding-002.a3"],
            )

            self.assertEqual(
                data["atoms"][0]["initial_judgment"][
                    "input_tokens"
                ],
                120,
            )

    @patch(f"{CLI}.save_role_aware_evaluation")
    @patch(f"{CLI}.save_role_aware_failure")
    @patch(f"{CLI}.execute_role_aware_verification")
    @patch(f"{CLI}.OpenAI")
    def test_cli_saves_failure_without_success(
        self,
        mock_openai,
        mock_execute,
        mock_failure_save,
        mock_success_save,
    ):
        mock_execute.side_effect = self.error

        mock_failure_save.return_value = Path(
            "evals/diagnostics/"
            "multi_agent_role_aware_failure.json"
        )

        output = io.StringIO()

        with redirect_stdout(output):
            with self.assertRaises(
                RoleAwareRepairFailure
            ):
                main([
                    "--architecture",
                    "multi_agent",
                ])

        mock_failure_save.assert_called_once_with(
            self.error,
            "multi_agent",
        )

        mock_success_save.assert_not_called()

        self.assertIn(
            "Failure diagnostic saved:",
            output.getvalue(),
        )


if __name__ == "__main__":
    unittest.main()
