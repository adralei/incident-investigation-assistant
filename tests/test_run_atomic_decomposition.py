
import unittest
from unittest.mock import patch

from incident_assistant.evaluation.claim_extractor import (
    ExtractedClaim,
)
from incident_assistant.evaluation.atomic_claims import (
    AtomicClaim,
)
from incident_assistant.evaluation.run_atomic_decomposition import (
    main,
    run_decomposition,
)


class TestRunAtomicDecomposition(unittest.TestCase):

    def setUp(self):
        self.parent = ExtractedClaim(
            claim_id="finding-001",
            claim="Two requests failed.",
            source_ids=["log-003", "log-004"],
            claim_type="finding",
        )

        self.atoms = [
            AtomicClaim(
                atom_id="finding-001.a1",
                parent_claim_id="finding-001",
                claim="GET /orders failed.",
                source_ids=["log-003"],
            ),
            AtomicClaim(
                atom_id="finding-001.a2",
                parent_claim_id="finding-001",
                claim="POST /checkout failed.",
                source_ids=["log-004"],
            ),
        ]

    @patch(
        "incident_assistant.evaluation."
        "run_atomic_decomposition.generate_atomic_claims"
    )
    @patch(
        "incident_assistant.evaluation."
        "run_atomic_decomposition.extract_saved_claims"
    )
    def test_single_agent_decomposition(
        self,
        mock_extract,
        mock_generate,
    ):
        mock_extract.return_value = [self.parent]

        mock_generate.return_value = (
            self.atoms,
            250,
            80,
        )

        result = run_decomposition(
            object(),
            "single_agent",
        )

        parents, atoms, input_tokens, output_tokens = result

        self.assertEqual(len(parents), 1)
        self.assertEqual(len(atoms), 2)
        self.assertEqual(input_tokens, 250)
        self.assertEqual(output_tokens, 80)

        mock_extract.assert_called_once_with("single_agent")
        mock_generate.assert_called_once()

    @patch(
        "incident_assistant.evaluation."
        "run_atomic_decomposition.generate_atomic_claims"
    )
    @patch(
        "incident_assistant.evaluation."
        "run_atomic_decomposition.extract_saved_claims"
    )
    def test_multi_agent_supported(
        self,
        mock_extract,
        mock_generate,
    ):
        mock_extract.return_value = [self.parent]
        mock_generate.return_value = (
            self.atoms,
            100,
            50,
        )

        result = run_decomposition(
            object(),
            "multi_agent",
        )

        self.assertEqual(len(result[1]), 2)
        mock_extract.assert_called_once_with("multi_agent")

    def test_unknown_architecture_rejected(self):
        with self.assertRaisesRegex(
            ValueError,
            "Unknown architecture",
        ):
            run_decomposition(
                object(),
                "../invalid",
            )

    @patch(
        "incident_assistant.evaluation."
        "run_atomic_decomposition.generate_atomic_claims"
    )
    @patch(
        "incident_assistant.evaluation."
        "run_atomic_decomposition.extract_saved_claims"
    )
    def test_missing_report_prevents_api_call(
        self,
        mock_extract,
        mock_generate,
    ):
        mock_extract.side_effect = FileNotFoundError(
            "Report missing"
        )

        with self.assertRaises(FileNotFoundError):
            run_decomposition(
                object(),
                "single_agent",
            )

        mock_generate.assert_not_called()

    @patch(
        "incident_assistant.evaluation."
        "run_atomic_decomposition.generate_atomic_claims"
    )
    @patch(
        "incident_assistant.evaluation."
        "run_atomic_decomposition.extract_saved_claims"
    )
    def test_api_error_propagates(
        self,
        mock_extract,
        mock_generate,
    ):
        mock_extract.return_value = [self.parent]
        mock_generate.side_effect = RuntimeError(
            "API unavailable"
        )

        with self.assertRaisesRegex(
            RuntimeError,
            "API unavailable",
        ):
            run_decomposition(
                object(),
                "single_agent",
            )

    def test_invalid_cli_argument_rejected(self):
        with self.assertRaises(SystemExit) as context:
            main(["--architecture", "invalid"])

        self.assertEqual(context.exception.code, 2)


if __name__ == "__main__":
    unittest.main()
