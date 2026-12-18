
import json
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock

from incident_assistant.evaluation.atomic_claims import AtomicClaim
from incident_assistant.evaluation.atomic_claim_roles import (
    AtomicClaimRole,
    AtomicClaimRoleBatch,
)
from incident_assistant.evaluation.claim_extractor import ExtractedClaim
from incident_assistant.evaluation.epistemic_claim_validator import (
    EpistemicJudgment,
    EpistemicJudgmentBatch,
    EpistemicValidationError,
    validate_epistemic_claims,
)


class TestEpistemicClaimValidator(unittest.TestCase):
    """Epistemik iddiaların bağlam, tutarlılık ve kesinlik doğrulama testleri."""

    def setUp(self):
        self.client = MagicMock()

        self.parent = ExtractedClaim(
            claim_id="finding-004",
            claim=(
                "Deployment succeeded at 09:05 UTC. "
                "Temporal order alone does not prove causality."
            ),
            source_ids=["dep-001"],
            claim_type="finding",
        )

        self.atoms = [
            AtomicClaim(
                atom_id="finding-004.a1",
                parent_claim_id="finding-004",
                claim="Deployment succeeded at 09:05 UTC.",
                source_ids=["dep-001"],
            ),
            AtomicClaim(
                atom_id="finding-004.a2",
                parent_claim_id="finding-004",
                claim="Temporal order alone does not prove causality.",
                source_ids=["dep-001"],
            ),
        ]

        self.roles = AtomicClaimRoleBatch(
            roles=[
                AtomicClaimRole(
                    atom_id="finding-004.a1",
                    parent_claim_id="finding-004",
                    role="factual_claim",
                    explanation="Operational event.",
                ),
                AtomicClaimRole(
                    atom_id="finding-004.a2",
                    parent_claim_id="finding-004",
                    role="epistemic_caveat",
                    explanation="Causal inference boundary.",
                ),
            ]
        )

        self.sources = {
            "dep-001": {
                "status": "succeeded",
                "timestamp": "2026-10-20T09:05:00Z",
                "version": "v1.5.1",
            }
        }

    def make_batch(
        self,
        status="valid",
        reasoning=True,
        context=True,
        certainty=True,
    ):
        return EpistemicJudgmentBatch(
            judgments=[
                EpistemicJudgment(
                    atom_id="finding-004.a2",
                    status=status,
                    reasoning_valid=reasoning,
                    context_consistent=context,
                    no_unwarranted_certainty=certainty,
                    explanation="Causal uncertainty is preserved.",
                )
            ]
        )

    def mock_response(self, batch, usage=None):
        self.client.responses.parse.return_value = (
            SimpleNamespace(
                output_parsed=batch,
                usage=usage,
            )
        )

    def run_validator(self):
        return validate_epistemic_claims(
            self.client,
            [self.parent],
            self.atoms,
            self.roles,
            self.sources,
        )

    def test_valid_epistemic_claim_accepted(self):
        self.mock_response(
            self.make_batch(),
            SimpleNamespace(
                input_tokens=240,
                output_tokens=60,
            ),
        )

        batch, input_tokens, output_tokens = self.run_validator()

        self.assertEqual(batch.judgments[0].status, "valid")
        self.assertEqual(input_tokens, 240)
        self.assertEqual(output_tokens, 60)

        kwargs = self.client.responses.parse.call_args.kwargs

        payload = json.loads(
            kwargs["input"][0]["content"]
        )

        self.assertEqual(len(payload["epistemic_claims"]), 1)
        self.assertEqual(
            payload["epistemic_claims"][0]["atom_id"],
            "finding-004.a2",
        )
        self.assertEqual(
            payload["epistemic_claims"][0]["source_records"][0]["source_id"],
            "dep-001",
        )

    def test_invalid_reasoning_rejected(self):
        self.mock_response(
            self.make_batch(
                status="invalid",
                reasoning=False,
            )
        )

        with self.assertRaisesRegex(
            EpistemicValidationError,
            "Epistemic validation failed",
        ):
            self.run_validator()

    def test_insufficient_context_rejected(self):
        self.mock_response(
            self.make_batch(
                status="insufficient_context",
                context=False,
            )
        )

        with self.assertRaisesRegex(
            EpistemicValidationError,
            "insufficient_context",
        ):
            self.run_validator()

    def test_false_check_cannot_be_valid(self):
        self.mock_response(
            self.make_batch(
                status="valid",
                certainty=False,
            )
        )

        with self.assertRaisesRegex(
            EpistemicValidationError,
            "Inconsistent epistemic verdict",
        ):
            self.run_validator()

    def test_missing_judgment_rejected(self):
        self.mock_response(
            EpistemicJudgmentBatch(judgments=[])
        )

        with self.assertRaisesRegex(
            EpistemicValidationError,
            "coverage mismatch",
        ):
            self.run_validator()

    def test_missing_source_prevents_api_call(self):
        self.sources = {}

        with self.assertRaisesRegex(
            EpistemicValidationError,
            "Missing epistemic evidence",
        ):
            self.run_validator()

        self.client.responses.parse.assert_not_called()

    def test_no_epistemic_atoms_skips_api(self):
        self.roles.roles[1].role = "factual_claim"

        batch, input_tokens, output_tokens = self.run_validator()

        self.assertEqual(batch.judgments, [])
        self.assertEqual(input_tokens, 0)
        self.assertEqual(output_tokens, 0)

        self.client.responses.parse.assert_not_called()

    def test_missing_model_output_rejected(self):
        self.mock_response(None)

        with self.assertRaisesRegex(
            RuntimeError,
            "did not return epistemic judgments",
        ):
            self.run_validator()

    def test_api_error_propagates(self):
        self.client.responses.parse.side_effect = (
            RuntimeError("API unavailable")
        )

        with self.assertRaisesRegex(
            RuntimeError,
            "API unavailable",
        ):
            self.run_validator()


if __name__ == "__main__":
    unittest.main()
