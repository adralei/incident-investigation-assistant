
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from incident_assistant.evaluation.atomic_claims import AtomicClaim
from incident_assistant.evaluation.claim_extractor import ExtractedClaim
from incident_assistant.evaluation.evaluate_claims import ClaimJudgment
from incident_assistant.evaluation.report_claim_judge import (
    ReportClaimResult,
)
from incident_assistant.evaluation.semantic_preservation import (
    SemanticPreservationJudgment,
)
from incident_assistant.evaluation.dual_evaluation_store import (
    build_dual_evaluation_snapshot,
    load_dual_evaluation,
    save_dual_evaluation,
)


class TestDualEvaluationStore(unittest.TestCase):
    """Dual evaluation snapshot oluşturma, kaydetme ve yükleme testleri."""

    def make_result(self):
        parent = ExtractedClaim(
            claim_id="finding-001",
            claim="GET /orders returned HTTP 500.",
            source_ids=["log-002", "log-003"],
            claim_type="finding",
        )

        original = AtomicClaim(
            atom_id="finding-001.a1",
            parent_claim_id="finding-001",
            claim="GET /orders returned HTTP 500.",
            source_ids=["log-002"],
        )

        corrected = original.model_copy(
            update={"source_ids": ["log-003"]}
        )

        judgment = ReportClaimResult(
            claim_id=corrected.atom_id,
            claim=corrected.claim,
            source_ids=["log-003"],
            judgment=ClaimJudgment(
                label="supported",
                explanation="Evidence matches.",
            ),
            input_tokens=100,
            output_tokens=20,
        )

        semantic = SemanticPreservationJudgment(
            parent_claim_id="finding-001",
            verdict="preserved",
            no_hallucination=True,
            no_omission=True,
            no_meaning_drift=True,
            explanation="Meaning preserved.",
        )

        atomic = SimpleNamespace(
            architecture="single_agent",
            parents=[parent],
            original_atoms=[original],
            corrected_atoms=[corrected],
            workflow=SimpleNamespace(
                failed_atom_ids=["finding-001.a1"]
            ),
            repair_result=SimpleNamespace(
                final_results=[judgment],
                applied_sources={
                    "finding-001.a1": "log-003"
                },
            ),
            repaired_count=1,
            decomposition_input_tokens=200,
            decomposition_output_tokens=50,
            total_judge_tokens=120,
        )

        return SimpleNamespace(
            atomic_result=atomic,
            semantic_batch=SimpleNamespace(
                judgments=[semantic]
            ),
            semantic_tokens=80,
            total_tokens=450,
        )

    def test_snapshot_metrics(self):
        snapshot = build_dual_evaluation_snapshot(
            self.make_result()
        )

        self.assertEqual(snapshot.atomic_claims, 1)
        self.assertEqual(snapshot.repaired_atoms, 1)
        self.assertEqual(snapshot.total_tokens, 450)
        self.assertEqual(snapshot.status, "dual_verified")

    def test_save_and_load(self):
        with tempfile.TemporaryDirectory() as directory:
            path = save_dual_evaluation(
                self.make_result(),
                Path(directory),
            )

            self.assertTrue(path.exists())

            loaded = load_dual_evaluation(
                "single_agent",
                Path(directory),
            )

            self.assertEqual(
                loaded.atoms[0].final_source_ids,
                ["log-003"],
            )

    def test_invalid_final_judgment_rejected(self):
        result = self.make_result()

        result.atomic_result.repair_result.final_results[
            0
        ].judgment.label = "insufficient_evidence"

        with self.assertRaisesRegex(
            ValueError,
            "Invalid final atomic evaluation",
        ):
            build_dual_evaluation_snapshot(result)

    def test_invalid_semantic_judgment_rejected(self):
        result = self.make_result()

        result.semantic_batch.judgments[
            0
        ].no_omission = False

        with self.assertRaisesRegex(
            ValueError,
            "Invalid semantic evaluation",
        ):
            build_dual_evaluation_snapshot(result)

    def test_token_mismatch_rejected(self):
        result = self.make_result()
        result.total_tokens = 999

        with self.assertRaisesRegex(
            ValueError,
            "Token total mismatch",
        ):
            build_dual_evaluation_snapshot(result)


if __name__ == "__main__":
    unittest.main()
