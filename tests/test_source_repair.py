
import unittest

from incident_assistant.evaluation.atomic_claims import (
    AtomicClaim,
)
from incident_assistant.evaluation.claim_extractor import (
    ExtractedClaim,
)
from incident_assistant.evaluation.source_repair import (
    build_source_repair_candidates,
)


class TestSourceRepair(unittest.TestCase):

    def setUp(self):
        self.parent = ExtractedClaim(
            claim_id="finding-003",
            claim="Three HTTP requests were recorded.",
            source_ids=["log-002", "log-003", "log-004"],
            claim_type="finding",
        )

        self.atom = AtomicClaim(
            atom_id="finding-003.a1",
            parent_claim_id="finding-003",
            claim="GET /orders returned HTTP 500 at 09:07.",
            source_ids=["log-002"],
        )

        self.sources = {
            "log-002": {
                "log_id": "log-002",
                "status_code": 200,
            },
            "log-003": {
                "log_id": "log-003",
                "status_code": 500,
            },
            "log-004": {
                "log_id": "log-004",
                "status_code": 500,
            },
        }

    def test_candidates_from_parent_sources(self):
        candidates = build_source_repair_candidates(
            [self.parent],
            [self.atom],
            ["finding-003.a1"],
            self.sources,
        )

        self.assertEqual(len(candidates), 2)

        self.assertEqual(
            [item.candidate_source_id for item in candidates],
            ["log-003", "log-004"],
        )

        self.assertEqual(
            candidates[0].candidate_record["status_code"],
            500,
        )

    def test_original_source_excluded(self):
        candidates = build_source_repair_candidates(
            [self.parent],
            [self.atom],
            ["finding-003.a1"],
            self.sources,
        )

        self.assertTrue(
            all(
                item.candidate_source_id != "log-002"
                for item in candidates
            )
        )

    def test_unknown_failed_atom_rejected(self):
        with self.assertRaisesRegex(
            ValueError,
            "Unknown failed atoms",
        ):
            build_source_repair_candidates(
                [self.parent],
                [self.atom],
                ["finding-999.a1"],
                self.sources,
            )

    def test_missing_candidate_source_rejected(self):
        sources = dict(self.sources)
        del sources["log-003"]

        with self.assertRaisesRegex(
            ValueError,
            "Missing candidate source",
        ):
            build_source_repair_candidates(
                [self.parent],
                [self.atom],
                ["finding-003.a1"],
                sources,
            )

    def test_no_failed_atoms_returns_empty(self):
        candidates = build_source_repair_candidates(
            [self.parent],
            [self.atom],
            [],
            self.sources,
        )

        self.assertEqual(candidates, [])

    def test_source_outside_parent_rejected(self):
        atom = self.atom.model_copy(
            update={"source_ids": ["log-999"]}
        )

        with self.assertRaisesRegex(
            ValueError,
            "outside parent",
        ):
            build_source_repair_candidates(
                [self.parent],
                [atom],
                [atom.atom_id],
                self.sources,
            )


if __name__ == "__main__":
    unittest.main()
