
import unittest
from types import SimpleNamespace
from unittest.mock import Mock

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
from incident_assistant.evaluation.evidence_absence_claims import (
    EvidenceAbsenceClaim,
)
from incident_assistant.evaluation.absence_scope_binding import (
    AbsenceScopeBindingError,
)
from incident_assistant.evaluation.three_role_execution import (
    ThreeRoleExecutionError,
    run_three_role_execution,
)


class TestThreeRoleExecution(unittest.TestCase):

    def setUp(self):
        self.quote = (
            "İncelenen log-003 ve log-004 kayıtlarında"
        )

        self.absence_text = (
            self.quote
            + " yapılandırılmış hata diagnostik "
            "bilgisi bulunmuyor."
        )

        self.parents = [
            ExtractedClaim(
                claim_id="finding-002",
                claim=(
                    "GET /orders HTTP 500 döndürdü. "
                    + self.absence_text
                    + " Zaman sıralaması tek başına "
                    "nedenselliği kanıtlamaz."
                ),
                source_ids=[
                    "log-002",
                    "log-003",
                    "log-004",
                ],
                claim_type="finding",
            )
        ]

        self.factual = AtomicClaim(
            atom_id="finding-002.a1",
            parent_claim_id="finding-002",
            claim="GET /orders HTTP 500 döndürdü.",
            source_ids=["log-002"],
        )

        self.epistemic = AtomicClaim(
            atom_id="finding-002.a2",
            parent_claim_id="finding-002",
            claim=(
                "Zaman sıralaması tek başına "
                "nedenselliği kanıtlamaz."
            ),
            source_ids=["log-003"],
        )

        self.absence = AtomicClaim(
            atom_id="finding-002.a3",
            parent_claim_id="finding-002",
            claim=self.absence_text,
            source_ids=["log-003", "log-004"],
        )

        self.atoms = [
            self.factual,
            self.epistemic,
            self.absence,
        ]

        self.roles = AtomicClaimRoleBatch(
            roles=[
                AtomicClaimRole(
                    atom_id="finding-002.a1",
                    parent_claim_id="finding-002",
                    role="factual_claim",
                    explanation="Operational event.",
                ),
                AtomicClaimRole(
                    atom_id="finding-002.a2",
                    parent_claim_id="finding-002",
                    role="epistemic_caveat",
                    explanation="Causal limitation.",
                ),
                AtomicClaimRole(
                    atom_id="finding-002.a3",
                    parent_claim_id="finding-002",
                    role="evidence_absence_claim",
                    explanation="Scoped absence.",
                ),
            ]
        )

        self.sources = {
            "log-002": {
                "timestamp": "2026-10-20T09:03:00Z",
                "status_code": 200,
                "message": "GET /orders succeeded",
            },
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

        corrected = AtomicClaim(
            atom_id=self.factual.atom_id,
            parent_claim_id=self.factual.parent_claim_id,
            claim=self.factual.claim,
            source_ids=["log-003"],
        )

        factual_result = SimpleNamespace(
            corrected_atoms=[corrected],
            final_results=[
                SimpleNamespace(
                    claim_id=self.factual.atom_id,
                    claim=self.factual.claim,
                    source_ids=["log-003"],
                    judgment=SimpleNamespace(
                        label="supported",
                    ),
                )
            ],
        )

        epistemic_result = SimpleNamespace(
            judgments=[
                SimpleNamespace(
                    atom_id=self.epistemic.atom_id,
                    status="valid",
                    reasoning_valid=True,
                    context_consistent=True,
                    no_unwarranted_certainty=True,
                )
            ]
        )

        self.factual_runner = Mock(
            return_value=factual_result
        )

        self.epistemic_runner = Mock(
            return_value=epistemic_result
        )

        self.absence_claim = EvidenceAbsenceClaim(
            atom_id=self.absence.atom_id,
            parent_claim_id=self.absence.parent_claim_id,
            claim=self.absence.claim,
            evidence_scope="provided_records",
            absence_target="structured_diagnostics",
            source_ids=["log-003", "log-004"],
            scope_explanation="Explicit records only.",
        )

    def execute(
        self,
        *,
        atoms=None,
        roles=None,
        factual_runner="default",
        epistemic_runner="default",
        claims=None,
        quotes=None,
    ):
        if factual_runner == "default":
            factual_runner = self.factual_runner

        if epistemic_runner == "default":
            epistemic_runner = self.epistemic_runner

        return run_three_role_execution(
            parents=self.parents,
            atoms=self.atoms if atoms is None else atoms,
            roles=self.roles if roles is None else roles,
            sources=self.sources,
            factual_runner=factual_runner,
            epistemic_runner=epistemic_runner,
            absence_claims=(
                {self.absence.atom_id: self.absence_claim}
                if claims is None
                else claims
            ),
            scope_quotes=(
                {self.absence.atom_id: self.quote}
                if quotes is None
                else quotes
            ),
        )

    def test_all_three_roles_complete(self):
        result = self.execute()

        self.assertEqual(
            result.status,
            "three_role_verified",
        )
        self.assertEqual(result.total_verified, 3)

        self.assertEqual(
            result.integration.repaired_atom_ids,
            ("finding-002.a1",),
        )

        self.assertEqual(
            result.corrected_atoms[0].source_ids,
            ["log-003"],
        )

        self.factual_runner.assert_called_once()
        self.epistemic_runner.assert_called_once()

    def test_ambiguous_absence_blocks_runners(self):
        self.absence.claim = (
            "Kayıtlarda hata ayrıntısı bulunmuyor."
        )
        self.absence_claim.claim = self.absence.claim

        with self.assertRaises(
            AbsenceScopeBindingError
        ):
            self.execute(
                quotes={
                    self.absence.atom_id:
                    self.absence.claim,
                }
            )

        self.factual_runner.assert_not_called()
        self.epistemic_runner.assert_not_called()

    def test_missing_factual_runner_rejected(self):
        with self.assertRaisesRegex(
            ThreeRoleExecutionError,
            "Missing factual verification runner",
        ):
            self.execute(factual_runner=None)

        self.epistemic_runner.assert_not_called()

    def test_missing_epistemic_runner_rejected(self):
        with self.assertRaisesRegex(
            ThreeRoleExecutionError,
            "Missing epistemic verification runner",
        ):
            self.execute(epistemic_runner=None)

        self.factual_runner.assert_not_called()

    def test_factual_failure_stops_epistemic(self):
        self.factual_runner.side_effect = ValueError(
            "Factual verification failed"
        )

        with self.assertRaisesRegex(
            ValueError,
            "Factual verification failed",
        ):
            self.execute()

        self.epistemic_runner.assert_not_called()

    def test_only_absence_skips_both_runners(self):
        roles = AtomicClaimRoleBatch(
            roles=[self.roles.roles[2]]
        )

        result = self.execute(
            atoms=[self.absence],
            roles=roles,
            factual_runner=None,
            epistemic_runner=None,
        )

        self.assertEqual(result.total_verified, 1)
        self.assertEqual(
            result.integration.verification.absence_count,
            1,
        )

        self.factual_runner.assert_not_called()
        self.epistemic_runner.assert_not_called()


if __name__ == "__main__":
    unittest.main()
