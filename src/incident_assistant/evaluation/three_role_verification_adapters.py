
from typing import Callable

from incident_assistant.evaluation.atomic_claims import (
    AtomicClaim,
)
from incident_assistant.evaluation.controlled_source_repair import (
    ControlledRepairResult,
)
from incident_assistant.evaluation.epistemic_claim_validator import (
    EpistemicJudgmentBatch,
)


class VerificationAdapterError(ValueError):
    """Doğrulama sonucunun kanıt veya atom bütünlüğü bozuldu."""


BranchVerifier = Callable[
    [list[AtomicClaim]],
    dict[str, str],
]


def _unique_map(items, key_attribute: str, label: str):
    result = {}

    for item in items:
        key = getattr(item, key_attribute)

        if key in result:
            raise VerificationAdapterError(
                f"Duplicate {label}: {key}"
            )

        result[key] = item

    return result


def _require_coverage(expected, actual, label):
    if set(expected) != set(actual):
        raise VerificationAdapterError(
            f"{label} coverage mismatch"
        )


def make_factual_verifier(
    repair: ControlledRepairResult,
    parent_source_ids: dict[str, list[str]],
) -> BranchVerifier:
    """Tamamlanmış factual onarım sonucunu callback'e bağlar.

    ControlledRepairResult nesnesi mevcut doğrulama
    pipeline'ından gelmiş olmalıdır.
    """

    corrected_map = _unique_map(
        repair.corrected_atoms,
        "atom_id",
        "corrected atom",
    )

    judgment_map = _unique_map(
        repair.final_results,
        "claim_id",
        "factual judgment",
    )

    _require_coverage(
        corrected_map,
        judgment_map,
        "Factual repair and judgment",
    )

    def verify(atoms: list[AtomicClaim]) -> dict[str, str]:
        original_map = _unique_map(
            atoms,
            "atom_id",
            "input atom",
        )

        _require_coverage(
            original_map,
            corrected_map,
            "Factual input",
        )

        statuses = {}

        for atom_id, original in original_map.items():
            corrected = corrected_map[atom_id]
            judgment = judgment_map[atom_id]

            if (
                corrected.parent_claim_id
                != original.parent_claim_id
                or corrected.claim != original.claim
            ):
                raise VerificationAdapterError(
                    f"Factual claim identity mismatch: {atom_id}"
                )

            allowed_sources = parent_source_ids.get(
                original.parent_claim_id
            )

            if not allowed_sources:
                raise VerificationAdapterError(
                    f"Missing parent evidence scope: {atom_id}"
                )

            final_sources = list(corrected.source_ids)

            if (
                not final_sources
                or len(final_sources) != len(set(final_sources))
                or not set(final_sources).issubset(
                    set(allowed_sources)
                )
            ):
                raise VerificationAdapterError(
                    f"Invalid final evidence scope: {atom_id}"
                )

            if (
                judgment.claim != original.claim
                or list(judgment.source_ids) != final_sources
            ):
                raise VerificationAdapterError(
                    f"Factual judgment mismatch: {atom_id}"
                )

            if judgment.judgment.label != "supported":
                raise VerificationAdapterError(
                    f"Factual claim not supported: {atom_id}"
                )

            statuses[atom_id] = "supported"

        return statuses

    return verify


def make_epistemic_verifier(
    batch: EpistemicJudgmentBatch,
) -> BranchVerifier:
    """Tamamlanmış epistemic kararları callback'e bağlar."""

    judgment_map = _unique_map(
        batch.judgments,
        "atom_id",
        "epistemic judgment",
    )

    def verify(atoms: list[AtomicClaim]) -> dict[str, str]:
        atom_map = _unique_map(
            atoms,
            "atom_id",
            "epistemic input atom",
        )

        _require_coverage(
            atom_map,
            judgment_map,
            "Epistemic judgment",
        )

        statuses = {}

        for atom_id in atom_map:
            judgment = judgment_map[atom_id]

            if not (
                judgment.status == "valid"
                and judgment.reasoning_valid is True
                and judgment.context_consistent is True
                and judgment.no_unwarranted_certainty is True
            ):
                raise VerificationAdapterError(
                    f"Epistemic claim not valid: {atom_id}"
                )

            statuses[atom_id] = "valid"

        return statuses

    return verify
