
import os
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from incident_assistant.evaluation.evaluate_claims import MODEL


DEFAULT_OUTPUT_DIR = Path("evals/results")


class AtomicEvaluationSnapshot(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    atom_id: str
    parent_claim_id: str
    claim: str
    original_source_ids: list[str]
    final_source_ids: list[str]
    judgment: Literal["supported"]


class SemanticEvaluationSnapshot(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    parent_claim_id: str
    verdict: Literal["preserved"]
    no_hallucination: bool
    no_omission: bool
    no_meaning_drift: bool
    explanation: str


class DualEvaluationSnapshot(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    architecture: Literal["single_agent", "multi_agent"]
    model: str = Field(min_length=1)
    evaluated_at: datetime

    original_findings: int = Field(ge=1)
    atomic_claims: int = Field(ge=1)
    initially_failed: int = Field(ge=0)
    repaired_atoms: int = Field(ge=0)

    decomposition_tokens: int = Field(ge=0)
    evidence_tokens: int = Field(ge=0)
    semantic_tokens: int = Field(ge=0)
    total_tokens: int = Field(ge=0)

    atoms: list[AtomicEvaluationSnapshot]
    semantics: list[SemanticEvaluationSnapshot]

    applied_sources: dict[str, str]
    status: Literal["dual_verified"]


def build_dual_evaluation_snapshot(
    result,
    model: str = MODEL,
) -> DualEvaluationSnapshot:
    """Başarılı dual verification sonucunu doğrulanabilir kayda çevirir."""

    atomic = result.atomic_result

    parents = atomic.parents
    originals = atomic.original_atoms
    corrected = atomic.corrected_atoms
    judgments = atomic.repair_result.final_results
    semantics = result.semantic_batch.judgments

    parent_ids = [parent.claim_id for parent in parents]
    original_ids = [atom.atom_id for atom in originals]
    corrected_ids = [atom.atom_id for atom in corrected]
    judgment_ids = [item.claim_id for item in judgments]
    semantic_ids = [item.parent_claim_id for item in semantics]

    if len(parent_ids) != len(set(parent_ids)):
        raise ValueError("Duplicate parent IDs")

    if not originals or len(original_ids) != len(set(original_ids)):
        raise ValueError("Invalid original atomic claims")

    if (
        corrected_ids != original_ids
        or judgment_ids != corrected_ids
    ):
        raise ValueError("Atomic evaluation coverage mismatch")

    if (
        len(semantic_ids) != len(set(semantic_ids))
        or set(semantic_ids) != set(parent_ids)
    ):
        raise ValueError("Semantic evaluation coverage mismatch")

    original_map = {
        atom.atom_id: atom for atom in originals
    }

    atom_snapshots = []

    for atom, judgment in zip(corrected, judgments):
        original = original_map[atom.atom_id]

        if (
            atom.parent_claim_id != original.parent_claim_id
            or atom.claim != original.claim
            or judgment.claim != atom.claim
            or judgment.source_ids != atom.source_ids
            or judgment.judgment.label != "supported"
        ):
            raise ValueError("Invalid final atomic evaluation")

        atom_snapshots.append(
            AtomicEvaluationSnapshot(
                atom_id=atom.atom_id,
                parent_claim_id=atom.parent_claim_id,
                claim=atom.claim,
                original_source_ids=list(original.source_ids),
                final_source_ids=list(atom.source_ids),
                judgment="supported",
            )
        )

    semantic_snapshots = []

    for judgment in semantics:
        if (
            judgment.verdict != "preserved"
            or not all([
                judgment.no_hallucination,
                judgment.no_omission,
                judgment.no_meaning_drift,
            ])
        ):
            raise ValueError("Invalid semantic evaluation")

        semantic_snapshots.append(
            SemanticEvaluationSnapshot(
                parent_claim_id=judgment.parent_claim_id,
                verdict="preserved",
                no_hallucination=judgment.no_hallucination,
                no_omission=judgment.no_omission,
                no_meaning_drift=judgment.no_meaning_drift,
                explanation=judgment.explanation,
            )
        )

    applied_sources = dict(
        atomic.repair_result.applied_sources
    )

    actual_repairs = {
        atom.atom_id: atom.source_ids[0]
        for atom in corrected
        if atom.source_ids != original_map[atom.atom_id].source_ids
        and len(atom.source_ids) == 1
    }

    if applied_sources != actual_repairs:
        raise ValueError("Applied source repair mismatch")

    decomposition_tokens = (
        atomic.decomposition_input_tokens
        + atomic.decomposition_output_tokens
    )

    evidence_tokens = atomic.total_judge_tokens
    semantic_tokens = result.semantic_tokens

    calculated_total = (
        decomposition_tokens
        + evidence_tokens
        + semantic_tokens
    )

    if calculated_total != result.total_tokens:
        raise ValueError("Token total mismatch")

    if atomic.repaired_count != len(applied_sources):
        raise ValueError("Repair count mismatch")

    return DualEvaluationSnapshot(
        architecture=atomic.architecture,
        model=model,
        evaluated_at=datetime.now(timezone.utc),
        original_findings=len(parents),
        atomic_claims=len(corrected),
        initially_failed=len(atomic.workflow.failed_atom_ids),
        repaired_atoms=len(applied_sources),
        decomposition_tokens=decomposition_tokens,
        evidence_tokens=evidence_tokens,
        semantic_tokens=semantic_tokens,
        total_tokens=calculated_total,
        atoms=atom_snapshots,
        semantics=semantic_snapshots,
        applied_sources=applied_sources,
        status="dual_verified",
    )


def save_dual_evaluation(
    result,
    output_dir: Path | None = None,
) -> Path:
    """Doğrulanmış snapshot'ı atomik biçimde JSON'a kaydeder."""

    snapshot = build_dual_evaluation_snapshot(result)

    directory = (
        Path(output_dir)
        if output_dir is not None
        else DEFAULT_OUTPUT_DIR
    )

    directory.mkdir(parents=True, exist_ok=True)

    target = directory / (
        f"{snapshot.architecture}_dual_evaluation.json"
    )

    temporary_path = None

    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=directory,
            suffix=".tmp",
            delete=False,
        ) as temporary:
            temporary_path = Path(temporary.name)
            temporary.write(
                snapshot.model_dump_json(indent=2)
            )

        os.replace(temporary_path, target)

    finally:
        if (
            temporary_path is not None
            and temporary_path.exists()
        ):
            temporary_path.unlink()

    return target


def load_dual_evaluation(
    architecture: str,
    output_dir: Path | None = None,
) -> DualEvaluationSnapshot:
    """Kaydedilmiş çift doğrulama sonucunu okur."""

    if architecture not in ("single_agent", "multi_agent"):
        raise ValueError("Unknown architecture")

    directory = (
        Path(output_dir)
        if output_dir is not None
        else DEFAULT_OUTPUT_DIR
    )

    target = directory / (
        f"{architecture}_dual_evaluation.json"
    )

    snapshot = DualEvaluationSnapshot.model_validate_json(
        target.read_text(encoding="utf-8")
    )

    if snapshot.architecture != architecture:
        raise ValueError("Saved architecture mismatch")

    return snapshot
