
import os
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    model_validator,
)

from incident_assistant.evaluation.evaluate_claims import MODEL


DEFAULT_OUTPUT_DIR = Path("evals/results")


class RoleAwareAtomSnapshot(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    atom_id: str = Field(min_length=1)
    parent_claim_id: str = Field(min_length=1)
    claim: str = Field(min_length=1)

    role: Literal["factual_claim", "epistemic_caveat"]
    verification_status: Literal["supported", "valid"]

    original_source_ids: list[str]
    final_source_ids: list[str]
    explanation: str = Field(min_length=1)


class RoleAwareSemanticSnapshot(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    parent_claim_id: str = Field(min_length=1)
    verdict: Literal["preserved"]

    no_hallucination: Literal[True]
    no_omission: Literal[True]
    no_meaning_drift: Literal[True]

    explanation: str = Field(min_length=1)


class RoleAwareEvaluationSnapshot(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    architecture: Literal["single_agent", "multi_agent"]
    model: str = Field(min_length=1)
    evaluated_at: datetime
    schema_version: Literal[1] = 1

    original_findings: int = Field(ge=1)
    atomic_claims: int = Field(ge=1)
    factual_count: int = Field(ge=0)
    epistemic_count: int = Field(ge=0)
    repaired_atoms: int = Field(ge=0)

    decomposition_tokens: int = Field(ge=0)
    classification_tokens: int = Field(ge=0)
    factual_verification_tokens: int = Field(ge=0)
    epistemic_tokens: int = Field(ge=0)
    semantic_tokens: int = Field(ge=0)
    total_tokens: int = Field(ge=0)

    atoms: list[RoleAwareAtomSnapshot]
    semantics: list[RoleAwareSemanticSnapshot]
    applied_sources: dict[str, str]

    status: Literal["role_aware_verified"]

    @model_validator(mode="after")
    def validate_integrity(self):
        if len(self.atoms) != self.atomic_claims:
            raise ValueError("Atomic snapshot count mismatch")

        ids = [atom.atom_id for atom in self.atoms]

        if len(ids) != len(set(ids)):
            raise ValueError("Duplicate atomic snapshot IDs")

        factual = [
            atom for atom in self.atoms
            if atom.role == "factual_claim"
        ]
        epistemic = [
            atom for atom in self.atoms
            if atom.role == "epistemic_caveat"
        ]

        if (
            len(factual) != self.factual_count
            or len(epistemic) != self.epistemic_count
            or self.factual_count + self.epistemic_count
            != self.atomic_claims
        ):
            raise ValueError("Role count mismatch")

        for atom in self.atoms:
            expected = (
                "supported"
                if atom.role == "factual_claim"
                else "valid"
            )

            if atom.verification_status != expected:
                raise ValueError(
                    "Role and verification status mismatch"
                )

            if not atom.original_source_ids:
                raise ValueError("Missing original sources")

            if not atom.final_source_ids:
                raise ValueError("Missing final sources")

        semantic_ids = [
            item.parent_claim_id for item in self.semantics
        ]

        if (
            len(semantic_ids) != self.original_findings
            or len(semantic_ids) != len(set(semantic_ids))
            or set(semantic_ids) != {
                atom.parent_claim_id for atom in self.atoms
            }
        ):
            raise ValueError("Semantic coverage mismatch")

        changes = {}

        for atom in self.atoms:
            if atom.original_source_ids == atom.final_source_ids:
                continue

            if (
                atom.role != "factual_claim"
                or len(atom.final_source_ids) != 1
            ):
                raise ValueError("Invalid source modification")

            changes[atom.atom_id] = atom.final_source_ids[0]

        if (
            changes != self.applied_sources
            or len(changes) != self.repaired_atoms
        ):
            raise ValueError("Source repair integrity mismatch")

        calculated_total = (
            self.decomposition_tokens
            + self.classification_tokens
            + self.factual_verification_tokens
            + self.epistemic_tokens
            + self.semantic_tokens
        )

        if calculated_total != self.total_tokens:
            raise ValueError("Token total mismatch")

        return self


def build_role_aware_snapshot(
    result,
    model: str = MODEL,
) -> RoleAwareEvaluationSnapshot:
    """Doğrulanmış sonucu denetlenebilir snapshot'a çevirir."""

    original_map = {
        atom.atom_id: atom
        for atom in result.original_atoms
    }

    role_map = {
        item.atom_id: item
        for item in result.role_batch.roles
    }

    if (
        len(original_map) != len(result.original_atoms)
        or len(role_map) != len(result.role_batch.roles)
    ):
        raise ValueError("Duplicate original atom or role IDs")

    corrected_ids = [
        atom.atom_id for atom in result.corrected_atoms
    ]

    if (
        corrected_ids != [
            atom.atom_id for atom in result.original_atoms
        ]
        or set(role_map) != set(original_map)
    ):
        raise ValueError("Atomic or role coverage mismatch")

    verification = result.verification
    factual_results = {}

    if verification.factual_repair is not None:
        results = verification.factual_repair.final_results

        for item in results:
            if item.claim_id in factual_results:
                raise ValueError("Duplicate factual judgment")
            factual_results[item.claim_id] = item

    epistemic_results = {}

    for item in verification.epistemic_batch.judgments:
        if item.atom_id in epistemic_results:
            raise ValueError("Duplicate epistemic judgment")
        epistemic_results[item.atom_id] = item

    atoms = []

    for atom in result.corrected_atoms:
        original = original_map[atom.atom_id]
        role_item = role_map[atom.atom_id]

        if (
            original.claim != atom.claim
            or original.parent_claim_id != atom.parent_claim_id
            or role_item.parent_claim_id != atom.parent_claim_id
        ):
            raise ValueError("Atomic identity mismatch")

        if role_item.role == "factual_claim":
            judgment = factual_results.get(atom.atom_id)

            if (
                judgment is None
                or judgment.claim != atom.claim
                or judgment.source_ids != atom.source_ids
                or judgment.judgment.label != "supported"
            ):
                raise ValueError("Invalid factual judgment")

            status = "supported"
            explanation = judgment.judgment.explanation

        else:
            judgment = epistemic_results.get(atom.atom_id)

            if (
                judgment is None
                or judgment.status != "valid"
                or not all((
                    judgment.reasoning_valid,
                    judgment.context_consistent,
                    judgment.no_unwarranted_certainty,
                ))
                or atom.source_ids != original.source_ids
            ):
                raise ValueError("Invalid epistemic judgment")

            status = "valid"
            explanation = judgment.explanation

        atoms.append(
            RoleAwareAtomSnapshot(
                atom_id=atom.atom_id,
                parent_claim_id=atom.parent_claim_id,
                claim=atom.claim,
                role=role_item.role,
                verification_status=status,
                original_source_ids=list(original.source_ids),
                final_source_ids=list(atom.source_ids),
                explanation=explanation,
            )
        )

    factual_ids = {
        atom.atom_id for atom in atoms
        if atom.role == "factual_claim"
    }
    epistemic_ids = {
        atom.atom_id for atom in atoms
        if atom.role == "epistemic_caveat"
    }

    if (
        set(factual_results) != factual_ids
        or set(epistemic_results) != epistemic_ids
        or len(factual_ids) != result.factual_count
        or len(epistemic_ids) != result.epistemic_count
    ):
        raise ValueError("Verification coverage mismatch")

    semantics = [
        RoleAwareSemanticSnapshot(
            parent_claim_id=item.parent_claim_id,
            verdict=item.verdict,
            no_hallucination=item.no_hallucination,
            no_omission=item.no_omission,
            no_meaning_drift=item.no_meaning_drift,
            explanation=item.explanation,
        )
        for item in result.semantic_batch.judgments
    ]

    applied_sources = (
        dict(verification.factual_repair.applied_sources)
        if verification.factual_repair is not None
        else {}
    )

    return RoleAwareEvaluationSnapshot(
        architecture=result.architecture,
        model=model,
        evaluated_at=datetime.now(timezone.utc),
        original_findings=len(result.parents),
        atomic_claims=len(atoms),
        factual_count=result.factual_count,
        epistemic_count=result.epistemic_count,
        repaired_atoms=len(applied_sources),
        decomposition_tokens=result.decomposition_tokens,
        classification_tokens=result.classification_tokens,
        factual_verification_tokens=(
            result.factual_verification_tokens
        ),
        epistemic_tokens=result.epistemic_tokens,
        semantic_tokens=result.semantic_tokens,
        total_tokens=result.total_tokens,
        atoms=atoms,
        semantics=semantics,
        applied_sources=applied_sources,
        status="role_aware_verified",
    )


def save_role_aware_evaluation(
    result,
    output_dir: Path | None = None,
) -> Path:
    """Snapshot'ı geçici dosya üzerinden atomik olarak kaydeder."""

    snapshot = build_role_aware_snapshot(result)

    directory = (
        Path(output_dir)
        if output_dir is not None
        else DEFAULT_OUTPUT_DIR
    )

    directory.mkdir(parents=True, exist_ok=True)

    target = directory / (
        f"{snapshot.architecture}_role_aware_evaluation.json"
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


def load_role_aware_evaluation(
    architecture: str,
    output_dir: Path | None = None,
) -> RoleAwareEvaluationSnapshot:
    """Kaydı yeniden doğrulayarak yükler."""

    if architecture not in ("single_agent", "multi_agent"):
        raise ValueError("Unknown architecture")

    directory = (
        Path(output_dir)
        if output_dir is not None
        else DEFAULT_OUTPUT_DIR
    )

    target = directory / (
        f"{architecture}_role_aware_evaluation.json"
    )

    snapshot = RoleAwareEvaluationSnapshot.model_validate_json(
        target.read_text(encoding="utf-8")
    )

    if snapshot.architecture != architecture:
        raise ValueError("Saved architecture mismatch")

    return snapshot
