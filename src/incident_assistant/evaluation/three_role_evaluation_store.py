
import json
import os
import tempfile
from datetime import datetime, timezone
from pathlib import Path

from incident_assistant.evaluation.atomic_claim_roles import (
    partition_atomic_claims_three_way,
)


class ThreeRoleEvaluationStoreError(ValueError):
    """Three-Role evaluation bütünlüğü geçersiz."""


EXPECTED_STATUS = {
    "factual_claim": "supported",
    "epistemic_caveat": "valid",
    "evidence_absence_claim": "scoped_absence_verified",
}

DEFAULT_OUTPUT_DIR = Path("evals/results")


def build_three_role_snapshot(
    architecture,
    parents,
    atoms,
    roles,
    result,
):
    """Başarılı üç kollu doğrulamayı audit JSON'a dönüştür."""

    if architecture not in ("single_agent", "multi_agent"):
        raise ThreeRoleEvaluationStoreError(
            "Unknown architecture"
        )

    # Mevcut atom ve rol doğrulama sözleşmesini kullan.
    partition_atomic_claims_three_way(
        parents,
        atoms,
        roles,
    )

    if (
        not atoms
        or result.status
        != "three_role_semantically_verified"
    ):
        raise ThreeRoleEvaluationStoreError(
            "Only successful three-role results can be saved"
        )

    execution = result.execution
    integration = execution.integration

    if (
        execution.status != "three_role_verified"
        or result.total_verified != len(atoms)
    ):
        raise ThreeRoleEvaluationStoreError(
            "Three-role execution coverage mismatch"
        )

    original_ids = [atom.atom_id for atom in atoms]
    final_atoms = list(result.corrected_atoms)

    if [atom.atom_id for atom in final_atoms] != original_ids:
        raise ThreeRoleEvaluationStoreError(
            "Final atom order or coverage mismatch"
        )

    role_map = {
        role.atom_id: role
        for role in roles.roles
    }

    status_pairs = list(
        integration.verification.atom_statuses
    )

    if (
        len(status_pairs) != len(atoms)
        or [atom_id for atom_id, _ in status_pairs]
        != original_ids
    ):
        raise ThreeRoleEvaluationStoreError(
            "Verification status coverage mismatch"
        )

    statuses = dict(status_pairs)

    parent_sources = {
        parent.claim_id: set(parent.source_ids)
        for parent in parents
    }

    atom_records = []

    for original, final in zip(atoms, final_atoms):
        role = role_map[original.atom_id].role
        status = statuses[original.atom_id]

        if status != EXPECTED_STATUS[role]:
            raise ThreeRoleEvaluationStoreError(
                f"Wrong verification status: {original.atom_id}"
            )

        if (
            final.parent_claim_id != original.parent_claim_id
            or final.claim != original.claim
        ):
            raise ThreeRoleEvaluationStoreError(
                f"Final atom identity mismatch: {original.atom_id}"
            )

        final_sources = list(final.source_ids)

        if (
            not final_sources
            or len(final_sources) != len(set(final_sources))
            or not set(final_sources).issubset(
                parent_sources[original.parent_claim_id]
            )
        ):
            raise ThreeRoleEvaluationStoreError(
                f"Invalid final sources: {original.atom_id}"
            )

        if (
            role != "factual_claim"
            and final_sources != list(original.source_ids)
        ):
            raise ThreeRoleEvaluationStoreError(
                f"Non-factual source modification: {original.atom_id}"
            )

        atom_records.append({
            "atom_id": original.atom_id,
            "parent_claim_id": original.parent_claim_id,
            "claim": original.claim,
            "role": role,
            "verification_status": status,
            "original_source_ids": list(original.source_ids),
            "final_source_ids": final_sources,
        })

    repaired_ids = list(integration.repaired_atom_ids)

    actual_repaired = [
        original.atom_id
        for original, final in zip(atoms, final_atoms)
        if list(original.source_ids) != list(final.source_ids)
    ]

    if repaired_ids != actual_repaired:
        raise ThreeRoleEvaluationStoreError(
            "Source repair audit mismatch"
        )

    judgments = result.semantic_batch.judgments
    expected_parents = {
        parent.claim_id
        for parent in parents
    }

    judgment_ids = [
        item.parent_claim_id
        for item in judgments
    ]

    if (
        len(judgment_ids) != len(set(judgment_ids))
        or set(judgment_ids) != expected_parents
    ):
        raise ThreeRoleEvaluationStoreError(
            "Semantic parent coverage mismatch"
        )

    semantic_records = []

    for item in judgments:
        if not (
            item.verdict == "preserved"
            and item.no_hallucination is True
            and item.no_omission is True
            and item.no_meaning_drift is True
        ):
            raise ThreeRoleEvaluationStoreError(
                f"Semantic preservation failed: {item.parent_claim_id}"
            )

        semantic_records.append({
            "parent_claim_id": item.parent_claim_id,
            "verdict": item.verdict,
            "no_hallucination": item.no_hallucination,
            "no_omission": item.no_omission,
            "no_meaning_drift": item.no_meaning_drift,
            "explanation": getattr(item, "explanation", ""),
        })

    metrics = result.runners.metrics

    epistemic_input = metrics.epistemic_input_tokens
    epistemic_output = metrics.epistemic_output_tokens
    semantic_input = result.semantic_input_tokens
    semantic_output = result.semantic_output_tokens

    if any(
        type(value) is not int or value < 0
        for value in (
            epistemic_input,
            epistemic_output,
            semantic_input,
            semantic_output,
        )
    ):
        raise ThreeRoleEvaluationStoreError(
            "Invalid token metrics"
        )

    return {
        "schema_version": 1,
        "protocol": "three_role",
        "architecture": architecture,
        "status": "three_role_semantically_verified",
        "evaluated_at": datetime.now(
            timezone.utc
        ).isoformat(),
        "original_findings": len(parents),
        "atomic_claims": len(atoms),
        "factual_count": sum(
            record["role"] == "factual_claim"
            for record in atom_records
        ),
        "epistemic_count": sum(
            record["role"] == "epistemic_caveat"
            for record in atom_records
        ),
        "absence_count": sum(
            record["role"] == "evidence_absence_claim"
            for record in atom_records
        ),
        "repaired_atom_ids": repaired_ids,
        "atoms": atom_records,
        "semantics": semantic_records,
        "token_metrics": {
            "decomposition_tokens": None,
            "classification_tokens": None,
            "factual_verification_tokens": None,
            "epistemic_input_tokens": epistemic_input,
            "epistemic_output_tokens": epistemic_output,
            "epistemic_tokens": epistemic_input + epistemic_output,
            "semantic_input_tokens": semantic_input,
            "semantic_output_tokens": semantic_output,
            "semantic_tokens": semantic_input + semantic_output,
            "total_pipeline_tokens": None,
            "accounting_complete": False,
        },
    }


def save_three_role_evaluation(
    architecture,
    parents,
    atoms,
    roles,
    result,
    output_dir=None,
):
    """Doğrulanmış snapshot'ı atomik dosya yazımıyla kaydet."""

    snapshot = build_three_role_snapshot(
        architecture,
        parents,
        atoms,
        roles,
        result,
    )

    directory = (
        Path(output_dir)
        if output_dir is not None
        else DEFAULT_OUTPUT_DIR
    )

    directory.mkdir(parents=True, exist_ok=True)

    target = directory / (
        f"{architecture}_three_role_evaluation.json"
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
            json.dump(
                snapshot,
                temporary,
                ensure_ascii=False,
                indent=2,
                allow_nan=False,
            )

        os.replace(temporary_path, target)

    finally:
        if (
            temporary_path is not None
            and temporary_path.exists()
        ):
            temporary_path.unlink()

    return target


def load_three_role_evaluation(
    architecture,
    output_dir=None,
):
    """Kaydedilen JSON'u okuyup temel kayıt sözleşmesini denetle."""

    if architecture not in ("single_agent", "multi_agent"):
        raise ThreeRoleEvaluationStoreError(
            "Unknown architecture"
        )

    directory = (
        Path(output_dir)
        if output_dir is not None
        else DEFAULT_OUTPUT_DIR
    )

    path = directory / (
        f"{architecture}_three_role_evaluation.json"
    )

    with path.open(encoding="utf-8") as stream:
        snapshot = json.load(stream)

    if (
        snapshot.get("schema_version") != 1
        or snapshot.get("protocol") != "three_role"
        or snapshot.get("architecture") != architecture
        or snapshot.get("status")
        != "three_role_semantically_verified"
    ):
        raise ThreeRoleEvaluationStoreError(
            "Invalid persisted three-role snapshot"
        )

    return snapshot
