
import json
import os
import tempfile
from datetime import datetime, timezone
from pathlib import Path

from incident_assistant.evaluation.role_aware_verification import (
    RoleAwareRepairFailure,
)


DEFAULT_DIAGNOSTIC_DIR = Path("evals/diagnostics")


def _judge_details(result):
    """Evidence Judge kararını JSON uyumlu hâle getirir."""

    judgment = result.judgment

    return {
        "claim_id": result.claim_id,
        "source_ids": list(
            getattr(result, "source_ids", [])
        ),
        "label": judgment.label,
        "explanation": judgment.explanation,
        "input_tokens": getattr(
            result, "input_tokens", 0
        ),
        "output_tokens": getattr(
            result, "output_tokens", 0
        ),
    }


def build_role_aware_failure_snapshot(
    error: RoleAwareRepairFailure,
    architecture: str,
) -> dict:
    """Başarısız çalıştırmanın doğrulama bağlamını toplar."""

    if architecture not in (
        "single_agent",
        "multi_agent",
    ):
        raise ValueError("Unknown architecture")

    parent_map = {
        parent.claim_id: parent
        for parent in error.parents
    }

    role_map = {
        role.atom_id: role
        for role in error.roles.roles
    }

    initial_map = {
        item.claim_id: item
        for item in error.workflow.initial_results
    }

    decision_map = {
        decision.atom_id: decision
        for decision in error.workflow.repair_decisions
    }

    atoms = []

    for atom in error.atoms:
        parent = parent_map[atom.parent_claim_id]
        role = role_map[atom.atom_id]

        initial = initial_map.get(atom.atom_id)
        decision = decision_map.get(atom.atom_id)

        repair_details = None

        if decision is not None:
            repair_details = {
                "status": decision.status,
                "selected_source_id": getattr(
                    decision,
                    "selected_source_id",
                    None,
                ),
                "candidates": [
                    _judge_details(candidate)
                    for candidate in decision.candidate_results
                ],
            }

        atoms.append({
            "atom_id": atom.atom_id,
            "parent_claim_id": atom.parent_claim_id,
            "parent_claim": parent.claim,
            "parent_source_ids": list(
                parent.source_ids
            ),
            "claim": atom.claim,
            "source_ids": list(atom.source_ids),
            "role": role.role,
            "role_explanation": role.explanation,
            "initial_judgment": (
                _judge_details(initial)
                if initial is not None
                else None
            ),
            "repair_decision": repair_details,
            "unresolved": (
                atom.atom_id
                in error.workflow.unresolved_atom_ids
            ),
        })

    return {
        "schema_version": 1,
        "architecture": architecture,
        "created_at": datetime.now(
            timezone.utc
        ).isoformat(),
        "status": "failed_unresolved_repair",
        "failure_type": type(error).__name__,
        "failure_message": str(error),
        "unresolved_atom_ids": list(
            error.workflow.unresolved_atom_ids
        ),
        "atoms": atoms,
    }


def save_role_aware_failure(
    error: RoleAwareRepairFailure,
    architecture: str,
    output_dir: Path | None = None,
) -> Path:
    """Başarısız çalışma kaydını atomik olarak yazar.

    Aynı mimarinin bir önceki failure kaydı,
    başarılı dosyalara dokunulmadan yenilenir.
    """

    snapshot = build_role_aware_failure_snapshot(
        error,
        architecture,
    )

    directory = (
        Path(output_dir)
        if output_dir is not None
        else DEFAULT_DIAGNOSTIC_DIR
    )

    directory.mkdir(
        parents=True,
        exist_ok=True,
    )

    target = directory / (
        f"{architecture}_role_aware_failure.json"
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
            )

        os.replace(
            temporary_path,
            target,
        )

    finally:
        if (
            temporary_path is not None
            and temporary_path.exists()
        ):
            temporary_path.unlink()

    return target
