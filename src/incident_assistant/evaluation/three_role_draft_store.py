
import hashlib
import json
import re
from datetime import datetime, timezone
from pathlib import Path

from incident_assistant.evaluation.three_role_versioned_draft import (
    VersionedReportDraft,
)


class DraftStoreError(ValueError):
    """Versioned draft persistence contract failed."""


DEFAULT_DRAFT_DIR = Path("evals/drafts")
SCHEMA_VERSION = 1

SAFE_VERSION_PATTERN = re.compile(
    r"^[A-Za-z0-9][A-Za-z0-9_-]{0,99}$"
)


def _canonical_bytes(value: dict) -> bytes:
    """Stable JSON representation for SHA-256."""

    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")


def _fingerprint(value: dict) -> str:
    return hashlib.sha256(
        _canonical_bytes(value)
    ).hexdigest()


def _validate_payload(payload: dict) -> None:
    """Validate the stored draft's structural contract."""

    if not isinstance(payload, dict):
        raise DraftStoreError("Invalid draft payload")

    if payload.get("schema_version") != SCHEMA_VERSION:
        raise DraftStoreError("Unsupported draft schema")

    if payload.get("architecture") not in (
        "single_agent",
        "multi_agent",
    ):
        raise DraftStoreError("Invalid architecture")

    version = payload.get("version_label")

    if (
        not isinstance(version, str)
        or SAFE_VERSION_PATTERN.fullmatch(version) is None
    ):
        raise DraftStoreError("Unsafe version label")

    if payload.get("status") != "pending_human_approval":
        raise DraftStoreError("Invalid draft status")

    if payload.get("requires_approval") is not True:
        raise DraftStoreError("Approval safeguard missing")

    if (
        payload.get("semantic_equivalence")
        != "not_established"
    ):
        raise DraftStoreError(
            "Semantic equivalence safeguard missing"
        )

    findings = payload.get("findings")

    if not isinstance(findings, list) or not findings:
        raise DraftStoreError("Missing draft findings")

    identifiers = []
    changed_ids = []

    for finding in findings:
        if not isinstance(finding, dict):
            raise DraftStoreError("Invalid finding record")

        claim_id = finding.get("claim_id")

        if (
            not isinstance(claim_id, str)
            or not claim_id.strip()
        ):
            raise DraftStoreError("Invalid finding ID")

        identifiers.append(claim_id)

        source_ids = finding.get("source_ids")

        if (
            not isinstance(source_ids, list)
            or not source_ids
            or any(
                not isinstance(item, str) or not item.strip()
                for item in source_ids
            )
            or len(source_ids) != len(set(source_ids))
        ):
            raise DraftStoreError("Invalid finding sources")

        original = finding.get("original_claim")
        proposed = finding.get("proposed_claim")
        changed = finding.get("changed")

        if (
            not isinstance(original, str)
            or not original.strip()
            or not isinstance(proposed, str)
            or not proposed.strip()
            or type(changed) is not bool
        ):
            raise DraftStoreError("Invalid finding content")

        if changed != (original != proposed):
            raise DraftStoreError(
                "Finding change flag mismatch"
            )

        if changed:
            changed_ids.append(claim_id)

    if len(identifiers) != len(set(identifiers)):
        raise DraftStoreError("Duplicate finding IDs")

    if not changed_ids:
        raise DraftStoreError("Draft contains no changes")

    if payload.get("changed_finding_ids") != changed_ids:
        raise DraftStoreError(
            "Changed finding coverage mismatch"
        )


def build_draft_snapshot(
    draft: VersionedReportDraft,
) -> dict:
    """Serialize a pending draft, preserving all findings."""

    payload = {
        "schema_version": SCHEMA_VERSION,
        "architecture": draft.architecture,
        "version_label": draft.version_label,
        "status": draft.status,
        "requires_approval": draft.requires_approval,
        "semantic_equivalence": draft.semantic_equivalence,
        "created_at": datetime.now(
            timezone.utc
        ).isoformat(),
        "changed_finding_ids": list(
            draft.changed_finding_ids
        ),
        "findings": [
            {
                "claim_id": finding.claim_id,
                "source_ids": list(finding.source_ids),
                "original_claim": finding.original_claim,
                "proposed_claim": finding.proposed_claim,
                "changed": finding.changed,
            }
            for finding in draft.findings
        ],
    }

    _validate_payload(payload)

    return {
        **payload,
        "content_sha256": _fingerprint(payload),
    }


def validate_draft_snapshot(snapshot: dict) -> None:
    """Check structure and content consistency."""

    if not isinstance(snapshot, dict):
        raise DraftStoreError("Invalid draft snapshot")

    expected_keys = {
        "schema_version",
        "architecture",
        "version_label",
        "status",
        "requires_approval",
        "semantic_equivalence",
        "created_at",
        "changed_finding_ids",
        "findings",
        "content_sha256",
    }

    if set(snapshot) != expected_keys:
        raise DraftStoreError("Unexpected snapshot fields")

    payload = {
        key: value
        for key, value in snapshot.items()
        if key != "content_sha256"
    }

    _validate_payload(payload)

    checksum = snapshot["content_sha256"]

    if (
        not isinstance(checksum, str)
        or checksum != _fingerprint(payload)
    ):
        raise DraftStoreError(
            "Draft content fingerprint mismatch"
        )


def save_versioned_draft(
    draft: VersionedReportDraft,
    output_dir: Path | None = None,
) -> Path:
    """Save a draft without overwriting an existing version."""

    snapshot = build_draft_snapshot(draft)

    directory = (
        Path(output_dir)
        if output_dir is not None
        else DEFAULT_DRAFT_DIR
    )

    directory.mkdir(parents=True, exist_ok=True)

    target = directory / (
        f"{draft.version_label}.json"
    )

    serialized = json.dumps(
        snapshot,
        ensure_ascii=False,
        indent=2,
        allow_nan=False,
    )

    # Exclusive create ("x") prevents overwriting an
    # existing draft, including basic concurrent races.
    try:
        with target.open(
            mode="x",
            encoding="utf-8",
        ) as stream:
            stream.write(serialized)
            stream.write("\n")
    except FileExistsError as error:
        raise DraftStoreError(
            f"Draft version already exists: {target}"
        ) from error

    return target


def load_versioned_draft(
    version_label: str,
    output_dir: Path | None = None,
) -> dict:
    """Load and validate a saved pending draft."""

    if (
        not isinstance(version_label, str)
        or SAFE_VERSION_PATTERN.fullmatch(
            version_label
        ) is None
    ):
        raise DraftStoreError("Unsafe version label")

    directory = (
        Path(output_dir)
        if output_dir is not None
        else DEFAULT_DRAFT_DIR
    )

    target = directory / f"{version_label}.json"

    with target.open(
        encoding="utf-8"
    ) as stream:
        snapshot = json.load(stream)

    validate_draft_snapshot(snapshot)

    if snapshot["version_label"] != version_label:
        raise DraftStoreError(
            "Requested version does not match snapshot"
        )

    return snapshot
