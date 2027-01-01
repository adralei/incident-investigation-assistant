
from dataclasses import dataclass
from typing import Literal

from incident_assistant.evaluation.claim_extractor import (
    ExtractedClaim,
)
from incident_assistant.evaluation.extract_saved_claims import (
    extract_saved_claims,
)
from incident_assistant.evaluation.three_role_draft_store import (
    load_versioned_draft,
)


class ReportSelectionError(ValueError):
    """Report version selection contract failed."""


class ReportApprovalRequired(ReportSelectionError):
    """Selected draft cannot be executed without approval."""


@dataclass(frozen=True)
class SelectedReport:
    architecture: str
    version: str
    parents: tuple[ExtractedClaim, ...]
    source_kind: Literal["original"]
    approval_status: Literal["not_required"]


@dataclass(frozen=True)
class DraftInspection:
    architecture: str
    version: str
    status: str
    content_sha256: str
    finding_count: int
    changed_finding_ids: tuple[str, ...]
    executable: bool


def inspect_pending_draft(
    architecture: str,
    version_label: str,
    *,
    output_dir=None,
    expected_sha256: str | None = None,
) -> DraftInspection:
    """Inspect a draft without authorizing execution."""

    if architecture not in (
        "single_agent",
        "multi_agent",
    ):
        raise ReportSelectionError(
            "Unknown architecture"
        )

    snapshot = load_versioned_draft(
        version_label,
        output_dir,
    )

    if snapshot["architecture"] != architecture:
        raise ReportSelectionError(
            "Draft architecture mismatch"
        )

    if (
        expected_sha256 is not None
        and snapshot["content_sha256"] != expected_sha256
    ):
        raise ReportSelectionError(
            "Draft fingerprint does not match expected value"
        )

    if snapshot["status"] != "pending_human_approval":
        raise ReportSelectionError(
            "Unexpected draft approval state"
        )

    return DraftInspection(
        architecture=architecture,
        version=version_label,
        status=snapshot["status"],
        content_sha256=snapshot["content_sha256"],
        finding_count=len(snapshot["findings"]),
        changed_finding_ids=tuple(
            snapshot["changed_finding_ids"]
        ),
        executable=False,
    )


def select_three_role_report(
    architecture: str,
    *,
    version: str = "original",
    output_dir=None,
    expected_sha256: str | None = None,
) -> SelectedReport:
    """Choose an eligible report for future verification.

    Pending drafts are never returned as executable
    reports, even if their checksum is valid.

    Does not call the OpenAI API or modify any files.
    """

    if architecture not in (
        "single_agent",
        "multi_agent",
    ):
        raise ReportSelectionError(
            "Unknown architecture"
        )

    if version == "original":
        if expected_sha256 is not None:
            raise ReportSelectionError(
                "Draft fingerprint cannot be used "
                "with original report selection"
            )

        parents = extract_saved_claims(
            architecture
        )

        if not parents:
            raise ReportSelectionError(
                "Original report has no findings"
            )

        ids = [
            parent.claim_id
            for parent in parents
        ]

        if len(ids) != len(set(ids)):
            raise ReportSelectionError(
                "Duplicate original finding IDs"
            )

        return SelectedReport(
            architecture=architecture,
            version="original",
            parents=tuple(parents),
            source_kind="original",
            approval_status="not_required",
        )

    # A versioned draft is inspected, but never
    # treated as an approved execution target.
    inspection = inspect_pending_draft(
        architecture,
        version,
        output_dir=output_dir,
        expected_sha256=expected_sha256,
    )

    raise ReportApprovalRequired(
        "Selected draft requires explicit approval: "
        f"{inspection.version} "
        f"(sha256={inspection.content_sha256})"
    )
