
from collections import defaultdict
from typing import Literal

from openai import OpenAI
from pydantic import BaseModel, ConfigDict

from incident_assistant.evaluation.claim_extractor import (
    ExtractedClaim,
)
from incident_assistant.evaluation.evidence_packet import (
    build_evidence_packets,
)
from incident_assistant.evaluation.report_claim_judge import (
    ReportClaimResult,
    judge_evidence_packets,
)
from incident_assistant.evaluation.source_repair import (
    SourceRepairCandidate,
)


class SourceRepairDecision(BaseModel):
    """Bir atom için kaynak düzeltme önerisinin sonucu."""

    model_config = ConfigDict(
        extra="forbid",
        strict=True,
    )

    atom_id: str
    status: Literal[
        "proposed",
        "no_match",
        "ambiguous",
    ]
    selected_source_id: str | None
    candidate_results: list[ReportClaimResult]


def verify_source_repair_candidates(
    client: OpenAI,
    candidates: list[SourceRepairCandidate],
) -> list[SourceRepairDecision]:
    """Alternatif kaynakları Judge ile değerlendirir.

    Kaynakları değiştirmez.
    Sadece doğrulanmış düzeltme önerileri üretir.
    """

    if not candidates:
        return []

    claims = []
    sources = {}
    candidate_lookup = {}
    atom_order = []
    seen_candidates = set()

    for index, candidate in enumerate(candidates, start=1):
        key = (
            candidate.atom_id,
            candidate.candidate_source_id,
        )

        if key in seen_candidates:
            raise ValueError(
                f"Duplicate repair candidate: {key}"
            )

        seen_candidates.add(key)

        if candidate.candidate_source_id in (
            candidate.original_source_ids
        ):
            raise ValueError(
                "Candidate already used by atom: "
                f"{candidate.atom_id}"
            )

        if candidate.atom_id not in atom_order:
            atom_order.append(candidate.atom_id)

        # Her aday kendi değerlendirme kimliğini alır.
        evaluation_id = (
            f"{candidate.atom_id}.candidate-{index:03d}"
        )

        claims.append(
            ExtractedClaim(
                claim_id=evaluation_id,
                claim=candidate.claim,
                source_ids=[
                    candidate.candidate_source_id
                ],
                claim_type="finding",
            )
        )

        sources[candidate.candidate_source_id] = (
            candidate.candidate_record
        )

        candidate_lookup[evaluation_id] = candidate

    packets = build_evidence_packets(
        claims,
        sources,
    )

    results = judge_evidence_packets(
        client,
        packets,
    )

    expected_ids = [claim.claim_id for claim in claims]
    actual_ids = [result.claim_id for result in results]

    if actual_ids != expected_ids:
        raise RuntimeError(
            "Source repair evaluation coverage mismatch"
        )

    grouped = defaultdict(list)

    for result in results:
        candidate = candidate_lookup[result.claim_id]

        if result.claim != candidate.claim:
            raise RuntimeError(
                "Source repair claim mismatch"
            )

        if result.source_ids != [
            candidate.candidate_source_id
        ]:
            raise RuntimeError(
                "Source repair evidence mismatch"
            )

        grouped[candidate.atom_id].append(
            (candidate, result)
        )

    decisions = []

    for atom_id in atom_order:
        evaluations = grouped[atom_id]

        supported_sources = [
            candidate.candidate_source_id
            for candidate, result in evaluations
            if result.judgment.label == "supported"
        ]

        if len(supported_sources) == 1:
            status = "proposed"
            selected_source_id = supported_sources[0]

        elif len(supported_sources) == 0:
            status = "no_match"
            selected_source_id = None

        else:
            status = "ambiguous"
            selected_source_id = None

        decisions.append(
            SourceRepairDecision(
                atom_id=atom_id,
                status=status,
                selected_source_id=selected_source_id,
                candidate_results=[
                    result
                    for _, result in evaluations
                ],
            )
        )

    return decisions
