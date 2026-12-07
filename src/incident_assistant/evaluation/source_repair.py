
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from incident_assistant.evaluation.atomic_claims import (
    AtomicClaim,
)
from incident_assistant.evaluation.claim_extractor import (
    ExtractedClaim,
)


class SourceRepairCandidate(BaseModel):
    """Bir atomik iddia için alternatif kaynak adayı."""

    model_config = ConfigDict(
        extra="forbid",
        strict=True,
    )

    atom_id: str = Field(min_length=1)
    parent_claim_id: str = Field(min_length=1)
    claim: str = Field(min_length=1)

    original_source_ids: list[str]
    candidate_source_id: str = Field(min_length=1)
    candidate_record: dict[str, Any]


def build_source_repair_candidates(
    parents: list[ExtractedClaim],
    atoms: list[AtomicClaim],
    failed_atom_ids: list[str],
    sources: dict[str, dict],
) -> list[SourceRepairCandidate]:
    """Başarısız atomlar için izinli alternatif kaynakları hazırlar.

    Bu fonksiyon yalnızca aday oluşturur.
    Kaynak değişikliği veya semantik onay yapmaz.
    """

    parent_map = {
        parent.claim_id: parent
        for parent in parents
    }

    atom_map = {
        atom.atom_id: atom
        for atom in atoms
    }

    if len(parent_map) != len(parents):
        raise ValueError("Duplicate parent claim IDs")

    if len(atom_map) != len(atoms):
        raise ValueError("Duplicate atomic claim IDs")

    if len(failed_atom_ids) != len(set(failed_atom_ids)):
        raise ValueError("Duplicate failed atom IDs")

    unknown_atoms = set(failed_atom_ids) - set(atom_map)

    if unknown_atoms:
        raise ValueError(
            f"Unknown failed atoms: {sorted(unknown_atoms)}"
        )

    candidates = []

    for atom_id in failed_atom_ids:
        atom = atom_map[atom_id]

        parent = parent_map.get(atom.parent_claim_id)

        if parent is None:
            raise ValueError(
                f"Unknown parent claim: {atom.parent_claim_id}"
            )

        allowed_sources = set(parent.source_ids)

        if not set(atom.source_ids).issubset(allowed_sources):
            raise ValueError(
                f"Atom uses sources outside parent: {atom_id}"
            )

        if len(parent.source_ids) != len(allowed_sources):
            raise ValueError(
                f"Duplicate parent sources: {parent.claim_id}"
            )

        for source_id in parent.source_ids:
            # Daha önce denenmiş kaynakları tekrar önerme.
            if source_id in atom.source_ids:
                continue

            record = sources.get(source_id)

            if record is None:
                raise ValueError(
                    f"Missing candidate source: {source_id}"
                )

            candidates.append(
                SourceRepairCandidate(
                    atom_id=atom.atom_id,
                    parent_claim_id=atom.parent_claim_id,
                    claim=atom.claim,
                    original_source_ids=list(atom.source_ids),
                    candidate_source_id=source_id,
                    candidate_record=dict(record),
                )
            )

    return candidates
