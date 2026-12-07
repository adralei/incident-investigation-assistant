
from collections import Counter

from pydantic import BaseModel, ConfigDict, Field

from incident_assistant.evaluation.claim_extractor import (
    ExtractedClaim,
)


class AtomicClaim(BaseModel):
    """Bir rapor bulgusundan türetilen atomik iddia."""

    model_config = ConfigDict(
        extra="forbid",
        strict=True,
    )

    atom_id: str = Field(min_length=1)
    parent_claim_id: str = Field(min_length=1)
    claim: str = Field(min_length=1)
    source_ids: list[str] = Field(min_length=1)


def validate_atomic_claims(
    parents: list[ExtractedClaim],
    atoms: list[AtomicClaim],
) -> None:
    """Atomik iddiaların yapısal bütünlüğünü doğrular."""

    parent_map = {
        parent.claim_id: parent
        for parent in parents
    }

    if len(parent_map) != len(parents):
        raise ValueError("Duplicate parent claim IDs")

    atom_ids = [atom.atom_id for atom in atoms]

    if len(atom_ids) != len(set(atom_ids)):
        raise ValueError("Duplicate atomic claim IDs")

    counts = Counter()

    for atom in atoms:
        parent = parent_map.get(atom.parent_claim_id)

        if parent is None:
            raise ValueError(
                f"Unknown parent claim: {atom.parent_claim_id}"
            )

        if len(atom.source_ids) != len(set(atom.source_ids)):
            raise ValueError(
                f"Duplicate evidence sources: {atom.atom_id}"
            )

        unknown_sources = (
            set(atom.source_ids) - set(parent.source_ids)
        )

        if unknown_sources:
            raise ValueError(
                f"Unknown evidence sources for {atom.atom_id}: "
                f"{sorted(unknown_sources)}"
            )

        counts[atom.parent_claim_id] += 1

    for parent in parents:
        if counts[parent.claim_id] == 0:
            raise ValueError(
                f"Parent claim has no atomic claims: "
                f"{parent.claim_id}"
            )


def create_atomic_claims(
    parent: ExtractedClaim,
    parts: list[tuple[str, list[str]]],
) -> list[AtomicClaim]:
    """Verilen alt iddiaları kimliklendirerek doğrular.

    parts: (atomik iddia metni, kaynak ID listesi)
    """

    atoms = [
        AtomicClaim(
            atom_id=f"{parent.claim_id}.a{index}",
            parent_claim_id=parent.claim_id,
            claim=text,
            source_ids=list(source_ids),
        )
        for index, (text, source_ids) in enumerate(
            parts,
            start=1,
        )
    ]

    validate_atomic_claims([parent], atoms)

    return atoms
