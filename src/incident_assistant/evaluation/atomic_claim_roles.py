
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from incident_assistant.evaluation.atomic_claims import (
    AtomicClaim,
    validate_atomic_claims,
)
from incident_assistant.evaluation.claim_extractor import (
    ExtractedClaim,
)


ClaimRole = Literal[
    "factual_claim",
    "epistemic_caveat",
    "evidence_absence_claim",
]


class AtomicClaimRoleError(ValueError):
    """Atomik iddia sınıflandırması geçersiz."""


class AtomicClaimRole(BaseModel):
    """Bir atomik iddianın doğrulama rolü."""

    model_config = ConfigDict(
        extra="forbid",
        strict=True,
    )

    atom_id: str = Field(min_length=1)

    parent_claim_id: str = Field(min_length=1)

    role: ClaimRole

    explanation: str = Field(min_length=1)


class AtomicClaimRoleBatch(BaseModel):
    """Bütün atomların sınıflandırma sonuçları."""

    model_config = ConfigDict(
        extra="forbid",
        strict=True,
    )

    roles: list[AtomicClaimRole]


def validate_atomic_claim_roles(
    parents: list[ExtractedClaim],
    atoms: list[AtomicClaim],
    batch: AtomicClaimRoleBatch,
) -> None:
    """Sınıflandırmaların kapsamını ve ilişkilerini doğrular.

    Bu fonksiyon bir iddianın gerçekten hangi role
    ait olduğunu semantik olarak belirlemez.

    Her atom için eksiksiz ve tutarlı bir
    sınıflandırma bulunmasını zorunlu kılar.
    """

    validate_atomic_claims(parents, atoms)

    atom_map = {
        atom.atom_id: atom
        for atom in atoms
    }

    role_ids = [
        item.atom_id
        for item in batch.roles
    ]

    if len(role_ids) != len(set(role_ids)):
        raise AtomicClaimRoleError(
            "Duplicate atomic claim role IDs"
        )

    expected_ids = set(atom_map)
    actual_ids = set(role_ids)

    if actual_ids != expected_ids:
        missing = sorted(expected_ids - actual_ids)
        unknown = sorted(actual_ids - expected_ids)

        raise AtomicClaimRoleError(
            "Atomic role coverage mismatch: "
            f"missing={missing}, unknown={unknown}"
        )

    for item in batch.roles:
        atom = atom_map[item.atom_id]

        if item.parent_claim_id != atom.parent_claim_id:
            raise AtomicClaimRoleError(
                "Atomic role parent mismatch: "
                f"{item.atom_id}"
            )



def partition_atomic_claims_three_way(
    parents: list[ExtractedClaim],
    atoms: list[AtomicClaim],
    batch: AtomicClaimRoleBatch,
) -> tuple[
    list[AtomicClaim],
    list[AtomicClaim],
    list[AtomicClaim],
]:
    """Atomları üç doğrulama rolüne göre ayırır.

    Bu işlem herhangi bir doğrulama onayı vermez.
    Atomların metinlerini veya kaynaklarını değiştirmez.
    """

    validate_atomic_claim_roles(
        parents,
        atoms,
        batch,
    )

    roles = {
        item.atom_id: item.role
        for item in batch.roles
    }

    factual = []
    epistemic = []
    absence = []

    for atom in atoms:
        role = roles[atom.atom_id]

        if role == "factual_claim":
            factual.append(atom)

        elif role == "epistemic_caveat":
            epistemic.append(atom)

        elif role == "evidence_absence_claim":
            absence.append(atom)

        else:
            raise AtomicClaimRoleError(
                f"Unsupported atomic claim role: {role}"
            )

    return factual, epistemic, absence


def partition_atomic_claims(
    parents: list[ExtractedClaim],
    atoms: list[AtomicClaim],
    batch: AtomicClaimRoleBatch,
) -> tuple[list[AtomicClaim], list[AtomicClaim]]:
    """Eski iki kollu pipeline ile uyumlu ayrıştırma.

    Evidence absence atomlarının yanlışlıkla factual
    veya epistemic yola yönlendirilmesini engeller.
    """

    factual, epistemic, absence = (
        partition_atomic_claims_three_way(
            parents,
            atoms,
            batch,
        )
    )

    if absence:
        raise AtomicClaimRoleError(
            "Evidence absence claims require "
            "three-way verification routing: "
            f"{[atom.atom_id for atom in absence]}"
        )

    return factual, epistemic

