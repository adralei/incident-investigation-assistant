
import re
from dataclasses import dataclass

from incident_assistant.evaluation.claim_extractor import (
    ExtractedClaim,
)


class ThreeRoleReadinessError(ValueError):
    """Kaydedilmiş raporun ön koşulları geçersiz."""


@dataclass(frozen=True)
class ReadinessFinding:
    claim_id: str
    code: str
    explanation: str
    claim: str


@dataclass(frozen=True)
class ThreeRoleReadinessResult:
    architecture: str
    finding_count: int
    source_count: int
    warnings: tuple[ReadinessFinding, ...]

    @property
    def status(self) -> str:
        return "REVIEW" if self.warnings else "READY"

    @property
    def warning_count(self) -> int:
        return len(self.warnings)


# Yalnızca açıkça tanıdığımız belirli belirsiz
# yokluk ifadelerini işaretliyoruz.
#
# Bu bir LLM sınıflandırıcısı değildir.
# Eşleşmeyen metinler otomatik olarak güvenli
# veya doğrulanmış kabul edilmez.
AMBIGUOUS_ABSENCE_PATTERNS = (
    re.compile(
        r"\bkayıtlarda\s+hata\s+"
        r"(?:ayrıntısı|detayı|detayları)\s+"
        r"(?:bulunmuyor|yoktur|yok)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:logs|records)\s+(?:contain|have)\s+"
        r"no\s+(?:error|diagnostic)\s+details\b",
        re.IGNORECASE,
    ),
)


def assess_three_role_readiness(
    architecture: str,
    parents: list[ExtractedClaim],
    sources: dict[str, dict],
) -> ThreeRoleReadinessResult:
    """Kaydedilmiş raporu API çağrısı olmadan inceler.

    Yapısal hatalarda exception üretir.
    Belirli potansiyel kapsam risklerinde REVIEW üretir.
    READY, nihai doğrulama onayı değildir.
    """

    if architecture not in (
        "single_agent",
        "multi_agent",
    ):
        raise ThreeRoleReadinessError(
            "Unknown architecture"
        )

    if not parents:
        raise ThreeRoleReadinessError(
            "No saved findings available"
        )

    if not isinstance(sources, dict):
        raise ThreeRoleReadinessError(
            "Invalid evidence collection"
        )

    seen_ids = set()
    referenced_sources = set()
    warnings = []

    for parent in parents:
        if (
            not isinstance(parent.claim_id, str)
            or not parent.claim_id.strip()
            or parent.claim_id in seen_ids
        ):
            raise ThreeRoleReadinessError(
                "Duplicate or invalid parent claim ID"
            )

        seen_ids.add(parent.claim_id)

        if (
            not isinstance(parent.claim, str)
            or not parent.claim.strip()
        ):
            raise ThreeRoleReadinessError(
                f"Empty parent claim: {parent.claim_id}"
            )

        if (
            not parent.source_ids
            or len(parent.source_ids)
            != len(set(parent.source_ids))
        ):
            raise ThreeRoleReadinessError(
                f"Invalid parent sources: {parent.claim_id}"
            )

        for source_id in parent.source_ids:
            if source_id not in sources:
                raise ThreeRoleReadinessError(
                    f"Missing evidence source: {source_id}"
                )

            if not isinstance(sources[source_id], dict):
                raise ThreeRoleReadinessError(
                    f"Invalid evidence source: {source_id}"
                )

            referenced_sources.add(source_id)

        if any(
            pattern.search(parent.claim)
            for pattern in AMBIGUOUS_ABSENCE_PATTERNS
        ):
            warnings.append(
                ReadinessFinding(
                    claim_id=parent.claim_id,
                    code="POTENTIAL_AMBIGUOUS_ABSENCE",
                    explanation=(
                        "A possible record-absence claim "
                        "needs explicit source and target scope."
                    ),
                    claim=parent.claim,
                )
            )

    return ThreeRoleReadinessResult(
        architecture=architecture,
        finding_count=len(parents),
        source_count=len(referenced_sources),
        warnings=tuple(warnings),
    )
