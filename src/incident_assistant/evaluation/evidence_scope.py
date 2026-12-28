
from dataclasses import dataclass
from typing import Literal


class EvidenceScopeError(ValueError):
    """Kanıt kapsamı veya kayıt bütünlüğü geçersiz."""


DIAGNOSTIC_FIELDS = frozenset({
    "error_details",
    "exception",
    "exception_type",
    "error_type",
    "stack_trace",
    "traceback",
    "root_cause",
})


@dataclass(frozen=True)
class ScopedEvidenceAssessment:
    source_ids: tuple[str, ...]
    scope: Literal["provided_records"]
    checked_fields: tuple[str, ...]
    records_checked: int
    structured_diagnostics_absent: bool


def assess_record_scoped_diagnostics(
    sources: dict[str, dict],
    source_ids: list[str],
    *,
    scope: str = "provided_records",
) -> ScopedEvidenceAssessment:
    """Belirtilen kayıtlarda yapısal hata ayrıntılarını inceler.

    Yalnızca sağlanan kayıtlar hakkında karar verir.
    Sistem genelindeki logların eksiksizliğini varsaymaz.
    Serbest metindeki hata ayrıntılarını analiz etmez.
    """

    if scope != "provided_records":
        raise EvidenceScopeError(
            "Unsupported evidence scope: "
            "only provided_records is allowed"
        )

    if not source_ids:
        raise EvidenceScopeError(
            "Evidence scope cannot be empty"
        )

    if (
        any(
            not isinstance(source_id, str)
            or not source_id.strip()
            for source_id in source_ids
        )
        or len(source_ids) != len(set(source_ids))
    ):
        raise EvidenceScopeError(
            "Invalid or duplicate source IDs"
        )

    checked_records = []

    for source_id in source_ids:
        if source_id not in sources:
            raise EvidenceScopeError(
                f"Missing evidence source: {source_id}"
            )

        record = sources[source_id]

        if not isinstance(record, dict):
            raise EvidenceScopeError(
                f"Invalid evidence record: {source_id}"
            )

        required_fields = (
            "timestamp",
            "status_code",
            "message",
        )

        missing = [
            field
            for field in required_fields
            if field not in record
            or record[field] is None
            or record[field] == ""
        ]

        if missing:
            raise EvidenceScopeError(
                f"Incomplete log record {source_id}: "
                f"{missing}"
            )

        checked_records.append(record)

    # Yalnızca açıkça tanımlanmış yapısal
    # diagnostik alanlarını inceliyoruz.
    #
    # "message" içindeki serbest metin, bu
    # fonksiyon tarafından yorumlanmıyor.
    diagnostic_values_present = any(
        field in record
        and record[field] is not None
        and record[field] != ""
        and record[field] != []
        and record[field] != {}
        for record in checked_records
        for field in DIAGNOSTIC_FIELDS
    )

    return ScopedEvidenceAssessment(
        source_ids=tuple(source_ids),
        scope="provided_records",
        checked_fields=tuple(sorted(DIAGNOSTIC_FIELDS)),
        records_checked=len(checked_records),
        structured_diagnostics_absent=(
            not diagnostic_values_present
        ),
    )


def require_structured_diagnostics_absent(
    assessment: ScopedEvidenceAssessment,
) -> None:
    """Pozitif bir bulgu varsa yokluk iddiasını reddeder."""

    if not assessment.structured_diagnostics_absent:
        raise EvidenceScopeError(
            "Structured diagnostic information "
            "is present in the scoped records"
        )
