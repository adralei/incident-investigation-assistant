
import json
import os
import tempfile
from datetime import datetime, timezone
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field

from incident_assistant.core.paths import PROJECT_ROOT
from incident_assistant.evaluation.claim_scorecard import (
    ClaimScorecard,
    build_claim_scorecard,
)
from incident_assistant.evaluation.report_claim_judge import (
    ReportClaimResult,
)


DEFAULT_EVALUATION_DIR = PROJECT_ROOT / "evals" / "results"

ALLOWED_ARCHITECTURES = {
    "single_agent",
    "multi_agent",
}


class SavedClaimEvaluation(BaseModel):
    """Kaydedilmiş bir agent değerlendirmesi."""

    model_config = ConfigDict(
        extra="forbid",
        strict=True,
    )

    architecture: str = Field(min_length=1)
    model: str = Field(min_length=1)
    evaluated_at: datetime
    results: list[ReportClaimResult]
    scorecard: ClaimScorecard


def validate_architecture(architecture: str) -> None:
    if architecture not in ALLOWED_ARCHITECTURES:
        raise ValueError("Unknown architecture")


def save_claim_evaluation(
    architecture: str,
    model: str,
    results: list[ReportClaimResult],
    output_dir: Path | None = None,
) -> Path:
    """Değerlendirme ve scorecard sonucunu JSON olarak kaydeder."""

    validate_architecture(architecture)

    evaluation = SavedClaimEvaluation(
        architecture=architecture,
        model=model,
        evaluated_at=datetime.now(timezone.utc),
        results=[
            result.model_dump()
            for result in results
        ],
        scorecard=build_claim_scorecard(results),
    )

    target_dir = (
        output_dir
        if output_dir is not None
        else DEFAULT_EVALUATION_DIR
    )

    target_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    target_file = (
        target_dir / f"{architecture}_evaluation.json"
    )

    # Önce geçici dosyaya yaz.
    # Yazma tamamlandığında hedef dosyayla değiştir.
    temp_path = None

    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=target_dir,
            suffix=".tmp",
            delete=False,
        ) as temp_file:
            temp_path = Path(temp_file.name)
            temp_file.write(
                evaluation.model_dump_json(indent=2)
            )

        os.replace(temp_path, target_file)

    finally:
        if temp_path is not None:
            temp_path.unlink(missing_ok=True)

    return target_file


def load_claim_evaluation(
    architecture: str,
    output_dir: Path | None = None,
) -> SavedClaimEvaluation:
    """Kaydedilmiş değerlendirmeyi doğrulayarak yükler."""

    validate_architecture(architecture)

    target_dir = (
        output_dir
        if output_dir is not None
        else DEFAULT_EVALUATION_DIR
    )

    target_file = (
        target_dir / f"{architecture}_evaluation.json"
    )

    evaluation = SavedClaimEvaluation.model_validate_json(
        target_file.read_text(encoding="utf-8")
    )

    if evaluation.architecture != architecture:
        raise ValueError("Evaluation architecture mismatch")

    # Saklanan metriklerin sonuçlarla tutarlı olduğunu kontrol et.
    expected_scorecard = build_claim_scorecard(
        evaluation.results
    )

    if evaluation.scorecard != expected_scorecard:
        raise ValueError("Evaluation scorecard mismatch")

    return evaluation
