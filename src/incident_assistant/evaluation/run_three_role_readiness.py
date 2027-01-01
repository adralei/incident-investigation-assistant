
import argparse

from incident_assistant.evaluation.extract_saved_claims import (
    extract_saved_claims,
)
from incident_assistant.evidence.evidence_support import (
    collect_evidence_records,
)
from incident_assistant.evaluation.three_role_readiness import (
    assess_three_role_readiness,
)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Inspect saved incident findings for "
            "Three-Role evaluation readiness."
        )
    )

    parser.add_argument(
        "--architecture",
        required=True,
        choices=("single_agent", "multi_agent"),
    )

    args = parser.parse_args(argv)

    print("=== THREE-ROLE OFFLINE READINESS ===")
    print("Architecture:", args.architecture)
    print("API calls: none")

    try:
        parents = extract_saved_claims(
            args.architecture
        )

        sources = collect_evidence_records()

        result = assess_three_role_readiness(
            args.architecture,
            parents,
            sources,
        )

    except (ValueError, OSError) as error:
        print("\nReadiness check failed:")
        print(type(error).__name__, error)
        return 1

    print("\n=== REPORT SUMMARY ===")
    print("Findings:", result.finding_count)
    print("Referenced sources:", result.source_count)
    print("Warnings:", result.warning_count)

    for warning in result.warnings:
        print("\n=== READINESS WARNING ===")
        print("Finding:", warning.claim_id)
        print("Code:", warning.code)
        print("Claim:", warning.claim)
        print("Reason:", warning.explanation)

    print("\n=== READINESS STATUS ===")
    print(result.status)

    if result.warnings:
        print(
            "Potential scope issues require review "
            "before a paid evaluation."
        )
        return 2

    print(
        "No configured risks detected. "
        "Final LLM verification is still required."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
