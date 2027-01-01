
from dataclasses import dataclass, field

from incident_assistant.evaluation.atomic_claims import (
    AtomicClaim,
)
from incident_assistant.evaluation.atomic_claim_roles import (
    AtomicClaimRoleBatch,
)
from incident_assistant.evaluation.claim_extractor import (
    ExtractedClaim,
)
from incident_assistant.evaluation.atomic_repair_workflow import (
    run_atomic_repair_workflow,
)
from incident_assistant.evaluation.controlled_source_repair import (
    ControlledRepairError,
    execute_controlled_repair,
)
from incident_assistant.evaluation.repair_diagnostics import (
    describe_unresolved_repairs,
)
from incident_assistant.evaluation.epistemic_claim_validator import (
    validate_epistemic_claims,
)


class LiveRunnerError(ValueError):
    """Gerçek doğrulama runner'ının giriş sözleşmesi bozuldu."""


@dataclass
class LiveRunnerMetrics:
    factual_workflow: object | None = None
    factual_repair: object | None = None
    epistemic_batch: object | None = None
    epistemic_input_tokens: int = 0
    epistemic_output_tokens: int = 0

    @property
    def epistemic_tokens(self) -> int:
        return (
            self.epistemic_input_tokens
            + self.epistemic_output_tokens
        )


@dataclass
class LiveVerificationRunners:
    factual_runner: object
    epistemic_runner: object
    metrics: LiveRunnerMetrics = field(
        default_factory=LiveRunnerMetrics
    )


def _select_parents(
    parents: list[ExtractedClaim],
    atoms: list[AtomicClaim],
) -> list[ExtractedClaim]:
    """Seçili atomların parent'larını orijinal sırayla al."""

    required_ids = {
        atom.parent_claim_id
        for atom in atoms
    }

    selected = [
        parent
        for parent in parents
        if parent.claim_id in required_ids
    ]

    if len(selected) != len(required_ids):
        raise LiveRunnerError(
            "Missing parent for selected verification atoms"
        )

    if len({
        parent.claim_id
        for parent in selected
    }) != len(selected):
        raise LiveRunnerError(
            "Duplicate selected parent IDs"
        )

    return selected


def create_live_verification_runners(
    client,
    roles: AtomicClaimRoleBatch,
) -> LiveVerificationRunners:
    """Mevcut doğrulayıcıları Three-Role callback'lerine bağla.

    Runner'lar oluşturulurken API çağrılmaz.
    API çağrıları yalnızca runner çalıştırıldığında
    gerçekleşir.
    """

    metrics = LiveRunnerMetrics()

    role_map = {
        item.atom_id: item
        for item in roles.roles
    }

    if len(role_map) != len(roles.roles):
        raise LiveRunnerError(
            "Duplicate role assignments"
        )

    def factual_runner(
        parents: list[ExtractedClaim],
        atoms: list[AtomicClaim],
        sources: dict[str, dict],
    ):
        if not atoms:
            raise LiveRunnerError(
                "Factual runner received no atoms"
            )

        selected_parents = _select_parents(
            parents,
            atoms,
        )

        # Factual doğrulama workflow'u mevcut
        # sistemimizden doğrudan kullanılıyor.
        workflow = run_atomic_repair_workflow(
            client,
            selected_parents,
            atoms,
            sources,
        )

        metrics.factual_workflow = workflow

        # Çözülemeyen onarımda kontrolsüz biçimde
        # bir sonraki API aşamasına geçmiyoruz.
        if workflow.unresolved_atom_ids:
            raise ControlledRepairError(
                describe_unresolved_repairs(
                    atoms,
                    workflow,
                )
            )

        repair = execute_controlled_repair(
            client,
            selected_parents,
            atoms,
            workflow,
            sources,
        )

        metrics.factual_repair = repair
        return repair

    def epistemic_runner(
        parents: list[ExtractedClaim],
        atoms: list[AtomicClaim],
        sources: dict[str, dict],
    ):
        if not atoms:
            raise LiveRunnerError(
                "Epistemic runner received no atoms"
            )

        selected_parents = _select_parents(
            parents,
            atoms,
        )

        selected_roles = []

        for atom in atoms:
            role = role_map.get(atom.atom_id)

            if (
                role is None
                or role.parent_claim_id
                != atom.parent_claim_id
                or role.role != "epistemic_caveat"
            ):
                raise LiveRunnerError(
                    "Invalid epistemic role binding: "
                    f"{atom.atom_id}"
                )

            selected_roles.append(role)

        # ÖNEMLİ:
        # Eski iki rollü validator yalnızca
        # epistemic atomları görecek.
        filtered_batch = AtomicClaimRoleBatch(
            roles=selected_roles
        )

        batch, input_tokens, output_tokens = (
            validate_epistemic_claims(
                client,
                selected_parents,
                atoms,
                filtered_batch,
                sources,
            )
        )

        metrics.epistemic_batch = batch
        metrics.epistemic_input_tokens = input_tokens
        metrics.epistemic_output_tokens = output_tokens

        return batch

    return LiveVerificationRunners(
        factual_runner=factual_runner,
        epistemic_runner=epistemic_runner,
        metrics=metrics,
    )
