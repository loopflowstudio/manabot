"""Collect reproducible admission evidence and apply a pure review rule."""

from typing import Literal

from pydantic import PositiveInt

from manabot.infra.identity import StrictModel
from manabot.tactics.choices import ChoiceError, PlayedAction
from manabot.tactics.ladder import RANDOM_CEILING, Ladder, SolveCount, run_ladder
from manabot.tactics.play import OpeningMainSkipped, deck_issues, matchup, suite_format
from manabot.tactics.position import Position
from manabot.tactics.proof import NODE_LIMIT, Proof, ProofCode, prove
import managym

ReasonCode = (
    Literal[
        "build_error",
        "illegal_choice",
        "ambiguous_choice",
        "ladder_failed",
        "seed_dependent",
        "too_easy",
    ]
    | ProofCode
)
FATAL = frozenset(
    {"build_error", "illegal_choice", "ambiguous_choice", "win_failed", "ladder_failed"}
)
DEAL_COUNT = 8
OPENING_SEED_LIMIT = 256


class Reason(StrictModel):
    code: ReasonCode
    seed: int | None = None
    line: tuple[PlayedAction, ...] = ()
    trap: int | None = None
    message: str | None = None
    rate: SolveCount | None = None


class Validation(StrictModel):
    proofs: tuple[Proof, ...] = ()
    skipped_openings: tuple[int, ...] = ()
    ladder: Ladder | None = None
    errors: tuple[Reason, ...] = ()

    @property
    def seeds(self) -> tuple[int, ...]:
        return tuple(proof.seed for proof in self.proofs)


class Verdict(StrictModel):
    decision: Literal["accept", "modify", "abandon"]
    reasons: tuple[Reason, ...]


def validation_error(error: Exception, seed: int | None = None) -> Reason:
    code: ReasonCode = "build_error"
    if isinstance(error, ChoiceError):
        code = "ambiguous_choice" if error.ambiguous else "illegal_choice"
    return Reason(code=code, seed=seed, message=str(error))


def prove_deals(
    position: Position,
    setup: managym.GameSetup,
    *,
    node_limit: int,
    first: Proof | None = None,
    remaining_nodes: int | None = None,
) -> Validation:
    """Prove the suite's reached deals, optionally confirming a first clean proof."""
    proofs = [first] if first is not None else []
    skipped: list[int] = []
    errors: list[Reason] = []
    deals = 1 if first is not None and first.draws_possible is False else DEAL_COUNT
    start = first.seed + 1 if first is not None else 0
    for seed in range(start, OPENING_SEED_LIMIT):
        if len(proofs) == deals:
            break
        limit = node_limit
        if remaining_nodes is not None:
            limit = min(limit, remaining_nodes // (deals - len(proofs)))
            if limit < 1:
                errors.append(Reason(code="adversary_incomplete", seed=seed))
                break
        try:
            proof = prove(
                position,
                seed,
                setup=setup,
                node_limit=limit,
                check_draws=not proofs,
            )
        except OpeningMainSkipped:
            skipped.append(seed)
            continue
        except (ValueError, managym.AgentError) as error:
            errors.append(validation_error(error, seed))
            break
        proofs.append(proof)
        if remaining_nodes is not None:
            remaining_nodes -= proof.nodes
        if first is None and len(proofs) == 1 and proof.draws_possible is False:
            deals = 1
        if proof.failures and (
            first is not None
            or any(failure.code == "win_failed" for failure in proof.failures)
        ):
            break
    else:
        if len(proofs) < deals:
            errors.append(
                Reason(
                    code="build_error",
                    message=f"only {len(proofs)} of {deals} deals reached the injection point "
                    f"in the first {OPENING_SEED_LIMIT} seeds",
                )
            )

    return Validation(
        proofs=tuple(proofs),
        skipped_openings=tuple(skipped),
        errors=tuple(errors),
    )


def validate(
    position: Position,
    *,
    node_limit: int = NODE_LIMIT,
    deck_format: managym.format.Limited | None = None,
) -> Validation:
    rules = suite_format() if deck_format is None else deck_format
    if issues := deck_issues(position, rules):
        return Validation(
            errors=tuple(Reason(code="build_error", message=issue) for issue in issues)
        )
    try:
        setup = matchup(position)
    except (ValueError, managym.AgentError) as error:
        return Validation(errors=(validation_error(error),))
    validation = prove_deals(position, setup, node_limit=node_limit)
    if validation.errors or any(
        failure.code == "win_failed"
        for proof in validation.proofs
        for failure in proof.failures
    ):
        return validation
    try:
        ladder = run_ladder(position, setup, validation.seeds, rules)
    except ChoiceError as error:
        return validation.model_copy(update={"errors": (validation_error(error),)})
    except (ValueError, managym.AgentError) as error:
        reason = Reason(code="ladder_failed", message=str(error))
        return validation.model_copy(update={"errors": (reason,)})
    return validation.model_copy(update={"ladder": ladder})


def review(
    validation: Validation, attempt: PositiveInt = 1, max_attempts: PositiveInt = 3
) -> Verdict:
    """Return a disposition for the evidence, independent of files or engines."""
    if attempt < 1 or max_attempts < 1:
        raise ValueError("attempt and max_attempts must be positive")
    reasons = [
        *validation.errors,
        *(
            Reason(
                code=failure.code, seed=proof.seed, line=failure.line, trap=failure.trap
            )
            for proof in validation.proofs
            for failure in proof.failures
        ),
    ]
    signatures = {
        frozenset((failure.code, failure.trap) for failure in proof.failures)
        for proof in validation.proofs
    }
    if len(signatures) > 1:
        reasons.append(
            Reason(
                code="seed_dependent",
                message=f"proof outcomes differ across deal seeds {list(validation.seeds)}",
            )
        )
    if validation.ladder is not None:
        random = validation.ladder.random
        if random.rate > RANDOM_CEILING:
            reasons.append(Reason(code="too_easy", rate=random))
    if not reasons and (
        validation.ladder is None
        or not validation.proofs
        or len(validation.proofs)
        != (1 if validation.proofs[0].draws_possible is False else DEAL_COUNT)
    ):
        reasons.append(
            Reason(code="ladder_failed", message="incomplete admission evidence")
        )

    if not reasons:
        return Verdict(decision="accept", reasons=())
    abandon = attempt >= max_attempts or any(reason.code in FATAL for reason in reasons)
    return Verdict(decision="abandon" if abandon else "modify", reasons=tuple(reasons))
