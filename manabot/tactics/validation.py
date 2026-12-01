"""Collect reproducible admission evidence and apply a pure review rule."""

from collections import Counter
from collections.abc import Sequence
from contextlib import nullcontext
from typing import Literal

from pydantic import PositiveInt

from manabot.infra.identity import StrictModel
from manabot.tactics.choices import ChoiceError, PlayedAction
from manabot.tactics.ladder import RANDOM_CEILING, Ladder, SolveCount, run_ladder
from manabot.tactics.play import OpeningMainSkipped, deck_issues, matchup, suite_format
from manabot.tactics.position import Position
from manabot.tactics.proof import (
    NODE_LIMIT,
    NodeBudget,
    NodeLimit,
    Proof,
    ProofCode,
    prove,
)
import managym

ReasonCode = (
    Literal[
        "build_error",
        "illegal_choice",
        "ambiguous_choice",
        "ladder_failed",
        "hidden_villain_card",
        "nonuniform_library",
        "seed_dependent",
        "too_easy",
    ]
    | ProofCode
)
FATAL = frozenset(
    {
        "build_error",
        "hidden_villain_card",
        "nonuniform_library",
        "illegal_choice",
        "ambiguous_choice",
        "win_failed",
        "ladder_failed",
    }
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
    required_deals: PositiveInt = 1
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


def construction_errors(position: Position) -> tuple[Reason, ...]:
    if position.setup.villain.hand:
        return (
            Reason(
                code="hidden_villain_card",
                message="villain must start with an empty hand",
            ),
        )
    errors: list[Reason] = []
    basics = set(managym.format.Limited.basic_cards())
    for side, deck, seat in (
        ("hero", position.decks.hero, position.setup.hero),
        ("villain", position.decks.villain, position.setup.villain),
    ):
        counts = Counter(deck)
        counts.subtract(seat.hand)
        counts.subtract(perm.name for perm in seat.battlefield if perm.name is not None)
        missing = sorted(name for name, count in counts.items() if count < 0)
        if missing:
            errors.append(
                Reason(
                    code="build_error",
                    message=f"{side} deck lacks copies for setup: {', '.join(missing)}",
                )
            )
            continue
        filler = +counts
        if len(filler) != 1 or not filler.keys() <= basics:
            errors.append(
                Reason(
                    code="nonuniform_library",
                    message=f"{side} library must contain one basic land type, got {dict(sorted(filler.items()))}",
                )
            )
    return tuple(errors)


def required_deals(proofs: Sequence[Proof], *, reconstructed: bool) -> int:
    """A reconstruction whose first deal reads a library must hold on more deals."""
    if reconstructed and proofs and proofs[0].library_accessed:
        return DEAL_COUNT
    return 1


def prove_deals(
    position: Position,
    setup: managym.GameSetup,
    *,
    node_limit: int = NODE_LIMIT,
    reconstructed: bool,
    first_proof: Proof | None = None,
    budget: NodeBudget | None = None,
) -> Validation:
    """Confirm library-sensitive reconstructions, reusing an existing proof if given."""
    proofs = [] if first_proof is None else [first_proof]
    start_seed = 0 if first_proof is None else first_proof.seed + 1
    skipped: list[int] = []
    errors: list[Reason] = []
    for seed in range(start_seed, OPENING_SEED_LIMIT):
        deals = required_deals(proofs, reconstructed=reconstructed)
        if len(proofs) == deals:
            break
        limit = node_limit
        if budget is not None:
            limit = min(limit, budget.remaining // (deals - len(proofs)))
            if not limit:
                errors.append(Reason(code="adversary_incomplete", seed=seed))
                break
        allowance = (
            nullcontext(NodeBudget(limit)) if budget is None else budget.reserve(limit)
        )
        try:
            with allowance as control:
                proof = prove(position, seed, setup=setup, budget=control)
        except OpeningMainSkipped:
            skipped.append(seed)
            continue
        except (ValueError, managym.AgentError) as error:
            errors.append(validation_error(error, seed))
            break
        proofs.append(proof)
        if any(
            failure.code in ("win_failed", "adversary_incomplete")
            for failure in proof.failures
        ):
            break
    else:
        if len(proofs) < (deals := required_deals(proofs, reconstructed=reconstructed)):
            errors.append(
                Reason(
                    code="build_error",
                    message=f"only {len(proofs)} of {deals} deals reached the injection point "
                    f"in the first {OPENING_SEED_LIMIT} seeds",
                )
            )
    return Validation(
        proofs=tuple(proofs),
        required_deals=required_deals(proofs, reconstructed=reconstructed),
        skipped_openings=tuple(skipped),
        errors=tuple(errors),
    )


def validate(
    position: Position,
    *,
    node_limit: int = NODE_LIMIT,
    deck_format: managym.format.Limited | None = None,
    mode: Literal["authored", "reconstructed"] = "authored",
) -> Validation:
    """Check authored construction or confirm library-sensitive reconstructions."""
    if mode == "reconstructed" and deck_format is None:
        raise ValueError("reconstructed validation requires deck_format")

    rules = deck_format if deck_format is not None else suite_format(tla=False)
    if issues := deck_issues(position, rules):
        return Validation(
            errors=tuple(Reason(code="build_error", message=issue) for issue in issues)
        )
    if mode == "authored":
        if errors := construction_errors(position):
            return Validation(errors=errors)
        if deck_format is None:
            tla = suite_format(tla=True)
            if not deck_issues(position, tla):
                rules = tla
    try:
        setup = matchup(position)
    except (ValueError, managym.AgentError) as error:
        return Validation(errors=(validation_error(error),))
    validation = prove_deals(
        position, setup, node_limit=node_limit, reconstructed=mode == "reconstructed"
    )
    if validation.errors or any(proof.failures for proof in validation.proofs):
        return validation
    try:
        ladder = run_ladder(
            position, setup, validation.seeds, rules, node_limit=node_limit
        )
    except NodeLimit:
        reason = Reason(code="adversary_incomplete")
        return validation.model_copy(update={"errors": (reason,)})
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
        or len(validation.proofs) != validation.required_deals
    ):
        reasons.append(
            Reason(code="ladder_failed", message="incomplete admission evidence")
        )

    if not reasons:
        return Verdict(decision="accept", reasons=())
    abandon = attempt >= max_attempts or any(reason.code in FATAL for reason in reasons)
    return Verdict(decision="abandon" if abandon else "modify", reasons=tuple(reasons))
