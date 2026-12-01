"""Collect reproducible admission evidence and apply a pure review rule."""

from dataclasses import replace
from typing import Literal

from pydantic import PositiveInt

from manabot.infra.identity import StrictModel
from manabot.tactics.choices import ChoiceError, PlayedAction
from manabot.tactics.ladder import RANDOM_CEILING, Ladder, SolveCount, run_ladder
from manabot.tactics.play import (
    OpeningMainSkipped,
    deck_issues,
    format_card_names,
    matchup,
)
from manabot.tactics.position import Hand, Position, remaining_cards
from manabot.tactics.proof import (
    NODE_LIMIT,
    NodeLimit,
    Proof,
    ProofCode,
    prove,
    unlisted_card_failure,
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
        "worlds_distinguishable",
        "ladder_failed",
    }
)
OPENING_SEED_LIMIT = 256


class Reason(StrictModel):
    code: ReasonCode
    seed: int | None = None
    line: tuple[PlayedAction, ...] = ()
    trap: int | None = None
    hand: Hand | None = None
    card: str | None = None
    message: str | None = None
    rate: SolveCount | None = None


class Validation(StrictModel):
    proof: Proof | None = None
    skipped_openings: tuple[int, ...] = ()
    ladder: Ladder | None = None
    errors: tuple[Reason, ...] = ()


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
    if issues := deck_issues(position):
        return tuple(Reason(code="build_error", message=issue) for issue in issues)
    errors: list[Reason] = []
    basics = set(managym.format.Limited.basic_cards())
    for side, deck, seat in (
        ("hero", position.decks.hero, position.setup.hero),
        ("villain", position.decks.villain, position.setup.villain),
    ):
        counts = remaining_cards(deck, seat)
        missing = sorted(name for name, count in counts.items() if count < 0)
        if missing:
            errors.append(
                Reason(
                    code="build_error",
                    message=f"{side} deck lacks copies for setup: {', '.join(missing)}",
                )
            )
            continue
        if side == "villain":
            counts.subtract(position.villain_reserve())
        filler = +counts
        if len(filler) != 1 or not filler.keys() <= basics:
            errors.append(
                Reason(
                    code="nonuniform_library",
                    message=f"{side} library must contain one basic land type, got {dict(sorted(filler.items()))}",
                )
            )
    return tuple(errors)


def validate(
    position: Position, *, admit: bool = False, node_limit: int = NODE_LIMIT
) -> Validation:
    if errors := construction_errors(position):
        return Validation(errors=errors)
    try:
        setup = matchup(position)
    except (ValueError, managym.AgentError) as error:
        return Validation(errors=(validation_error(error),))

    skipped: list[int] = []
    for seed in range(OPENING_SEED_LIMIT):
        try:
            proof = prove(position, seed, setup=setup, node_limit=node_limit)
        except OpeningMainSkipped:
            skipped.append(seed)
            continue
        except (ValueError, managym.AgentError) as error:
            return Validation(
                skipped_openings=tuple(skipped), errors=(validation_error(error, seed),)
            )
        if proof.failures:
            return Validation(proof=proof, skipped_openings=tuple(skipped))
        if admit and position.villain_hidden_cards is not None:
            cards = format_card_names(tla=not deck_issues(position, tla=True))
            try:
                failure = unlisted_card_failure(position, proof, cards, node_limit)
            except (ValueError, managym.AgentError) as error:
                return Validation(
                    proof=proof,
                    skipped_openings=tuple(skipped),
                    errors=(validation_error(error, seed),),
                )
            if failure is not None:
                return Validation(
                    proof=replace(proof, failures=(failure,)),
                    skipped_openings=tuple(skipped),
                )
        try:
            ladder = run_ladder(position, setup, seed, node_limit=node_limit)
        except NodeLimit:
            return Validation(
                proof=proof,
                skipped_openings=tuple(skipped),
                errors=(Reason(code="adversary_incomplete", seed=seed),),
            )
        except (ValueError, managym.AgentError) as error:
            return Validation(
                proof=proof,
                skipped_openings=tuple(skipped),
                errors=(Reason(code="ladder_failed", seed=seed, message=str(error)),),
            )
        return Validation(proof=proof, skipped_openings=tuple(skipped), ladder=ladder)
    return Validation(
        skipped_openings=tuple(skipped),
        errors=(
            Reason(
                code="build_error",
                message=f"no deal reached the injection point in the first {OPENING_SEED_LIMIT} seeds",
            ),
        ),
    )


def review(
    validation: Validation, attempt: PositiveInt = 1, max_attempts: PositiveInt = 3
) -> Verdict:
    """Return a disposition for the evidence, independent of files or engines."""
    if attempt < 1 or max_attempts < 1:
        raise ValueError("attempt and max_attempts must be positive")
    reasons = list(validation.errors)
    if (proof := validation.proof) is not None:
        reasons.extend(
            Reason(
                code=failure.code,
                seed=proof.seed,
                line=failure.line,
                trap=failure.trap,
                hand=failure.hand,
                card=failure.card,
            )
            for failure in proof.failures
        )
    if validation.ladder is not None:
        random = validation.ladder.random
        if random.rate > RANDOM_CEILING:
            reasons.append(Reason(code="too_easy", rate=random))
    if not reasons and (validation.ladder is None or validation.proof is None):
        reasons.append(
            Reason(code="ladder_failed", message="incomplete admission evidence")
        )

    if not reasons:
        return Verdict(decision="accept", reasons=())
    abandon = attempt >= max_attempts or any(reason.code in FATAL for reason in reasons)
    return Verdict(decision="abandon" if abandon else "modify", reasons=tuple(reasons))
