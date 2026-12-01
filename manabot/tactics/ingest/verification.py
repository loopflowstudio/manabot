"""Use the tactics suite to check and diagnose completed source lines."""

from collections.abc import Iterator

from manabot.tactics.choices import HERO
from manabot.tactics.ingest.reconstruct import Catalog, ability_sources, reconstruct
from manabot.tactics.ingest.turn import (
    Diagnostics,
    ExtractedTurn,
    Gap,
    Verification,
)
from manabot.tactics.ingest.turn_search import (
    Completion,
    RecordedChoices,
    TacticalKey,
    completion,
    opening_cuts,
)
from manabot.tactics.ladder import RANDOM_CEILING, score_heuristic, score_random
from manabot.tactics.play import (
    OpeningMainSkipped,
    Play,
    build_position,
    deck_issues,
    matchup,
    suite_format,
)
from manabot.tactics.position import Line, Position
from manabot.tactics.proof import (
    NodeBudget,
    NodeLimit,
    Proof,
    prove,
)
from manabot.tactics.validation import OPENING_SEED_LIMIT, prove_deals
import managym

SEARCH_LIMIT = 50_000
COMPLETION_LIMIT = 12
INGEST_PROOF_LIMIT = 50_000


def proof_candidates(
    root: Play, position: Position, result: Completion
) -> Iterator[Position]:
    yield position.model_copy(
        update={
            "win": result.line,
            "traps": result.traps,
            "tactic_steps": sum(
                action.seat == HERO
                for action in result.trace[: min(map(len, result.traps))]
            ),
        }
    )
    # When alternatives earlier in the turn are too numerous, demonstrate
    # the choice from a later stop of the same reconstructed reference.
    by_move: dict[int, list[Line]] = {}
    for trap in result.traps:
        by_move.setdefault(len(trap) - 1, []).append(trap)
    cuts = opening_cuts(root, result.trace)
    for index in sorted((cuts.keys() & by_move.keys()) - {0}):
        yield position.model_copy(
            update={
                "prelude": cuts[index],
                "win": result.line[index:],
                "traps": tuple(trap[index:] for trap in by_move[index]),
                "tactic_steps": 1,
            }
        )


def retain_controls(position: Position, proof: Proof) -> Position | str:
    failed_traps = {
        failure.trap for failure in proof.failures if failure.code == "trap_wins"
    }
    for failure in proof.failures:
        if failure.code != "trap_wins":
            return "cooked" if failure.code == "unintended_line" else failure.code
    traps = tuple(
        line for i, line in enumerate(position.traps) if i not in failed_traps
    )
    if not traps:
        return "no_trap"
    return position.model_copy(update={"traps": traps})


def deals(position: Position, setup: managym.GameSetup) -> Iterator[tuple[int, Play]]:
    for seed in range(OPENING_SEED_LIMIT):
        try:
            yield seed, build_position(position, seed, setup)
        except OpeningMainSkipped:
            continue


def ingest_format(set_code: str | None) -> managym.format.Limited:
    return (
        suite_format(tla=True)
        if set_code is None
        else managym.format.Limited.of_boosters([set_code.lower()])
    )


def verify_turn(turn: ExtractedTurn, cards: Catalog) -> Verification:
    deck_format = ingest_format(turn.limited_set)
    position, gaps = reconstruct(turn, cards)
    if position is None:
        reason = next(gap.detail for gap in gaps if gap.blocking)
        return Verification(key=turn.key, status="rejected", reason=reason, gaps=gaps)

    abilities, ability_gaps = ability_sources(turn, cards, turn.recorded.abilities)
    if ability_gaps:
        return Verification(
            key=turn.key,
            status="rejected",
            reason="missing_mechanic",
            gaps=(*gaps, *ability_gaps),
        )

    verdict = Verification(key=turn.key, status="replay_inconsistent", gaps=gaps)
    try:
        if issues := deck_issues(position, deck_format):
            return verdict.model_copy(
                update={
                    "status": "rejected",
                    "reason": "deck_format",
                    "message": "\n".join(issues),
                }
            )
        setup = matchup(position)
        seed, root = next(deals(position, setup))
    except StopIteration:
        return verdict.model_copy(
            update={"status": "rejected", "reason": "opening_skipped"}
        )
    except (ValueError, managym.AgentError) as error:
        return verdict.model_copy(
            update={
                "status": "rejected",
                "reason": "build_error",
                "message": str(error),
                "gaps": (
                    *gaps,
                    Gap(kind="injection", detail="build_error", blocking=True),
                ),
            }
        )

    reference = RecordedChoices(
        lands=turn.recorded.lands,
        casts=turn.recorded.casts,
        abilities=abilities,
        attackers=turn.recorded.attackers,
        blockers=turn.recorded.blockers,
        variable_creature_targets=frozenset(
            name
            for name in turn.recorded.casts
            if (card := cards.cards.get(name)) is not None
            and any(
                target.spec == "Creature" and target.max_x for target in card.targeting
            )
        ),
    )
    verdict = verdict.model_copy(update={"seed": seed, "reason": "no_recorded_win"})
    completions: dict[TacticalKey, Completion] = {}
    try:
        for result in completion(root, position, reference, node_limit=SEARCH_LIMIT):
            completions.setdefault(result.tactical_key(), result)
            if len(completions) == COMPLETION_LIMIT:
                break
    except (NodeLimit, RecursionError):
        verdict = verdict.model_copy(update={"reason": "search_incomplete"})
    except (ValueError, managym.AgentError) as error:
        verdict = verdict.model_copy(
            update={"reason": "replay_error", "message": str(error)}
        )

    budget = NodeBudget(INGEST_PROOF_LIMIT)
    ranked = sorted(
        completions.values(),
        key=lambda result: result.agreement(turn.recorded),
        reverse=True,
    )
    for result in ranked:
        checked = verify_completion(
            turn.key, gaps, root, position, result, seed, setup, budget
        )
        if checked.position is not None:
            return checked
        if verdict.status == "replay_inconsistent":
            verdict = checked
        if budget.remaining < 2:
            break
    return verdict


def confirm_deals(
    position: Position, proof: Proof, setup: managym.GameSetup, budget: NodeBudget
) -> tuple[int, ...]:
    """Return the confirmed seed sequence, empty if any control could not be proved."""
    validation = prove_deals(
        position, setup, reconstructed=True, first_proof=proof, budget=budget
    )
    # The first proof may include winning traps trimmed by retain_controls.
    if validation.errors or any(proof.failures for proof in validation.proofs[1:]):
        return ()
    return validation.seeds


def verify_completion(
    key: str,
    gaps: tuple[Gap, ...],
    root: Play,
    position: Position,
    result: Completion,
    seed: int,
    setup: managym.GameSetup,
    budget: NodeBudget,
) -> Verification:
    verdict = Verification(
        key=key,
        status="replay_consistent",
        seed=seed,
        gaps=gaps,
        pro_line=result.line,
        trap_lines=result.traps,
        reason="no_trap",
    )
    if not result.traps:
        return verdict

    try:
        candidates = tuple(proof_candidates(root, position, result))
    except (ValueError, managym.AgentError) as error:
        return verdict.model_copy(
            update={"reason": "proof_error", "message": str(error)}
        )
    first_reason = None
    for index, candidate in enumerate(candidates):
        cuts_left = len(candidates) - index
        limit = budget.remaining // cuts_left
        if limit < 1:
            break
        try:
            with budget.reserve(limit) as control:
                proof = prove(candidate, seed, setup=setup, budget=control)
        except NodeLimit:
            first_reason = first_reason or "adversary_incomplete"
            continue
        except (ValueError, managym.AgentError):
            first_reason = first_reason or "proof_error"
            continue
        proved = retain_controls(candidate, proof)
        if isinstance(proved, str):
            # A cut can move past a winning defense on the full reference.
            if proved == "win_failed":
                return verdict.model_copy(update={"reason": proved})
            first_reason = first_reason or proved
            continue

        seeds = confirm_deals(proved, proof, setup, budget)
        if not seeds:
            first_reason = first_reason or "library_controls_unconfirmed"
            continue
        try:
            random = score_random(proved, setup, seeds)
            heuristic = score_heuristic(proved, setup, seeds)
            diagnostics = Diagnostics(
                random_wins=random.solved,
                random_trials=random.trials,
                random_rate=random.rate,
                heuristic_solved=heuristic.solved == heuristic.trials,
            )
        except NodeLimit:
            first_reason = first_reason or "adversary_incomplete"
            continue
        except (ValueError, managym.AgentError):
            first_reason = first_reason or "ladder_failed"
            continue
        if random.rate > RANDOM_CEILING:
            verdict = verdict.model_copy(
                update={"reason": "too_easy", "diagnostics": diagnostics}
            )
            continue
        return Verification(
            key=key,
            status="verified",
            seed=seed,
            gaps=gaps,
            pro_line=result.line,
            tested_move=len(proved.prelude),
            trap_lines=proved.traps,
            position=proved,
            diagnostics=diagnostics,
        )
    if verdict.reason == "no_trap":
        verdict = verdict.model_copy(
            update={"reason": first_reason or "adversary_incomplete"}
        )
    return verdict
