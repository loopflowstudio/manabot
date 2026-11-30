"""Use the tactics suite to check and diagnose completed source lines."""

from collections.abc import Iterator

from manabot.tactics.ingest.reconstruct import Catalog, ability_sources, reconstruct
from manabot.tactics.ingest.turn import (
    Diagnostics,
    ExtractedTurn,
    Gap,
    ResponseCheck,
    Verification,
)
from manabot.tactics.ingest.turn_search import (
    Completion,
    RecordedChoices,
    all_villain_responses,
    completion,
    opening_cuts,
)
from manabot.tactics.ladder import RANDOM_TRIALS
from manabot.tactics.play import OpeningMainSkipped, Play, build_position, matchup
from manabot.tactics.position import Line, Position
from manabot.tactics.proof import NodeLimit, Proof, prove
from manabot.tactics.score import code_solver, score_deal
from manabot.tactics.validation import DEAL_COUNT, OPENING_SEED_LIMIT
import managym

SEARCH_LIMIT = 50_000
INGEST_PROOF_LIMIT = 50_000


def proof_candidates(
    root: Play, position: Position, result: Completion
) -> Iterator[Position]:
    yield position.model_copy(
        update={
            "win": result.line,
            "traps": result.traps,
            "tactic_steps": min(map(len, result.traps)),
        }
    )
    # When alternatives earlier in the turn are too numerous, demonstrate
    # the choice from a later stop of the same reconstructed reference.
    by_move: dict[int, list[Line]] = {}
    for trap in result.traps:
        by_move.setdefault(len(trap) - 1, []).append(trap)
    cuts = opening_cuts(root, position, result.trace)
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


def confirm_deals(
    position: Position, seed: int, setup: managym.GameSetup, *, node_limit: int
) -> tuple[bool, int]:
    """Confirm a draw-sensitive control on the rest of the suite's deal sample."""
    remaining = DEAL_COUNT - 1
    spent = 0
    for other_seed in range(seed + 1, OPENING_SEED_LIMIT):
        limit = (node_limit - spent) // remaining
        if limit < 1:
            break
        try:
            proof = prove(position, other_seed, setup=setup, node_limit=limit)
        except OpeningMainSkipped:
            continue
        except (ValueError, managym.AgentError):
            spent += limit
            break
        spent += proof.nodes
        if proof.failures:
            break
        remaining -= 1
        if remaining == 0:
            return True, spent
    return False, spent


def deals(position: Position, setup: managym.GameSetup) -> Iterator[tuple[int, Play]]:
    for seed in range(OPENING_SEED_LIMIT):
        try:
            yield seed, build_position(position, seed, setup)
        except OpeningMainSkipped:
            continue


def response_check(
    position: Position, proof: Proof, setup: managym.GameSetup
) -> ResponseCheck:
    return all_villain_responses(
        build_position(position, proof.seed, setup),
        position,
        proof.win,
        node_limit=SEARCH_LIMIT,
    )


def diagnostics(
    position: Position, proof: Proof, setup: managym.GameSetup
) -> Diagnostics:
    seed = proof.seed
    random_wins = sum(
        score_deal(position, seed, setup, code_solver("random", trial)).solved
        for trial in range(RANDOM_TRIALS)
    )
    return Diagnostics(
        responses=response_check(position, proof, setup),
        random_wins=random_wins,
        random_trials=RANDOM_TRIALS,
        random_rate=random_wins / RANDOM_TRIALS,
        heuristic_solved=score_deal(
            position, seed, setup, code_solver("heuristic", seed)
        ).solved,
    )


def verify_turn(turn: ExtractedTurn, cards: Catalog) -> Verification:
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
    )
    try:
        result = completion(root, position, reference, node_limit=SEARCH_LIMIT)
    except (NodeLimit, RecursionError):
        return verdict.model_copy(update={"reason": "search_incomplete", "seed": seed})
    except (ValueError, managym.AgentError) as error:
        return verdict.model_copy(
            update={"reason": "replay_error", "message": str(error), "seed": seed}
        )
    if result is None:
        return verdict.model_copy(update={"reason": "no_recorded_win", "seed": seed})

    verdict = Verification(
        key=turn.key,
        status="replay_consistent",
        seed=seed,
        gaps=gaps,
        pro_line=result.line,
        trap_lines=result.traps,
    )
    if not result.traps:
        return verdict.model_copy(update={"reason": "no_trap"})

    first_reason = None
    remaining = INGEST_PROOF_LIMIT
    candidates = tuple(proof_candidates(root, position, result))
    for index, candidate in enumerate(candidates):
        # Give early cuts room to prove the tactic while reserving a share
        # for every later cut. Unused nodes carry forward.
        limit = remaining // (len(candidates) - index)
        if limit < 1:
            break
        try:
            proof = prove(
                candidate, seed, setup=setup, node_limit=limit, check_draws=True
            )
        except (ValueError, managym.AgentError):
            remaining -= limit
            first_reason = first_reason or "proof_error"
            continue
        remaining -= proof.nodes
        proved = retain_controls(candidate, proof)
        if isinstance(proved, str):
            first_reason = first_reason or proved
            continue
        if proof.draws_possible:
            confirmed, spent = confirm_deals(
                proved, seed, setup, node_limit=min(limit, remaining)
            )
            remaining -= spent
            if not confirmed:
                first_reason = first_reason or "draw_controls_unconfirmed"
                continue
        return Verification(
            key=turn.key,
            status="verified",
            seed=seed,
            gaps=gaps,
            pro_line=result.line,
            tested_move=len(result.line) - len(proved.win),
            prelude_length=len(proved.prelude),
            trap_lines=proved.traps,
            position=proved,
            diagnostics=diagnostics(proved, proof, setup),
        )
    return verdict.model_copy(update={"reason": first_reason})
