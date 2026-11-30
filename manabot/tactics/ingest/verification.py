"""Use the tactics suite to check and diagnose completed source lines."""

from collections.abc import Iterator
from dataclasses import replace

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
from manabot.tactics.ladder import RANDOM_CEILING, score_random
from manabot.tactics.play import (
    OpeningMainSkipped,
    Play,
    build_position,
    deck_issues,
    matchup,
    suite_format,
)
from manabot.tactics.position import Line, Position
from manabot.tactics.proof import NODE_LIMIT, NodeLimit, Proof, prove
from manabot.tactics.score import code_solver, score_deal
from manabot.tactics.validation import DEAL_COUNT, OPENING_SEED_LIMIT, prove_deals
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


def ingest_format(position: Position) -> managym.format.Limited:
    return (
        suite_format()
        if position.limited_set is None
        else managym.format.Limited.of_boosters([position.limited_set])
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
        if issues := deck_issues(position, ingest_format(position)):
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
    best_agreement = (False, False)
    remaining = INGEST_PROOF_LIMIT
    try:
        for result in completion(root, position, reference, node_limit=SEARCH_LIMIT):
            agreement = result.agreement(turn.recorded)
            if verdict.position is not None and agreement <= best_agreement:
                continue
            checked, remaining = verify_completion(
                turn.key, gaps, root, position, result, seed, setup, remaining
            )
            if checked.position is not None or (
                verdict.position is None
                and (
                    verdict.status == "replay_inconsistent"
                    or agreement > best_agreement
                )
            ):
                verdict, best_agreement = checked, agreement
            if remaining < 2 or (
                checked.position is not None and agreement == (True, True)
            ):
                break
    except (NodeLimit, RecursionError):
        if verdict.status == "replay_inconsistent":
            return verdict.model_copy(update={"reason": "search_incomplete"})
    except (ValueError, managym.AgentError) as error:
        if verdict.status == "replay_inconsistent":
            return verdict.model_copy(
                update={"reason": "replay_error", "message": str(error)}
            )
    return verdict


def verify_completion(
    key: str,
    gaps: tuple[Gap, ...],
    root: Play,
    position: Position,
    result: Completion,
    seed: int,
    setup: managym.GameSetup,
    remaining: int,
) -> tuple[Verification, int]:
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
        return verdict, remaining

    candidates = tuple(proof_candidates(root, position, result))
    first_reason = None
    for index, candidate in enumerate(candidates):
        # Leave room for a draw probe even on the last cut. Confirmation uses
        # the turn's remaining nodes rather than the first deal's cut limit.
        limit = min(remaining // (len(candidates) - index), remaining * 3 // 4)
        if limit < 1:
            break
        draw_limit = min(max(limit, remaining // 4), remaining - limit)
        try:
            proof = prove(
                candidate,
                seed,
                setup=setup,
                node_limit=limit,
                check_draws=True,
                draw_node_limit=draw_limit,
            )
        except (ValueError, managym.AgentError):
            remaining -= limit + draw_limit
            first_reason = first_reason or "proof_error"
            continue
        remaining -= proof.nodes
        proved = retain_controls(candidate, proof)
        if isinstance(proved, str):
            first_reason = first_reason or proved
            continue

        responses = response_check(proved, proof, setup)
        if responses.outcome == "refuted":
            return verdict.model_copy(
                update={
                    "reason": "refuted",
                    "diagnostics": Diagnostics(responses=responses),
                }
            ), remaining

        seeds = (seed,)
        if proof.draws_possible is not False:
            confirmation = prove_deals(
                proved,
                setup,
                node_limit=NODE_LIMIT,
                first=replace(proof, failures=()),
                remaining_nodes=remaining,
            )
            remaining -= sum(p.nodes for p in confirmation.proofs[1:])
            if confirmation.errors:
                remaining -= remaining // (DEAL_COUNT - len(confirmation.proofs))
            if (
                confirmation.errors
                or len(confirmation.proofs) != DEAL_COUNT
                or any(p.failures for p in confirmation.proofs)
            ):
                first_reason = first_reason or "draw_controls_unconfirmed"
                continue
            seeds = confirmation.seeds
        try:
            random = score_random(proved, setup, seeds)
            if proof.draws_possible is None and random.rate <= RANDOM_CEILING:
                # The offline probe has more nodes and could rule out a draw.
                opening_random = score_random(proved, setup, (seed,))
                if opening_random.rate > RANDOM_CEILING:
                    random = opening_random
            diagnostics = Diagnostics(
                responses=responses,
                random_wins=random.solved,
                random_trials=random.trials,
                random_rate=random.rate,
                heuristic_solved=score_deal(
                    proved, seed, setup, code_solver("heuristic", seed)
                ).solved,
            )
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
            tested_move=len(result.line) - len(proved.win),
            prelude_length=len(proved.prelude),
            trap_lines=proved.traps,
            position=proved,
            diagnostics=diagnostics,
        ), remaining
    if verdict.reason == "no_trap":
        verdict = verdict.model_copy(
            update={"reason": first_reason or "adversary_incomplete"}
        )
    return verdict, remaining
