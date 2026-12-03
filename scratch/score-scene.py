"""Score retained MEDIUM endpoints on a fixed subset of frontier deals."""

from argparse import ArgumentParser
from collections import Counter
import json
from pathlib import Path

from etude.controller.advance import advance
from etude.controller.experiment import Experiment
from etude.eval.records import CheckpointPlayer, Code, Seating, checkpoint_player
from etude.jobs import EvalJob, ExperimentState
from etude.storage import storage_from_uri
import numpy as np
from pydantic import TypeAdapter

from experiments import tla_frontier as frontier
from manabot.eval.results import EvaluationRow, bootstrap_mean_interval
from manabot.eval.tla_trophy_deals import trophy_heuristic
from manabot.sim.heuristic import HEURISTIC_VERSION

PANEL = "mtg-609-scene-medium-endpoints"
PROTOCOL = frontier.PROTOCOL.model_copy(update={"pairs": frontier.PROTOCOL.pairs[:8]})
SEEDS = (40901, 40902)
OUTPUT = Path(".runs/mtg-609-r9")
MATCH_KEYS = OUTPUT / "match-keys.json"


def policy(
    state: ExperimentState, job: str, seed: int, update: int
) -> CheckpointPlayer:
    run = frontier.one_run(state, job, seed=seed)
    saved = run.checkpoints.at("updates", update).last if run is not None else None
    if saved is None:
        raise ValueError(f"missing retained checkpoint {job}@{seed} u{update}")
    return checkpoint_player(saved.ref)


def eval_jobs(state: ExperimentState) -> list[EvalJob]:
    heuristic = trophy_heuristic(HEURISTIC_VERSION)
    v11 = policy(state, "v11-medium", 40902, 50)
    seatings: list[Seating] = []
    evidence: dict[str, list[str]] = {}

    def add(
        name: str, candidate: CheckpointPlayer, opponent: CheckpointPlayer | Code
    ) -> None:
        pairs = frontier.paired_matchup(
            name, (candidate, opponent), PANEL, PROTOCOL, seeds="one"
        )
        seatings.extend(pairs)
        evidence[name] = [match.key for pair in pairs for match in pair.matches()]

    for seed in SEEDS:
        early = policy(state, "scene-medium", seed, 50)
        late = policy(state, "scene-medium", seed, 400)
        add(f"{seed} u400 vs own u50", late, early)
        for update, candidate in ((50, early), (400, late)):
            add(
                f"{seed} u{update} vs heuristic {HEURISTIC_VERSION}",
                candidate,
                heuristic,
            )
            add(f"{seed} u{update} vs v11 u50@40902", candidate, v11)

    match_keys = [key for keys in evidence.values() for key in keys]
    if len(match_keys) != len(set(match_keys)) or any(
        len(keys) != 8 for keys in evidence.values()
    ):
        raise ValueError(
            "expected eight distinct paired matches per endpoint comparison"
        )
    OUTPUT.mkdir(parents=True, exist_ok=True)
    MATCH_KEYS.write_text(json.dumps(evidence, indent=2) + "\n")
    return frontier.evaluation_jobs(
        PANEL, frontier.environment(PROTOCOL, name=PANEL), seatings
    )


def summarize() -> None:
    """Count only replay-verified outcomes and resample complete deals as blocks."""
    comparisons = TypeAdapter(dict[str, list[str]]).validate_json(
        MATCH_KEYS.read_bytes()
    )
    decode = TypeAdapter(list[EvaluationRow])
    deals = len(PROTOCOL.pairs)
    indices = np.random.default_rng(PROTOCOL.bootstrap_seed).integers(
        0, deals, (2000, deals)
    )
    result: dict[str, dict[str, object]] = {}
    for name, keys in comparisons.items():
        wins = draws = losses = attempted = replayed = decisions = dropped = 0
        errors: Counter[str] = Counter()
        scores = []
        for pair, key in zip(PROTOCOL.pairs, keys, strict=True):
            path = OUTPUT / "output" / "arena" / key / "rows.json"
            rows = decode.validate_json(path.read_bytes()) if path.exists() else []
            if len({row.leg for row in rows}) != len(rows) or any(
                row.deal_seed != pair.deal
                or row.leg not in range(frontier.GAMES_PER_PAIR)
                or (row.player_a, row.player_b) != ("candidate", "opponent")
                for row in rows
            ):
                raise ValueError(f"rows do not match declared deal {pair.deal}: {path}")
            attempted += len(rows)
            leg_scores = []
            for row in rows:
                replayed += row.replay_passed
                if counts := row.policy_action_counts:
                    decisions += counts.decisions
                    dropped += counts.dropped_actions
                if row.valid and row.score_a is not None:
                    leg_scores.append(row.score_a)
                    wins += row.score_a == 1
                    draws += row.score_a == 0.5
                    losses += row.score_a == 0
                else:
                    errors[row.failure or "invalid result"] += 1
            if len(leg_scores) == frontier.GAMES_PER_PAIR:
                scores.append(sum(leg_scores) / len(leg_scores))
        result[name] = {
            "scheduled": deals * frontier.GAMES_PER_PAIR,
            "attempted": attempted,
            "replayed": replayed,
            "wins_draws_losses": [wins, draws, losses],
            "complete_deals": len(scores),
            "score": bootstrap_mean_interval(scores, indices).model_dump()
            if len(scores) == deals
            else None,
            "decisions": decisions,
            "dropped_actions": dropped,
            "errors": dict(errors),
        }
    print(json.dumps(result, indent=2))


def main() -> None:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--summarize", action="store_true")
    args = parser.parse_args()
    if args.summarize:
        summarize()
        return
    advance(
        Experiment(
            name=frontier.MEDIUM_INPUT_COMPARISON, eval=eval_jobs, file=Path(__file__)
        ),
        source=storage_from_uri("r2://manabot/jobs"),
        scoped=True,
    )


if __name__ == "__main__":
    main()
