"""Score retained MEDIUM endpoints on a fixed subset of frontier deals."""

import json
from pathlib import Path

from etude.controller.advance import advance
from etude.controller.experiment import Experiment
from etude.eval.records import CheckpointPlayer, Code, Seating, checkpoint_player
from etude.jobs import EvalJob, ExperimentState
from etude.storage import storage_from_uri

from experiments import tla_frontier as frontier

PANEL = "mtg-609-scene-medium-endpoints"
PROTOCOL = frontier.PROTOCOL.model_copy(update={"pairs": frontier.PROTOCOL.pairs[:8]})
SEEDS = (40901, 40902)


def policy(state: ExperimentState, job: str, seed: int, update: int) -> CheckpointPlayer:
    run = frontier.one_run(state, job, seed=seed)
    saved = run.checkpoints.at("updates", update).last if run is not None else None
    if saved is None:
        raise ValueError(f"missing retained checkpoint {job}@{seed} u{update}")
    return checkpoint_player(saved.ref)


def eval_jobs(state: ExperimentState) -> list[EvalJob]:
    heuristic = Code(name="heuristic", source=frontier._source(), config=frontier.HEURISTIC)
    v11 = policy(state, "v11-medium", 40902, 50)
    seatings: list[Seating] = []
    evidence = {}

    def add(
        name: str, candidate: CheckpointPlayer, opponent: CheckpointPlayer | Code
    ) -> None:
        pairs = frontier.paired_matchup(name, (candidate, opponent), PANEL, PROTOCOL, seeds="one")
        seatings.extend(pairs)
        evidence[name] = [match.key for pair in pairs for match in pair.matches()]

    for seed in SEEDS:
        early = policy(state, "scene-medium", seed, 50)
        late = policy(state, "scene-medium", seed, 400)
        add(f"{seed} u400 vs own u50", late, early)
        for update, candidate in ((50, early), (400, late)):
            add(f"{seed} u{update} vs heuristic", candidate, heuristic)
            add(f"{seed} u{update} vs v11 u50@40902", candidate, v11)

    match_keys = [key for keys in evidence.values() for key in keys]
    if len(match_keys) != len(set(match_keys)) or any(len(keys) != 8 for keys in evidence.values()):
        raise ValueError("expected eight distinct paired matches per endpoint comparison")
    output = Path(".runs/mtg-609-r9")
    output.mkdir(parents=True, exist_ok=True)
    (output / "match-keys.json").write_text(json.dumps(evidence, indent=2) + "\n")
    return frontier.evaluation_jobs(PANEL, frontier.environment(PROTOCOL, name=PANEL), seatings)


if __name__ == "__main__":
    advance(
        Experiment(name=frontier.MEDIUM_INPUT_COMPARISON, eval=eval_jobs, file=Path(__file__)),
        source=storage_from_uri("r2://manabot/jobs"),
        scoped=True,
    )
