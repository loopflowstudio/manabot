"""Compare critic pooling on paired TLA and FDN deals after credit selection."""

from dataclasses import replace
from decimal import Decimal
from functools import lru_cache
from pathlib import Path
from typing import Literal

from etude.checkpoints import CheckpointRef
from etude.eval.records import (
    Benchmark,
    CheckpointPlayer,
    Environment,
    Match,
    Seating,
    checkpoint_player,
)
from etude.eval.result import Result
from etude.jobs import EvalJob, ExperimentState, TrainingJob
from etude.report import Curve, Matches, Report, Score
import numpy as np

from experiments import fdn_vs_fdn_tla as joint
from manabot.backends import resolve
from manabot.env.match import Match as GameMatch
from manabot.env.observation import encode_policy_batch, shared_space, step_buffers
from manabot.eval.agent_loader import select_device
from manabot.eval.agents import resident_policies
from manabot.eval.tla_control import comparable_time
from manabot.eval.tla_trophy_deals import scoring_sources, trophy_heuristic
from manabot.experiment.setup import machine_setup
from manabot.infra.config import validate_training_model
from manabot.infra.provenance import runtime_fingerprints, source_bundle_sha256
from manabot.policy.spans import ObservationSelection
from manabot.recipes import tla_trophy
from manabot.recipes.tla_trophy_cohort import MEDIUM
from manabot.training.decks import UniformDecks
from manabot.training.learning import DampedPolicyLearning
from manabot.training.loops.self_play import SelfPlay
from manabot.training.panels import ML, PERF
from manabot.training.report import head_to_head
import managym

type Readout = Literal["masked_mean", "attention_readout", "value_token"]
ARMS: tuple[Readout, ...] = ("masked_mean", "attention_readout", "value_token")
SEEDS = (56701, 56702)
DEALS = range(192, 224)
PRESET = replace(MEDIUM, seeds=SEEDS, max_usd=Decimal("4.00"))
# Commit the credit fields selected by MTG-566 and MTG-572 before declaring training.
SELECTED_CREDIT: dict[str, object] | None = None


class Config(tla_trophy.Config):
    readout: Readout
    credit: dict[str, object]


def settings(config: Config) -> SelfPlay:
    base = tla_trophy.settings(config)
    tla = base.deck_source
    fdn = joint.training_deck_source(("fdn",))
    roster = UniformDecks(
        decks=(*tla.decks, *fdn.decks),
        entry_ids=tuple(f"tla:{entry}" for entry in tla.entry_ids) + fdn.entry_ids,
        sampling="uniform-independent-v1",
        group_sizes=(len(tla.decks), len(fdn.decks)),
        decklists="closed",
    )
    learning = DampedPolicyLearning.model_validate(
        {
            **base.learning.model_dump(),
            **config.credit,
            "kickstart": tla_trophy.kickstart(config.updates // 2 or 1),
        }
    )
    model = validate_training_model(
        base.model.model_copy(update={"value_aggregation": config.readout})
    )
    return base.model_copy(
        update={"model": model, "learning": learning, "deck_source": roster}
    )


def train(config: Config) -> None:
    tla_trophy.train_settings(settings(config), config)


def training_jobs(
    revision: str | None = None, stage: Literal["train", "evaluate"] = "train"
) -> list[TrainingJob]:
    if stage == "evaluate" or SELECTED_CREDIT is None:
        return []
    return [
        tla_trophy.training_job(
            arm,
            preset=PRESET,
            train=train,
            config=tla_trophy.preset_config(
                PRESET, Config, readout=arm, credit=SELECTED_CREDIT
            ),
            smoke=tla_trophy.smoke_config(Config, readout=arm, credit=SELECTED_CREDIT),
            inputs=(joint.corpus_input("fdn"), tla_trophy.teacher_input()),
            revision=revision,
        )
        for arm in ARMS
    ]


def timed_pair(left: list[CheckpointRef], right: list[CheckpointRef]):
    """Use the nearest saved policies to the earlier u800 active-time endpoint."""
    if not all(line[-1].at.get("training_seconds", 0) > 0 for line in (left, right)):
        return None
    target = min(line[-1].at["training_seconds"] for line in (left, right))
    pair = tuple(
        min(
            (c for c in line if c.at.get("training_seconds", 0) > 0),
            key=lambda c: abs(c.at["training_seconds"] - target),
        )
        for line in (left, right)
    )
    return pair if comparable_time(*(c.at["training_seconds"] for c in pair)) else None


def eval_jobs(state: ExperimentState) -> list[EvalJob]:
    lines = {
        (line.job, line.seed): [
            c
            for c in line.checkpoints
            if c.at.get("updates") in PRESET.checkpoint_updates
        ]
        for line in state.lines
        if line.role == "policy" and line.job in ARMS and line.seed in SEEDS
    }
    jobs = []
    for pop in joint.POPULATIONS:
        play_seats, probe_seats = [], []

        def seat(target, name, first, second):
            target.extend(
                Seating(
                    name=f"{pop}-{name}-{index}",
                    players=(checkpoint_player(first), second),
                    config=joint.held_out_deal(pop, index).model_dump(mode="json"),
                    games=1,
                    seeds="one",
                    tags=(f"{pop}-{name}",),
                )
                for index in DEALS
            )

        for seed in SEEDS:
            control = lines.get(("masked_mean", seed), [])
            for arm in ARMS:
                line = lines.get((arm, seed), [])
                if not line or line[-1].at["updates"] != PRESET.updates:
                    continue
                end = line[-1]
                heuristic = trophy_heuristic("native-v4")
                seat(play_seats, f"heuristic-{arm}-{seed}", end, heuristic)
                seat(probe_seats, f"value-{arm}-{seed}", end, joint.TEACHER_PLAYER)
                if (
                    arm == "masked_mean"
                    or not control
                    or control[-1].at["updates"] != PRESET.updates
                ):
                    continue
                seat(
                    play_seats,
                    f"updates-{arm}-{seed}",
                    end,
                    checkpoint_player(control[-1]),
                )
                if pair := timed_pair(line, control):
                    for timed_arm, cp in zip((arm, "masked_mean"), pair, strict=True):
                        seat(
                            play_seats,
                            f"heuristic-time-{arm}-{timed_arm}-{seed}",
                            cp,
                            heuristic,
                        )
                    seat(
                        play_seats,
                        f"time-{arm}-{seed}",
                        pair[0],
                        checkpoint_player(pair[1]),
                    )

        for name, seats, runner in (
            ("strength", play_seats, {"play_batch": joint.play_batch}),
            ("calibration", probe_seats, {"play": calibration}),
        ):
            if seats:
                pools = joint.corpus_input(pop)
                jobs.append(
                    EvalJob(
                        tournament=Benchmark(
                            name=f"readout-{pop}-{name}",
                            environment=probe_environment(pop, name),
                            seatings=tuple(seats),
                        ),
                        inputs=(pools,),
                        setup=machine_setup(" --extra artifacts --extra evaluation"),
                        extras=("artifacts", "evaluation"),
                        max_hours=20,
                        **runner,
                    )
                )
    return jobs


def probe_environment(pop: joint.Population, name: str) -> Environment:
    return Environment(
        name=f"readout-{pop}-{name}",
        files=scorer_digest(),
        config={
            "corpus": joint.corpus_input(pop).sha256,
            "cards": managym.world_identity()["card_digest"],
        },
    )


@lru_cache(maxsize=1)
def scorer_digest():
    return source_bundle_sha256(
        [*scoring_sources(), Path(joint.__file__), Path(__file__)]
    )


@lru_cache(maxsize=2)
def probe_model(path: Path, digest: str, device: str):
    """Cache the two verified checkpoints used by each calibration match."""
    backend = resolve("mlx" if device == "mlx" else "torch", precision="float32")
    model, space = backend.load_policy(path, bucketed_shapes=True)
    model.to("gpu" if device == "mlx" else device)
    model.eval()
    return model, space


def rollout_scores(teacher, space, snapshot, setup, seed):
    """Sample 32 terminal scores conditional on both hands and this continuation policy."""
    count = 32
    env = managym.VectorEnv(count, seed=seed, skip_trivial=True)
    buffers = step_buffers(count)
    env.set_observation_layout(buffers, space.layout, space.config.action_overflow)
    env.reset_all_into_buffers(setup)
    env.load_slots_into_buffers(
        [
            managym.SlotLoad.snapshot(
                i, snapshot, managym.RestoreOptions.shuffle_libraries(seed + i)
            )
            for i in range(count)
        ]
    )
    scores = np.full(count, np.nan)
    rng = np.random.default_rng(seed)
    for _ in range(40_000):
        live = np.flatnonzero(np.isnan(scores)).tolist()
        rows = env.observation_rows()
        batch = teacher.prepare(
            ObservationSelection(space, tuple(rows[i] for i in live)), inference=True
        )
        logits, _ = teacher.evaluate(batch)
        choices = teacher.sample_rows(
            logits, batch.legal, rng.integers(2**31, size=len(live)).tolist(), False
        )
        actions = [0] * count
        for i, action in zip(live, choices, strict=True):
            actions[i] = action
        env.step_into_buffers(actions, np.isnan(scores).tolist())
        if np.any(buffers["truncated"]):
            raise ValueError("truncated calibration continuation")
        ended = [i for i in live if buffers["terminated"][i]]
        if ended:
            infos = env.get_last_info()
            for i in ended:
                winner = infos[i].get("winner_index")
                scores[i] = (
                    0.5 if winner is None else float(winner == snapshot.acting_player)
                )
            if np.isfinite(scores).all():
                return scores
    raise ValueError("calibration continuation exceeded the command limit")


def calibration(match: Match) -> Result:
    deal = joint.Deal.model_validate(match.config)
    device = select_device()
    index = deal.first // 2
    config = joint.pairing_spec(match).matchup.match(2 * (index % 2))
    models = []
    for player in match.players:
        if not isinstance(player, CheckpointPlayer):
            raise ValueError(
                "the calibration probe needs a critic and a trajectory policy"
            )
        inputs = resident_policies(device).read(player.checkpoint)
        inputs.admit(config, allow_deck_repetition=True)
        models.append(probe_model(player.checkpoint.path, inputs.sha256, device))
    (student, student_space), (teacher, teacher_space) = models
    space = shared_space(student_space, teacher_space, seat_mana=False)
    if student.value_semantic != "signed_outcome":
        raise ValueError("the calibration probe expects a signed outcome critic")
    setup = GameMatch(config).to_rust()
    env = managym.Env(seed=deal.seed, skip_trivial=True)
    obs, _ = env.reset(setup)
    rng = np.random.default_rng(deal.seed)
    rows, roots, labels = [], [], []
    with teacher.inference_scope(), student.inference_scope():
        for step in range(40_000):
            turn = (obs.turn.turn_number + 1) // 2
            seat_index = obs.agent.player_index
            encoded = encode_policy_batch(space, [obs])
            _, value = student.evaluate(student.prepare(encoded, inference=True))
            raw_value = value.item()
            if not np.isfinite(raw_value):
                raise ValueError(
                    f"non-finite critic value at deal {deal.seed}, decision {step}"
                )
            p = float(np.clip((raw_value + 1) / 2, 0, 1))
            hand_edge = (
                obs.agent.zone_counts[managym.ZoneEnum.HAND]
                - obs.opponent.zone_counts[managym.ZoneEnum.HAND]
            )
            mine = [piece.characteristics.card_types for piece in obs.agent_permanents]
            behind = (
                sum(
                    x.characteristics.card_types.is_creature
                    for x in obs.opponent_permanents
                )
                - sum(x.is_creature for x in mine)
                >= 2
            )
            lands = sum(x.is_land for x in mine)
            delayed = any(
                c.zone == managym.ZoneEnum.HAND
                and not c.characteristics.card_types.is_land
                and c.characteristics.mana_cost.mana_value >= max(4, lands + 1)
                for c in obs.agent_cards
            )
            rows.append(
                dict(
                    seat=0,
                    deal=deal.seed,
                    game_seat=seat_index,
                    step=step,
                    turn=turn,
                    prediction=p,
                    behind_ahead=behind and hand_edge >= 2,
                    behind_delayed=behind and delayed,
                )
            )
            if not roots and turn == 4 + index % 4:
                root = env.snapshot()
                roots.append(
                    dict(
                        seat=0,
                        deal=deal.seed,
                        step=step,
                        digest=root.state_digest,
                        prediction=p,
                        turn=turn,
                    )
                )
                # All six critics see this root. One teacher game supplies its labels.
                if match.players[0].checkpoint.line == f"masked_mean@{SEEDS[0]}":
                    scores = rollout_scores(
                        teacher, space, root, setup, 100 * deal.seed
                    )
                    labels.append(
                        dict(
                            seat=0,
                            deal=deal.seed,
                            digest=root.state_digest,
                            first16=float(scores[:16].mean()),
                            last16=float(scores[16:].mean()),
                        )
                    )
            batch = teacher.prepare(encoded, inference=True)
            logits, _ = teacher.evaluate(batch)
            (action,) = teacher.sample_rows(
                logits, batch.legal, [int(rng.integers(2**31))], False
            )
            rows[-1]["action"] = int(action)
            obs, _, done, truncated, info = env.step(action)
            if truncated:
                raise ValueError("truncated calibration game")
            if done:
                winner = info.get("winner_index")
                for row in rows:
                    outcome = (
                        0.5 if winner is None else float(row["game_seat"] == winner)
                    )
                    row["outcome"] = outcome
                    row["brier"] = (row["prediction"] - outcome) ** 2
                return Result(
                    tables={
                        "value_rows": rows,
                        "value_roots": roots,
                        "rollout_labels": labels,
                    },
                    execution={
                        **runtime_fingerprints(
                            match_config=config, observation_space=space
                        ),
                        "device": device,
                        "terminal_digest": env.snapshot().state_digest,
                    },
                )
    raise ValueError("calibration game exceeded the command limit")


def report() -> Report:
    curves = []
    for pop in joint.POPULATIONS:
        for label, arm_names in (
            ("heuristic", ARMS),
            ("updates", ARMS[1:]),
            ("time", ARMS[1:]),
        ):
            curves.append(
                head_to_head(
                    f"{pop.upper()} {label} score",
                    [
                        f"{pop}-{label}-{arm}-{seed}-{i}"
                        for arm in arm_names
                        for seed in SEEDS
                        for i in DEALS
                    ],
                )
            )
        value_seats = tuple(
            Matches(seating=f"{pop}-value-{arm}-{seed}-{i}")
            for arm in ARMS
            for seed in SEEDS
            for i in DEALS
        )
        curves.append(
            Curve(
                title=f"{pop.upper()} outcome Brier",
                matches=value_seats,
                score=Score(table="value_rows", value="brier"),
            )
        )
        curves.append(
            head_to_head(
                f"{pop.upper()} heuristic at matched time",
                [
                    f"{pop}-heuristic-time-{arm}-{side}-{seed}-{i}"
                    for arm in ARMS[1:]
                    for side in (arm, "masked_mean")
                    for seed in SEEDS
                    for i in DEALS
                ],
            )
        )
    return Report(
        clock="updates",
        score=Score(table="plays", value="score", reference=0.5),
        evals=tuple(curves),
        ml=ML,
        perf=PERF,
    )


def outcome_metrics(prediction, outcome):
    """Pool chooser decisions within one checkpoint, set and turn or hand slice."""
    if not len(prediction):
        return {"decisions": 0}
    p, y = np.asarray(prediction), np.asarray(outcome)
    bins = np.minimum((p * 20).astype(int), 19)
    residuals = np.bincount(bins, weights=y - p)
    counts = np.bincount(bins)
    occupied = counts > 0
    rates = np.bincount(bins, weights=y)[occupied] / counts[occupied]
    # Mann-Whitney rank statistic with half credit for ties. Draws have no binary rank.
    _, ranks = np.unique(p, return_inverse=True)
    wins = np.bincount(ranks, weights=(y == 1))
    losses = np.bincount(ranks, weights=(y == 0))
    pairs = wins.sum() * losses.sum()
    log_p = np.clip(p, 1e-7, 1 - 1e-7)
    return {
        "decisions": len(y),
        "brier": float(np.mean((p - y) ** 2)),
        "log_loss": float(-np.mean(y * np.log(log_p) + (1 - y) * np.log1p(-log_p))),
        "auc": float(wins @ (losses.cumsum() - 0.5 * losses) / pairs)
        if pairs
        else None,
        "ece": float(abs(residuals).sum() / len(y)),
        "resolution": float(
            np.average((rates - y.mean()) ** 2, weights=counts[occupied])
        ),
        "outcome_minus_prediction": float((y - p).mean()),
    }


def value_results(source: str):
    """Read each checkpoint's paired value measurements from the current scoring environment."""
    from etude.eval.query import statsdb

    with statsdb(Path(__file__).stem, source) as db:
        tables = {name for (name,) in db.execute("show tables").fetchall()}
        if "value_rows" not in tables:
            return
        for pop in joint.POPULATIONS:
            environment = probe_environment(pop, "calibration").identity
            labels = {}
            if "rollout_labels" in tables:
                labels = {
                    (deal, digest): (a, b)
                    for deal, digest, a, b in db.execute(
                        """
                    select deal, digest, first16, last16 from rollout_labels
                    join matches using (run, match) join runs using (run)
                    where newest=1 and environment=?
                """,
                        [environment],
                    ).fetchall()
                }
            for (line,) in db.execute(
                """
                select distinct s.line from seats s join runs r using (run)
                where r.environment = ? and s.seat = 0 order by s.line
            """,
                [environment],
            ).fetchall():
                join = """
                    join matches m using (run, match)
                    join runs r using (run)
                    join seats s using (run, match, seat)
                    where m.newest = 1 and r.environment = ? and s.line = ?
                """
                rows = db.execute(
                    "select deal, turn, prediction, outcome, behind_ahead, behind_delayed from value_rows "
                    + join,
                    [environment, line],
                ).fetchnumpy()
                turns = rows["turn"]
                for name, mask in (
                    ("overall", turns >= 0),
                    ("T0", turns == 0),
                    ("T1-3", (turns >= 1) & (turns <= 3)),
                    ("T4-7", (turns >= 4) & (turns <= 7)),
                    ("T8+", turns >= 8),
                    (
                        "behind-board-ahead-hand",
                        (turns >= 2) & (turns <= 8) & rows["behind_ahead"],
                    ),
                    (
                        "behind-board-delayed-card",
                        (turns >= 2) & (turns <= 8) & rows["behind_delayed"],
                    ),
                ):
                    yield (
                        pop,
                        line,
                        name,
                        {
                            "deals": len(np.unique(rows["deal"][mask])),
                            **outcome_metrics(
                                rows["prediction"][mask], rows["outcome"][mask]
                            ),
                        },
                    )
                roots = (
                    db.execute(
                        "select deal, digest, prediction from value_roots " + join,
                        [environment, line],
                    ).fetchall()
                    if "value_roots" in tables
                    else []
                )
                paired = [
                    (p, *labels[deal, digest])
                    for deal, digest, p in roots
                    if (deal, digest) in labels
                ]
                yield (
                    pop,
                    line,
                    "root",
                    {
                        "roots": len(roots),
                        "paired_roots": len(paired),
                        "split_mse": float(
                            np.mean([(p - a) * (p - b) for p, a, b in paired])
                        )
                        if paired
                        else None,
                        "mae_to_sample_mean": float(
                            np.mean([abs(p - (a + b) / 2) for p, a, b in paired])
                        )
                        if paired
                        else None,
                    },
                )


if __name__ == "__main__":
    import argparse
    import json

    parser = argparse.ArgumentParser(description=value_results.__doc__)
    parser.add_argument("--source", required=True)
    for result in value_results(parser.parse_args().source):
        print(json.dumps(result, allow_nan=False))
