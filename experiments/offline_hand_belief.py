"""Compare own-decision keyframes and public groups on closed TLA replays."""

import argparse
from bisect import bisect_left, bisect_right
from collections import defaultdict
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, replace
from decimal import Decimal
from pathlib import Path
from time import perf_counter
from typing import Literal, NotRequired, TypedDict

from etude.jobs import TrainingJob
from etude.spec import Input
from etude.train.tracking import track
import numpy as np
from pydantic import Field, ValidationInfo, field_validator
import torch
from torch import Tensor

from experiments.deck_belief import (
    HeuristicSnapshotPolicy,
    play_and_record_closed_games,
    record_closed_games,
    training_pools,
)
from experiments.hand_belief import TURNS, encode_roots, paired_game_nll, turn_bucket
from experiments.hand_sensitivity import (
    Choose,
    decision_tags,
    measure_hand_sensitivity,
)
from experiments.instant_readout import InstantReadout, instant_table, untapped_mana
from experiments.planted_hand_tell import enriched_pools, planted_choice, shows_blue
from experiments.tla_frontier import OBSERVATION, SMALL, model as frontier_model
from experiments.tla_trophies import POOLS, ROOT, corpus_input, corpus_path
from manabot.backends.torch.arrays import device_of, to_numpy
from manabot.backends.torch.checkpoint import load_checkpoint
from manabot.backends.torch.hand_history import (
    ChosenActionSource,
    HandHistoryPredictor,
    KeyframeSource,
    LogSource,
)
from manabot.backends.torch.hand_prediction import OpponentHandPredictor
from manabot.backends.torch.hand_prediction_fit import hand_prefix_loss, train_steps
from manabot.backends.torch.learner import forward_precision
from manabot.backends.torch.policy import ObjectEncoder
from manabot.belief.deck_gameplay import JournalCursor
from manabot.belief.hand_prediction import (
    HandBeliefTraining,
    HandInputs,
    hand_likelihood,
    physical_hand_nll,
)
from manabot.belief.hand_training import training_batch
from manabot.belief.hand_trajectories import (
    HandTrajectory,
    HandTrajectoryRoot,
    HistoryStep,
    extract_hand_trajectory,
)
from manabot.belief.public_history import board_spans
from manabot.env.observation import ObservationSpace, encode_policy_batch
from manabot.eval.agent_loader import resolve_eval_precision
from manabot.experiment.setup import machine_setup
from manabot.infra.artifacts import StoredArtifact, materialize_artifact
from manabot.infra.files import atomic_json
from manabot.infra.identity import StrictModel
from manabot.pools import PoolCorpus
from manabot.recipes.tla_trophy_cohort import LARGE_40902
import managym

type Arm = Literal["none", "keyframes", "keyframes_plus_log", "leak_ceiling"]
type Device = Literal["cpu", "cuda", "mps"]
type LearnedProducer = Literal["w160l8", "w384l8-qk"]
type Producer = Literal["heuristic", "planted", "w160l8", "w384l8-qk"]
ARMS: tuple[Arm, ...] = ("none", "keyframes", "keyframes_plus_log")
VAST_GATE = "offline_hand_belief/offline_hand_belief@0"
VAST_JOURNALS = tuple(
    Input(
        name=f"{split}.jsonl",
        out=f"{split}/games.jsonl",
        key=f"out/{split}/games.jsonl",
        run=VAST_GATE,
        uri=f"r2://manabot/jobs/{VAST_GATE}/out/{split}/games.jsonl",
        sha256=digest,
        size_bytes=size,
    )
    for split, size, digest in (
        (
            "train",
            1_689_247,
            "79daa2667865458ee19efa34bbc4dcb571093964c243594b3582a1ed1dd4d41d",
        ),
        (
            "held_out",
            360_448,
            "d60583427348d8bbe0c27f325ebab15ea69d7590845427673a20b34f21d5d5ae",
        ),
    )
)
SLICES = (
    "open_mana_response",
    "suspicious_combat",
    "missed_land_or_screw",
    "explaining_away",
)


class Config(StrictModel):
    policy: Producer = "w160l8"
    games: int = Field(default=600, ge=1)
    held_out_games: int = Field(default=128, ge=2)
    steps: int = Field(default=2_000, ge=1)
    device: Device = "cuda"
    arms: tuple[Arm, ...] = ARMS
    hand_sensitivity: bool = False
    reuse_vast_journals: bool = False
    instant_rich: bool = Field(default=False, validate_default=True)

    @field_validator("instant_rich")
    @classmethod
    def enrich_planted_control(cls, instant_rich: bool, info: ValidationInfo) -> bool:
        return instant_rich or info.data.get("policy") == "planted"


@dataclass(frozen=True, slots=True)
class HeldRoot:
    game_key: str
    root: HandTrajectoryRoot
    lands: int
    slices: frozenset[str]
    mana_at_pass: int | None


@dataclass(frozen=True)
class Seat:
    game_key: str
    steps: tuple[HistoryStep, ...]
    roots: tuple[HandTrajectoryRoot, ...]
    opponent_steps: tuple[HistoryStep, ...]


class Contrast(TypedDict):
    difference: float
    ci95: list[float]


class ScoreRow(TypedDict):
    slice: str
    roots: int
    games: int
    cards: int
    nll: NotRequired[dict[str, float]]
    contrasts: NotRequired[dict[str, Contrast]]


def seats(trajectories: Sequence[HandTrajectory]) -> list[Seat]:
    result = []
    for game in trajectories:
        by_decision = {root.decision_index: root for root in game.roots}
        for viewer, steps in enumerate(game.history):
            roots = tuple(
                by_decision[step.decision_index]
                for step in steps
                if step.decision_index in by_decision
            )
            if roots:
                result.append(
                    Seat(game.game_key, steps, roots, game.history[1 - viewer])
                )
    return result


def read_journals(
    path: Path, space: ObservationSpace, seed: int, *, capture_choices: bool = False
) -> list[HandTrajectory]:
    _, games = JournalCursor().read_new_games(path)
    rng = np.random.default_rng(seed)
    return [
        trajectory
        for key, game, skip_trivial in games
        if (
            trajectory := extract_hand_trajectory(
                game,
                space,
                game_key=key,
                rng=rng,
                skip_trivial=skip_trivial,
                capture_history=True,
                capture_choices=capture_choices,
            )
        )
        is not None
    ]


def suspicious_combat(ours: np.ndarray, theirs: np.ndarray) -> bool:
    attackers = theirs[
        (theirs["attacking"] != 0) & (theirs["cant_be_blocked_this_turn"] == 0)
    ]
    blockers = ours[(ours["is_creature"] != 0) & (ours["tapped"] == 0)]
    return any(
        (
            (
                (blockers["flying"] != 0)
                | (blockers["reach"] != 0)
                | (attacker["flying"] == 0)
            )
            & (blockers["power"] >= attacker["toughness"])
            & (blockers["toughness"] > attacker["power"])
        ).any()
        for attacker in attackers
    )


def tag_roots(seat: Seat) -> list[HeldRoot]:
    """Walk public board cuts and passes up through each selected decision."""
    roots = {root.decision_index: root for root in seat.roots}
    last_decision = seat.roots[-1].decision_index
    open_turns: set[int] = set()
    attack_turn = -2
    land_plays: dict[int, int] = {}
    tagged = []
    for step in seat.steps:
        delta = step.delta
        tables = delta.boards.tables()
        opponent = board_spans(delta.boards, "opponent_player", tables=tables).records
        theirs = board_spans(delta.boards, "opponent_permanents", tables=tables)
        ours = board_spans(delta.boards, "agent_permanents", tables=tables)
        turns = {
            int(board): int(turn)
            for board, turn in zip(
                delta.header["board"], delta.header["turn"], strict=True
            )
        }
        turns[len(opponent) - 1] = step.turn
        lands = untapped = 0
        pass_board = None
        for board, turn in turns.items():
            other = theirs.records[theirs.offsets[board] : theirs.offsets[board + 1]]
            land = other["is_land"] != 0
            lands = int(land.sum())
            untapped = int((land & (other["tapped"] == 0)).sum())
            player = opponent[board]
            passed = False
            for group in np.flatnonzero(delta.header["board"] == board):
                start, end = delta.pass_offsets[group : group + 2]
                if (delta.passes["seat"][start:end] == 1).any():
                    passed = True
                    break
            if passed:
                pass_board = other
            if player["is_active"]:
                land_plays[turn] = max(
                    land_plays.get(turn, 0), int(delta.lands_played[board])
                )
            if player["hand_count"] <= 0 or untapped == 0:
                continue
            if not player["is_active"] and untapped >= 2 and passed:
                open_turns.add(turn)
            if turn > attack_turn and (other["attacking"] != 0).any():
                own = ours.records[ours.offsets[board] : ours.offsets[board + 1]]
                if suspicious_combat(own, other):
                    attack_turn = turn
        root = roots.get(step.decision_index)
        if root is None:
            continue
        active = bool(opponent[-1]["is_active"])
        opp_turns = (root.turn + int(active)) // 2
        completed = root.turn - (2 if active else 1)
        size = root.conditions.hidden_size
        flags = (
            untapped >= 2
            and any(turn in open_turns for turn in (root.turn, root.turn - 1)),
            attack_turn >= root.turn - 1,
            3 <= opp_turns <= 6
            and size >= 2
            and (lands < opp_turns or land_plays.get(completed) == 0),
            root.turn >= 5
            and size >= 2
            and any(turn <= root.turn - 2 for turn in open_turns),
        )
        tagged.append(
            HeldRoot(
                seat.game_key,
                root,
                lands,
                frozenset(
                    tag for tag, include in zip(SLICES, flags, strict=True) if include
                ),
                untapped_mana(pass_board) if pass_board is not None else None,
            )
        )
        if step.decision_index == last_decision:
            break
    return tagged


def history_donors(roots: Sequence[HeldRoot], rng: np.random.Generator) -> list[int]:
    """Choose another game, relaxing hidden size, lands, then turn as needed."""
    strata: dict[tuple[int, ...], list[int]] = defaultdict(list)
    keys = [
        (entry.root.turn, entry.lands, entry.root.conditions.hidden_size)
        for entry in roots
    ]
    for index, key in enumerate(keys):
        for width in (3, 2, 1, 0):
            strata[key[:width]].append(index)
    donors = []
    for index, key in enumerate(keys):
        for width in (3, 2, 1, 0):
            choices = [
                other
                for other in strata[key[:width]]
                if roots[other].game_key != roots[index].game_key
            ]
            if choices:
                donors.append(int(rng.choice(choices)))
                break
        else:
            raise ValueError("history shuffling needs roots from at least two games")
    return donors


def make_encoder(space: ObservationSpace, device: Device) -> ObjectEncoder:
    return ObjectEncoder(
        space,
        HandBeliefTraining().encoder_config(frontier_model(SMALL)),
        bucketed_shapes=True,
        live_tokens=device == "cuda",
    )


def make_history_model(
    space: ObservationSpace, arm: Arm, device: Device
) -> HandHistoryPredictor:
    encoder = make_encoder(space, device)
    width = encoder.config.hidden_dim
    keyframes = KeyframeSource(width)
    with torch.random.fork_rng(devices=[]):
        if arm == "keyframes_plus_log":
            return_sources = (LogSource(width), keyframes)
        elif arm == "leak_ceiling":
            return_sources = (
                ChosenActionSource(width, space.shapes["actions"][-1]),
                keyframes,
            )
        else:
            return_sources = (keyframes,)
    return HandHistoryPredictor(encoder, return_sources).to(device)


def history_prefix(
    seat: Seat, roots: Sequence[HandTrajectoryRoot], arm: Arm
) -> Sequence[HistoryStep]:
    if arm == "none":
        steps = {step.decision_index: step for step in seat.steps}
        return [steps[root.decision_index] for root in roots]
    last_decision = roots[-1].decision_index
    own_end = bisect_right(
        seat.steps, last_decision, key=lambda step: step.decision_index
    )
    own = seat.steps[:own_end]
    if arm != "leak_ceiling":
        return own
    # The viewer chooses at every scored root. Only earlier opposing choices
    # enter the ceiling, and the current viewer keyframe stays in every arm.
    limit = bisect_left(
        seat.opponent_steps,
        last_decision,
        key=lambda step: step.decision_index,
    )
    return sorted(
        [*(replace(step, action=None) for step in own), *seat.opponent_steps[:limit]],
        key=lambda step: step.decision_index,
    )


def root_ends(
    tokens: Tensor, roots: Sequence[HandTrajectoryRoot], history: Sequence[HistoryStep]
) -> Tensor:
    """Find each journal decision in the encoded sequence and include its tokens."""
    steps = {step.decision_index: i for i, step in enumerate(history)}
    root_steps = torch.as_tensor(
        [steps[root.decision_index] for root in roots], device=tokens.device
    )
    return torch.searchsorted(tokens, root_steps, right=True)


def fit_history(
    model: HandHistoryPredictor, arm: Arm, train: Sequence[Seat], steps: int, seed: int
) -> float:
    rng = np.random.default_rng(seed)
    device = device_of(model)
    settings = HandBeliefTraining()
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=settings.learning_rate,
        weight_decay=settings.weight_decay,
    )
    losses = torch.zeros((), device=device)
    current_only = arm == "none"
    for _ in range(steps):
        selected = rng.choice(len(train), size=min(4, len(train)), replace=False)
        batches = []
        total_cards = 0
        for index in selected:
            seat = train[index]
            roots = tuple(
                seat.roots[j]
                for j in sorted(
                    rng.choice(
                        len(seat.roots), size=min(4, len(seat.roots)), replace=False
                    )
                )
            )
            batch = training_batch(
                roots, rng, prefixes_per_row=settings.prefixes_per_row
            )
            cards = int(batch.hidden_sizes.sum())
            batches.append((seat, roots, batch, cards))
            total_cards += cards
        optimizer.zero_grad(set_to_none=True)
        for seat, roots, batch, cards in batches:
            steps_to_encode = history_prefix(seat, roots, arm)
            tokens, catalog = model.tokenize(
                steps_to_encode, batch.inputs.definition_ids
            )
            ends = root_ends(tokens.steps, roots, steps_to_encode)
            context = model.contexts(tokens.values, ends, current_only=current_only)
            rows = torch.as_tensor(batch.row_indices, device=device)
            ids = torch.as_tensor(batch.inputs.definition_ids, device=device)
            counts = torch.as_tensor(
                batch.inputs.features, device=device, dtype=torch.float32
            )
            partial = torch.as_tensor(batch.partial, device=device, dtype=torch.float32)
            unseen = torch.as_tensor(batch.unseen, device=device, dtype=torch.float32)
            sizes = torch.as_tensor(batch.hidden_sizes, device=device)
            logp = model.score(context[rows], catalog, ids[rows], counts[rows], partial)
            loss = hand_prefix_loss(logp, unseen, sizes) * (cards / total_cards)
            loss.backward()
            losses += loss.detach()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
    model.eval()
    return float(losses.item()) / steps


def exact_nll(
    root: HandTrajectoryRoot, score: Callable[[np.ndarray], np.ndarray]
) -> float:
    return hand_likelihood(
        root.conditions.available,
        root.target,
        score,
        rng=np.random.default_rng(0),
        require_exact=True,
    ).nll


@dataclass(frozen=True)
class Readout:
    values: Tensor
    context: Tensor


@dataclass(frozen=True, slots=True)
class RootScore:
    nll: float
    instant: np.ndarray | None


def root_score(
    root: HandTrajectoryRoot,
    score: Callable[[np.ndarray], np.ndarray],
    readout: InstantReadout | None,
    index: int,
) -> RootScore:
    probabilities = readout.probability(score, index) if readout is not None else None
    return RootScore(exact_nll(root, score), probabilities)


def record_scores(
    name: str,
    rows: Sequence[RootScore],
    scores: dict[str, list[float]],
    predictions: dict[str, list[np.ndarray]],
) -> None:
    scores[name] = [row.nll for row in rows]
    instant = [row.instant for row in rows if row.instant is not None]
    if instant:
        predictions[name] = instant


@torch.no_grad()
def score_history(
    model: HandHistoryPredictor,
    arm: Arm,
    held: Sequence[Seat],
    donors: Sequence[int],
    instant: Sequence[InstantReadout | None],
) -> tuple[list[RootScore], list[RootScore]]:
    model.encoder.cache_programs()
    device = device_of(model)
    current_only = arm == "none"
    readouts = []
    roots = []
    for seat in held:
        roots.extend(seat.roots)
        steps = history_prefix(seat, seat.roots, arm)
        inputs = HandInputs.batch([root.conditions for root in seat.roots])
        tokens, catalog = model.tokenize(steps, inputs.definition_ids)
        ends = root_ends(tokens.steps, seat.roots, steps)
        contexts = model.contexts(tokens.values, ends, current_only=current_only)
        readouts.extend(
            Readout(tokens.values[:end], context)
            for end, context in zip(ends.tolist(), contexts, strict=True)
        )

    def likelihood(root: HandTrajectoryRoot, context: Tensor, index: int) -> RootScore:
        inputs = HandInputs.batch([root.conditions])
        ids = torch.as_tensor(inputs.definition_ids, device=device)
        counts = torch.as_tensor(inputs.features, device=device, dtype=torch.float32)

        def score(partial: np.ndarray) -> np.ndarray:
            size = len(partial)
            prefix = torch.as_tensor(partial, device=device, dtype=torch.float32)
            return to_numpy(
                model.score(
                    context[None].expand(size, -1, -1),
                    catalog,
                    ids.expand(size, -1),
                    counts.expand(size, -1, -1),
                    prefix,
                )
            )

        return root_score(root, score, instant[index], index)

    actual = []
    shuffled = []
    for index, (root, readout, donor) in enumerate(
        zip(roots, readouts, donors, strict=True)
    ):
        actual.append(likelihood(root, readout.context, index))
        if not current_only:
            swapped = torch.cat((readouts[donor].values[:-1], readout.values[-1:]))
            end = torch.tensor([len(swapped)], device=device)
            shuffled.append(likelihood(root, model.contexts(swapped, end)[0], index))
    return actual, shuffled


@torch.no_grad()
def reference_scores(
    model: OpponentHandPredictor,
    roots: Sequence[HeldRoot],
    instant: Sequence[InstantReadout | None],
) -> list[RootScore]:
    model.encoder.cache_programs()
    encoded = encode_roots(model, [(entry.game_key, entry.root) for entry in roots])
    scores = []
    for index, entry in enumerate(roots):
        inputs = HandInputs.batch([entry.root.conditions])

        def score(partial: np.ndarray) -> np.ndarray:
            return model.next_card(
                encoded, np.full(len(partial), index), inputs, partial
            )

        scores.append(root_score(entry.root, score, instant[index], index))
    return scores


def score_tables(
    roots: Sequence[HeldRoot],
    scores: dict[str, list[float]],
    rng: np.random.Generator,
) -> list[ScoreRow]:
    table: list[ScoreRow] = []
    pairs = []
    prev = "none"
    for arm in ARMS[1:]:
        if arm in scores:
            pairs.extend(((arm, "none"), (arm, f"{arm}_shuffled")))
            if prev != "none":
                pairs.append((arm, prev))
            prev = arm
    if "leak_ceiling" in scores:
        pairs.extend(
            ("leak_ceiling", base)
            for base in (
                "none",
                "keyframes",
                "keyframes_plus_log",
                "leak_ceiling_shuffled",
            )
            if base in scores
        )
    names = list(scores)
    for label in ("all", *TURNS, *SLICES):
        blocks: dict[str, np.ndarray] = {}
        sizes = 0
        for i, entry in enumerate(roots):
            if (
                label != "all"
                and label != turn_bucket(entry.root.turn)
                and label not in entry.slices
            ):
                continue
            blocks.setdefault(entry.game_key, np.zeros(len(names) + 1))[:] += (
                entry.root.conditions.hidden_size,
                *(scores[name][i] for name in names),
            )
            sizes += 1
        if not blocks:
            table.append({"slice": label, "roots": 0, "games": 0, "cards": 0})
            continue
        overall, nll, boot = paired_game_nll(blocks, rng)
        contrasts = {}
        for arm, base in pairs:
            i, j = names.index(arm), names.index(base)
            contrasts[f"{arm} - {base}"] = {
                "difference": float(nll[i] - nll[j]),
                "ci95": np.quantile(boot[:, i] - boot[:, j], [0.025, 0.975]).tolist(),
            }
        table.append(
            {
                "slice": label,
                "roots": sizes,
                "games": len(blocks),
                "cards": int(overall[0]),
                "nll": dict(zip(names, nll.tolist(), strict=True)),
                "contrasts": contrasts,
            }
        )
    return table


def teacher_input(producer: LearnedProducer = "w160l8") -> Input:
    if producer == "w384l8-qk":
        return Input(
            name="teacher.safetensors",
            key="l4_depth_stabilizers/w384l8-qk@40902/out/policies/00000200-raw.safetensors",
            uri="r2://manabot/jobs/l4_depth_stabilizers/w384l8-qk@40902/out/policies/00000200-raw.safetensors",
            sha256="add99b79e5e4c5c0e4d73d77e0f1090f24c80b4b69c7a9a1add2c3d79b7bca65",
            size_bytes=106_188_458,
        )
    artifact = LARGE_40902.player(2000).checkpoint.artifact
    return Input(
        name="teacher.safetensors",
        key=f"sha256/{artifact.sha256}",
        uri=artifact.uri,
        sha256=artifact.sha256,
        size_bytes=artifact.size_bytes,
    )


@contextmanager
def teacher_policy(
    producer: LearnedProducer, teacher: Path | None, device: Device
) -> Iterator[Choose]:
    if teacher is None:
        artifact = teacher_input(producer)
        teacher = materialize_artifact(
            StoredArtifact(
                uri=artifact.uri, sha256=artifact.sha256, bytes=artifact.size_bytes
            )
        )
    agent, space = load_checkpoint(
        str(teacher), bucketed_shapes=True, live_tokens=device == "cuda"
    )
    agent.to(device)
    precision = resolve_eval_precision(device, agent.config)
    with (
        forward_precision(precision, device_of(agent)),
        agent.inference_scope() as scope,
    ):

        def act(observations: Sequence[managym.Observation]) -> list[int]:
            return (
                scope.infer(encode_policy_batch(space, observations))
                .logits.argmax(axis=1)
                .tolist()
            )

        yield act


@contextmanager
def sensitivity_policy(
    producer: Producer, teacher: Path | None, device: Device
) -> Iterator[Choose]:
    if producer in ("w160l8", "w384l8-qk"):
        with teacher_policy(producer, teacher, device) as act:
            yield act
        return

    def heuristic_choice(obs: managym.Observation) -> int:
        # Use identical fresh heuristic state on both sides of each intervention.
        choose = managym.Heuristic(max_actions=64).select_action
        return planted_choice(obs, choose) if producer == "planted" else choose(obs)

    def act(observations: Sequence[managym.Observation]) -> list[int]:
        return [heuristic_choice(obs) for obs in observations]

    yield act


def play_journals(
    corpus: PoolCorpus, config: Config, seed: int, out: Path, teacher: Path | None
) -> dict[str, dict[str, int | float]]:
    train_pools, _ = training_pools(corpus)
    held_pools = [pool for pool in corpus.pools if pool.split == "held_out"]
    if config.instant_rich:
        train_pools = enriched_pools(train_pools, config.games)
        held_pools = enriched_pools(held_pools, config.held_out_games)
    splits = (
        ("train", train_pools, config.games, seed),
        ("held_out", held_pools, config.held_out_games, seed + config.games),
    )
    print(
        f"Playing {config.games} train + {config.held_out_games} held-out closed TLA games (policy={config.policy})",
        flush=True,
    )
    if config.policy == "heuristic":
        return {
            split: play_and_record_closed_games(
                pools,
                out / split / "games.jsonl",
                num_games=count,
                policy_kind="heuristic",
                seed=split_seed,
            )
            for split, pools, count, split_seed in splits
        }
    if config.policy == "planted":
        heuristic = HeuristicSnapshotPolicy()
        blue = [False, False]

        def reset() -> None:
            heuristic.reset()
            blue[:] = [False, False]

        def act_planted(observations: Sequence[managym.Observation]) -> list[int]:
            (obs,) = observations
            seat = obs.agent.player_index
            blue[seat] |= shows_blue(obs)
            return [
                planted_choice(
                    obs, heuristic.heuristics[seat].select_action, blue_seen=blue[seat]
                )
            ]

        return {
            split: record_closed_games(
                pools,
                out / split / "games.jsonl",
                act_planted,
                "planted",
                num_games=count,
                seed=split_seed,
                batch_size=1,
                reset_policy=reset,
            )
            for split, pools, count, split_seed in splits
        }
    with teacher_policy(config.policy, teacher, config.device) as act:
        return {
            split: record_closed_games(
                pools,
                out / split / "games.jsonl",
                act,
                config.policy,
                num_games=count,
                seed=split_seed,
            )
            for split, pools, count, split_seed in splits
        }


def benchmark(
    config: Config,
    corpus: Path,
    out: Path,
    seed: int,
    *,
    journals: Path | None = None,
    teacher: Path | None = None,
) -> list[ScoreRow]:
    started = perf_counter()
    torch.set_num_threads(2)
    out.mkdir(parents=True, exist_ok=True)
    stats = {}
    if journals is None:
        stats = play_journals(PoolCorpus.read(corpus), config, seed, out, teacher)
        journals = out
    space = ObservationSpace(OBSERVATION)
    data = [
        read_journals(
            journals / split,
            space,
            seed + offset,
            capture_choices="leak_ceiling" in config.arms,
        )
        for offset, split in enumerate(("train", "held_out"))
    ]
    train, held = (seats(trajectories) for trajectories in data)
    tagged_seats = [tag_roots(seat) for seat in held]
    roots = [root for tagged in tagged_seats for root in tagged]
    train_roots = [root for seat in train for root in seat.roots]
    overflows = [sum(game.capacity_overflows for game in split) for split in data]
    print(
        f"Extracted {len(train_roots)} train roots ({overflows[0]} overflows), {len(roots)} held-out roots ({overflows[1]} overflows)",
        flush=True,
    )
    if not train_roots:
        raise ValueError("training journals supplied no admissible hand roots")
    donors = history_donors(roots, np.random.default_rng(seed + 2))
    if not donors:
        raise ValueError("held-out journals supplied no admissible hand roots")

    sensitivity = []
    if config.hand_sensitivity:
        tags: dict[str, dict[int, set[str]]] = defaultdict(dict)
        for seat, tagged in zip(held, tagged_seats, strict=True):
            tags[seat.game_key].update(
                decision_tags(
                    [entry.root.decision_index for entry in tagged],
                    [step.decision_index for step in seat.opponent_steps],
                    {entry.root.decision_index: entry.slices for entry in tagged},
                )
            )
        print("Measuring held-out hand sensitivity", flush=True)
        with sensitivity_policy(config.policy, teacher, config.device) as act:
            sensitivity = measure_hand_sensitivity(
                journals / "held_out", act, tags, SLICES, seed + 4
            )
        print("Semantic argmax changes under hand redraw")
        for row in sensitivity:
            admitted = row["admitted"]
            print(
                f"{row['slice']:<24} {row['changed_choice']:>6}/{admitted:<6}"
                f" decisions, {row['attempted']} attempted",
                flush=True,
            )

    scores = {
        "physical": [
            physical_hand_nll(r.root.conditions.available, r.root.target) for r in roots
        ]
    }
    readouts = (
        [InstantReadout.from_root(entry.root) for entry in roots]
        if config.instant_rich
        else []
    )
    instant: Sequence[InstantReadout | None] = (
        readouts if config.instant_rich else [None] * len(roots)
    )
    predictions = (
        {"physical": [readout.physical() for readout in readouts]}
        if config.instant_rich
        else {}
    )
    losses = {}
    timings = {}
    arm_start = perf_counter()
    torch.manual_seed(seed)
    reference = OpponentHandPredictor(make_encoder(space, config.device)).to(
        config.device
    )
    settings = HandBeliefTraining()
    optimizer = torch.optim.AdamW(
        reference.parameters(),
        lr=settings.learning_rate,
        weight_decay=settings.weight_decay,
    )
    losses["reference"] = train_steps(
        reference,
        optimizer,
        train_roots,
        np.random.default_rng(seed),
        steps=config.steps,
    )
    record_scores(
        "reference", reference_scores(reference, roots, instant), scores, predictions
    )
    timings["reference"] = perf_counter() - arm_start
    del optimizer, reference

    for arm in (*ARMS, "leak_ceiling"):
        if arm != "none" and arm not in config.arms:
            continue
        print(f"Fitting {arm} for {config.steps} steps", flush=True)
        arm_start = perf_counter()
        torch.manual_seed(seed)
        model = make_history_model(space, arm, config.device)
        losses[arm] = fit_history(model, arm, train, config.steps, seed)
        actual, shuffled = score_history(model, arm, held, donors, instant)
        record_scores(arm, actual, scores, predictions)
        if shuffled:
            record_scores(f"{arm}_shuffled", shuffled, scores, predictions)
        timings[arm] = perf_counter() - arm_start
        del model
    if not all(
        np.isfinite(values).all()
        for values in (*scores.values(), list(losses.values()))
    ):
        raise ValueError("benchmark produced a nonfinite score")
    table = score_tables(roots, scores, np.random.default_rng(seed + 3))
    instant_rows = (
        instant_table([entry.mana_at_pass for entry in roots], readouts, predictions)
        if readouts
        else []
    )
    print(
        f"Held-out exact multiset NLL per unknown hand card ({len(roots)}/{len(roots)} roots exact)"
    )
    print(f"{'Slice':<24} {'Cards':>6}" + "".join(f"  {name:>24}" for name in scores))
    for row in table:
        nll = row.get("nll", {})
        print(
            f"{row['slice']:<24} {row['cards']:>6}"
            + "".join(
                f"  {nll[name]:>24.5f}" if name in nll else f"  {'–':>24}"
                for name in scores
            )
        )
    print("Overall paired contrasts (95% game-bootstrap interval)")
    for name, contrast in table[0].get("contrasts", {}).items():
        low, high = contrast["ci95"]
        print(f"{name:<49} {contrast['difference']:+.5f} [{low:+.5f}, {high:+.5f}]")
    atomic_json(
        out / "scores.json",
        {
            "config": config.model_dump(mode="json"),
            "seed": seed,
            "generation": stats,
            "training_roots": len(train_roots),
            "held_out_roots": len(roots),
            "capacity_overflows": dict(
                zip(("train", "held_out"), overflows, strict=True)
            ),
            "training_loss": losses,
            "arm_seconds": timings,
            "scores": table,
            "instant_readout": instant_rows,
            "hand_sensitivity": sensitivity,
            "seconds": perf_counter() - started,
        },
    )
    print(f"Wrote {out / 'scores.json'}", flush=True)
    return table


def train(config: Config) -> None:
    with track(config=config) as run:
        teacher = (
            run.input("teacher.safetensors")
            if config.policy in ("w160l8", "w384l8-qk")
            else None
        )
        table = benchmark(
            config,
            run.input("pools.json"),
            run.out,
            run.seed,
            journals=run.out if config.reuse_vast_journals else None,
            teacher=teacher,
        )
        run.log_table("hand_history", table, updates=config.steps)


def training_jobs(
    revision: str,
    comparison: Literal["gate", "w160l8-diagnostics", "w384l8-qk", "planted"] = "gate",
) -> list[TrainingJob]:
    if comparison == "w160l8-diagnostics":
        config = Config(
            arms=("leak_ceiling",), hand_sensitivity=True, reuse_vast_journals=True
        )
        teacher = teacher_input("w160l8")
        inputs = (corpus_input(), teacher, *VAST_JOURNALS)
        hours, cap = Decimal("2"), Decimal("2.20")
    elif comparison == "w384l8-qk":
        config = Config(
            policy="w384l8-qk", arms=(*ARMS, "leak_ceiling"), hand_sensitivity=True
        )
        inputs = (corpus_input(), teacher_input("w384l8-qk"))
        hours, cap = Decimal("3"), Decimal("4")
    elif comparison == "planted":
        config = Config(policy="planted")
        inputs = (corpus_input(),)
        hours, cap = Decimal("4"), Decimal("4.95")
    else:
        config = Config()
        inputs = (corpus_input(), teacher_input())
        hours, cap = Decimal("4"), Decimal("8")
    return [
        TrainingJob(
            name={
                "gate": "offline_hand_belief",
                "w160l8-diagnostics": "w160l8-journal-diagnostics",
                "w384l8-qk": "w384l8-qk",
                "planted": "planted",
            }[comparison],
            train=train,
            config=config,
            smoke=Config(
                policy="heuristic", games=2, held_out_games=2, steps=1, device="cpu"
            ),
            repo=str(ROOT),
            revision=revision,
            seeds=(0,),
            inputs=inputs,
            setup=machine_setup(" --extra artifacts"),
            extras=("artifacts",),
            max_hours=hours,
            max_usd=cap,
            max_attempts=2 if comparison in ("w384l8-qk", "planted") else 1,
        )
    ]


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    (run := parser.add_subparsers(dest="command", required=True).add_parser("run"))
    run.add_argument(
        "--policy",
        choices=("heuristic", "planted", "w160l8", "w384l8-qk"),
        default="heuristic",
    )
    run.add_argument("--games", type=int, default=24)
    run.add_argument("--held-out-games", type=int, default=8)
    run.add_argument("--steps", type=int, default=40)
    run.add_argument("--device", choices=("cpu", "cuda", "mps"), default="cpu")
    run.add_argument("--seed", type=int, default=0)
    run.add_argument("--out", type=Path, required=True)
    run.add_argument("--journals", type=Path)
    run.add_argument("--hand-sensitivity", action="store_true")
    run.add_argument(
        "--instant-rich",
        action="store_true",
        help="Use the planted control's deck schedule and instant readouts",
    )
    run.add_argument("--arms", choices=(*ARMS, "leak_ceiling"), nargs="+", default=ARMS)
    args = parser.parse_args(argv)
    path = corpus_path()
    if args.journals is None and not path.is_file():
        parser.error(
            f"fetch the trophy corpus with `uv run --extra artifacts python -m manabot.data fetch {POOLS}`"
        )
    config = Config(
        policy=args.policy,
        games=args.games,
        held_out_games=args.held_out_games,
        steps=args.steps,
        device=args.device,
        arms=tuple(args.arms),
        hand_sensitivity=args.hand_sensitivity,
        instant_rich=args.instant_rich,
    )
    benchmark(config, path, args.out, args.seed, journals=args.journals)


if __name__ == "__main__":
    main()
