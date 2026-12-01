"""Opponent-hand head bake-off on heuristic and w64 closed TLA games.

`run` plays and caches each surface's journals and extracted roots once
(`data/<surface>/<split>`), fits every requested arm and seed against the same
roots, and writes `scores.json`; `report` renders its tables. Data flows:

1. `prepare_surface` plays train, dev and held-out journals per surface
   (`heuristic`, `w64`) and caches their roots with the hand buffer's npz form.
   `annotate_held_out` replays the held-out games once to tag each root with
   the public color-screw and open-mana slices and to build the latency
   fixtures (proposed decks from `UniformDeckBelief` at chosen roots).
2. `fit_arm` trains one arm and seed with surface-and-turn stratified root
   sampling and cosine learning-rate decay, scoring the dev roots every
   `DEV_EVERY` steps so convergence is visible.
3. `score_fit` scores every held-out root in 16-root chunks, pairing each
   root's actual board with a shuffled one inside the chunk, then replays the
   held-out games once to count materialized sampled hands and time
   `LearnedHandBelief.sample` at the fixtures, and checks Torch↔MLX parity.

Slice tags and turn buckets are experiment annotations; no model reads them.
"""

import argparse
from collections import deque
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from functools import cache
import json
import math
from pathlib import Path
from time import perf_counter
from typing import Literal

import numpy as np
import torch

from experiments.deck_belief import play_and_record_closed_games, training_pools
from experiments.hand_belief import (
    TURNS,
    materializes,
    score_chunks,
    shuffled_indices,
    turn_bucket,
)
from experiments.tla_frontier import OBSERVATION, SMALL, model as frontier_model
from experiments.tla_trophies import POOLS, ROOT, corpus_path
from manabot.backends.torch.arrays import device_of
from manabot.backends.torch.hand_heads import FilmHead, HeadKind
from manabot.backends.torch.hand_prediction import (
    OpponentHandPredictor,
    load_hand_predictor,
    save_hand_predictor,
)
from manabot.backends.torch.hand_prediction_fit import train_steps
from manabot.backends.torch.policy import ObjectEncoder
from manabot.belief.deck_belief import UniformDeckBelief, deck_evidence
from manabot.belief.deck_gameplay import JournalCursor, replay_closed_game
from manabot.belief.hand_prediction import (
    HandBeliefTraining,
    HandConditions,
    HandInputs,
    LearnedHandBelief,
    hand_conditions,
    physical_hand_nll,
)
from manabot.belief.hand_training import (
    load_hand_buffer,
    open_hand_training,
    save_hand_buffer,
)
from manabot.belief.hand_trajectories import (
    HandTrajectory,
    HandTrajectoryRoot,
    extract_hand_trajectory,
)
from manabot.belief.state import ViewerHistory
from manabot.env.observation import ObservationSpace
from manabot.infra.files import atomic_json
from manabot.policy.prepare import Prepared
from manabot.pools import Pool, PoolCorpus
from manabot.sim.search.deck_worlds import hypothesized_worlds
import managym
from managym.decision import Observation
from managym.recording import GameInputs

OUT = ROOT / "experiments/data/hand_heads"
SURFACES: tuple[Literal["heuristic", "w64"], ...] = ("heuristic", "w64")
# Arm name -> (head, deck attention). `no_obs` is FiLM with a zeroed board.
ARMS: dict[str, tuple[HeadKind, bool]] = {
    "additive": ("additive", False),
    "no_obs": ("film", False),
    "film": ("film", False),
    "cross_attention": ("cross_attention", False),
    "fisher": ("fisher", False),
    "fisher_deck": ("fisher", True),
}
MLX_HEADS: frozenset[str] = frozenset({"additive"})
CHECKPOINT = "opponent-hand-predictor.safetensors"
REJECTED = "rejected_games.json"  # game key -> engine error, written at extraction
ROOTS_PER_SEAT = 16
CHUNK = 16
LR_EVERY = 250
DEV_EVERY = 500
CONVERGED_WINDOW = 1_000
CONVERGED_NATS = 0.005
MAX_STEPS = 8_000
MIN_LEARNING_RATE = 1e-5
LATENCY_ROOTS = 100
LATENCY_DECKS = (1, 8, 32)
PARITY_ROOTS = 200
SPLIT_SEEDS = {"train": 0, "dev": 1, "held_out": 2}
COLORS = ("W", "U", "B", "R", "G")


# ---------------------------------------------------------------------------
# Data: journals, cached roots, slice tags and latency fixtures


@dataclass(frozen=True, slots=True)
class SurfaceRoots:
    surface: str
    train: list[HandTrajectory]
    dev: list[HandTrajectory]
    held_out: list[HandTrajectory]


@dataclass(frozen=True, slots=True)
class RootTags:
    """Public slice labels of one held-out root, computed from (deck, board).

    `screw_in_hand` and `instant_in_hand` read the true hand; they split a
    slice for diagnosis and are never ranking criteria or model inputs.
    """

    color_screw: bool
    screw_in_hand: bool
    open_mana: bool
    instant_in_hand: bool


@dataclass(frozen=True, slots=True)
class LatencyFixture:
    surface: str
    game_key: str
    decision_index: int
    decks: tuple[HandConditions, ...]


@dataclass(frozen=True, slots=True)
class CardFacts:
    """Printed facts the slice tags read, by registry name."""

    colored: tuple[int, ...]  # W, U, B, R, G pips
    mana_value: int
    land: bool
    instant_speed: bool
    produces: frozenset[str]


@cache
def card_facts() -> dict[str, CardFacts]:
    facts = {}
    for row in json.loads(managym.card_definitions_json()):
        cost = row["mana_cost"] or {"cost": [0] * 7, "mana_value": 0}
        abilities = json.dumps([row["mana_abilities"], row["activated_abilities"]])
        produces = set()
        for ability in (*row["mana_abilities"], *row["activated_abilities"]):
            produces |= produced_colors(ability)
        if "AddOneColorManaValue" in abilities:
            produces |= set(COLORS)
        types = row["types"].get("types", [])
        facts[row["name"]] = CardFacts(
            tuple(cost["cost"][:5]),
            int(cost["mana_value"]),
            "Land" in types,
            "Instant" in types or "flash" in row["keywords"],
            frozenset(produces),
        )
    return facts


def produced_colors(node: object) -> set[str]:
    """Colors named by any `{"mana": [W, U, B, R, G, C]}` inside an ability."""
    found: set[str] = set()
    if isinstance(node, dict):
        mana = node.get("mana")
        if isinstance(mana, list) and len(mana) == 6:
            found |= {color for color, n in zip(COLORS, mana[:5]) if n}
        for value in node.values():
            found |= produced_colors(value)
    elif isinstance(node, list):
        for value in node:
            found |= produced_colors(value)
    return found


def castable_with(card: CardFacts, sources: Sequence[CardFacts]) -> bool:
    """Approximate: enough sources in total and per colored pip (hybrid ignored)."""
    if card.mana_value > len(sources):
        return False
    return all(
        pips <= sum(color in source.produces for source in sources)
        for color, pips in zip(COLORS, card.colored)
    )


def root_tags(
    obs: managym.Observation, deck: dict[str, int], hand: dict[str, int]
) -> RootTags:
    facts = card_facts()
    blank = CardFacts((0,) * 5, 0, False, False, frozenset())
    permanents = [
        (facts.get(p.characteristics.name, blank), p) for p in obs.opponent_permanents
    ]
    producible = frozenset().union(*(fact.produces for fact, _ in permanents))

    def screwed(name: str) -> bool:
        card = facts.get(name, blank)
        return not card.land and any(
            pips and color not in producible
            for color, pips in zip(COLORS, card.colored)
        )

    late = obs.turn.turn_number >= 4
    untapped = [
        fact for fact, permanent in permanents if fact.land and not permanent.tapped
    ]
    open_mana = obs.turn.active_player_id == obs.agent.id and len(untapped) >= 2
    return RootTags(
        color_screw=late and any(screwed(name) for name in deck),
        screw_in_hand=late and any(screwed(name) for name in hand),
        open_mana=open_mana,
        instant_in_hand=open_mana
        and any(
            facts.get(name, blank).instant_speed
            and castable_with(facts.get(name, blank), untapped)
            for name in hand
        ),
    )


def read_games(games_dir: Path) -> list[tuple[str, GameInputs, bool]]:
    _, games = JournalCursor().read_new_games(games_dir)
    return list(games)


def play_split(
    pools: list[Pool], games_dir: Path, *, surface: str, games: int, seed: int
) -> None:
    if (games_dir / "games.jsonl").is_file():
        return
    print(f"Playing {games} {surface} games into {games_dir}", flush=True)
    play_and_record_closed_games(
        pools,
        games_dir / "games.jsonl",
        num_games=games,
        policy_kind=surface,  # type: ignore[arg-type]
        seed=seed,
    )


def cached_roots(
    games_dir: Path, space: ObservationSpace, *, seed: int
) -> list[HandTrajectory]:
    """Extract each game's roots once, then reread them from the npz cache."""
    path = games_dir / "roots.npz"
    games = read_games(games_dir)
    settings = HandBeliefTraining(
        max_games_buffer=max(1, len(games)), roots_per_seat=ROOTS_PER_SEAT
    )
    data = open_hand_training(settings, space, seed=seed)
    if path.is_file():
        return list(load_hand_buffer(path, data))
    started = perf_counter()
    rng = np.random.default_rng(seed)
    trajectories = []
    rejected: dict[str, str] = {}
    for key, game, skip_trivial in games:
        try:
            trajectory = extract_hand_trajectory(
                game,
                space,
                game_key=key,
                rng=rng,
                roots_per_seat=ROOTS_PER_SEAT,
                skip_trivial=skip_trivial,
            )
        except managym.AgentError as error:
            # MTG-563: the engine can prove more copies than the true deck
            # holds, rejecting the true hypothesis. Drop the game, keep a record.
            rejected[key] = str(error)
            print(f"Skipping {key}: {error}", flush=True)
            continue
        if trajectory is not None and trajectory.roots:
            trajectories.append(trajectory)
    atomic_json(games_dir / REJECTED, rejected)
    save_hand_buffer(deque(trajectories), path)
    roots = sum(len(t.roots) for t in trajectories)
    print(
        f"Extracted {roots} roots from {len(trajectories)} games in "
        f"{perf_counter() - started:.0f}s",
        flush=True,
    )
    return trajectories


def prepare_surface(
    corpus: PoolCorpus,
    out: Path,
    space: ObservationSpace,
    surface: Literal["heuristic", "w64"],
    *,
    games: int,
    dev_games: int,
    held_out_games: int,
) -> SurfaceRoots:
    train_pools, _ = training_pools(corpus)
    held_pools = [pool for pool in corpus.pools if pool.split == "held_out"]
    sizes = {"train": games, "dev": dev_games, "held_out": held_out_games}
    splits = {}
    for split, count in sizes.items():
        games_dir = out / "data" / surface / split
        pools = held_pools if split == "held_out" else train_pools
        play_split(
            pools, games_dir, surface=surface, games=count, seed=SPLIT_SEEDS[split]
        )
        splits[split] = cached_roots(games_dir, space, seed=SPLIT_SEEDS[split])
    return SurfaceRoots(surface, splits["train"], splits["dev"], splits["held_out"])


def annotate_held_out(
    out: Path, surfaces: Sequence[SurfaceRoots]
) -> tuple[dict[str, RootTags], list[LatencyFixture]]:
    """Tag every held-out root and build latency fixtures in one replay walk."""
    path = out / "data/annotations.json"
    if path.is_file():
        return read_annotations(path)
    fmt = managym.format.Limited.of_boosters(["tla"])
    decks = UniformDeckBelief(fmt)
    rng = np.random.default_rng(3)
    tags: dict[str, RootTags] = {}
    fixtures: list[LatencyFixture] = []
    for surface in surfaces:
        keys = [
            (game.game_key, root.decision_index)
            for game in surface.held_out
            for root in game.roots
        ]
        picks = rng.permutation(len(keys))[: LATENCY_ROOTS // len(surfaces)]
        timed = {keys[i] for i in picks}
        roots = set(keys)
        for key, game, skip_trivial in read_games(
            out / "data" / surface.surface / "held_out"
        ):
            for index, env, obs, _ in replay_closed_game(
                game, skip_trivial=skip_trivial
            ):
                if (key, index) not in roots:
                    continue
                viewer = obs.agent.player_index
                hand = dict(env.hand_snapshot(1 - viewer).cards)
                deck = dict(game.players[1 - viewer].decklist)
                tags[root_id(surface.surface, key, index)] = root_tags(obs, deck, hand)
                if (key, index) in timed:
                    conditions = proposed_hands(env, viewer, decks, seed=index)
                    if conditions:
                        fixtures.append(
                            LatencyFixture(surface.surface, key, index, conditions)
                        )
    write_annotations(path, tags, fixtures)
    return tags, fixtures


def proposed_hands(
    env: managym.Env, viewer: int, decks: UniformDeckBelief, *, seed: int
) -> tuple[HandConditions, ...]:
    """Hand conditions of the proposed decks search would sample at this root."""
    history = ViewerHistory.from_observation(
        Observation.from_json(env.semantic_observation_json(viewer))
    )
    try:
        evidence = deck_evidence(env, history, decks.format)
        batch = decks.sample(evidence, count=max(LATENCY_DECKS), seed=seed)
        worlds = hypothesized_worlds(env, batch, decks.format, seed=seed)
    except (ValueError, managym.AgentError):
        return ()
    conditions = []
    for world in worlds.worlds:
        found = hand_conditions(
            world.sample.deck.main, world.engine.hidden_hand_constraints_json(viewer)
        )
        if found is not None and found.hidden_size > 0:
            conditions.append(found)
    return tuple(conditions)


def root_id(surface: str, game_key: str, decision_index: int) -> str:
    return f"{surface}/{game_key}/{decision_index}"


def write_annotations(
    path: Path, tags: dict[str, RootTags], fixtures: list[LatencyFixture]
) -> None:
    atomic_json(
        path,
        {
            "tags": {
                key: list(map(bool, tag_values(tag))) for key, tag in tags.items()
            },
            "fixtures": [
                {
                    "surface": f.surface,
                    "game_key": f.game_key,
                    "decision_index": f.decision_index,
                    "decks": [
                        {
                            "keys": list(deck.keys),
                            "counts": deck.counts.tolist(),
                            "hidden_size": deck.hidden_size,
                        }
                        for deck in f.decks
                    ],
                }
                for f in fixtures
            ],
        },
    )


def tag_values(tag: RootTags) -> tuple[bool, bool, bool, bool]:
    return (tag.color_screw, tag.screw_in_hand, tag.open_mana, tag.instant_in_hand)


def read_annotations(path: Path) -> tuple[dict[str, RootTags], list[LatencyFixture]]:
    payload = json.loads(path.read_text())
    tags = {key: RootTags(*values) for key, values in payload["tags"].items()}
    fixtures = [
        LatencyFixture(
            f["surface"],
            f["game_key"],
            f["decision_index"],
            tuple(
                HandConditions(
                    tuple(deck["keys"]),
                    np.asarray(deck["counts"], dtype=np.int32).reshape(-1, 4),
                    deck["hidden_size"],
                )
                for deck in f["decks"]
            ),
        )
        for f in payload["fixtures"]
    ]
    return tags, fixtures


# ---------------------------------------------------------------------------
# Fitting


@dataclass(frozen=True, slots=True)
class TrainingRoots:
    roots: list[HandTrajectoryRoot]
    weights: np.ndarray  # [roots], equal mass per (surface, turn bucket) stratum


def stratified(surfaces: Sequence[SurfaceRoots]) -> TrainingRoots:
    """Give each nonempty (surface, turn bucket) stratum equal sampling mass."""
    roots: list[HandTrajectoryRoot] = []
    strata: list[tuple[str, str]] = []
    for surface in surfaces:
        for game in surface.train:
            for root in game.roots:
                roots.append(root)
                strata.append((surface.surface, turn_bucket(root.turn)))
    labels = {stratum: i for i, stratum in enumerate(sorted(set(strata)))}
    codes = np.array([labels[s] for s in strata])
    sizes = np.bincount(codes)
    weights = 1.0 / (len(labels) * sizes[codes])
    return TrainingRoots(roots, weights / weights.sum())


def cosine_rate(step: int, total: int, peak: float) -> float:
    progress = min(step / total, 1.0)
    return MIN_LEARNING_RATE + 0.5 * (peak - MIN_LEARNING_RATE) * (
        1 + math.cos(math.pi * progress)
    )


class BlindFilmHead(FilmHead):
    """The no-obs control: FiLM with the board context replaced by zeros.

    Encoding still runs the semantic cards and the definition stream norm, so
    the control keeps card semantics, counts and hand-size scalars.
    """

    def root(
        self,
        prepared: Prepared[torch.Tensor],
        objects: torch.Tensor,
        valid: torch.Tensor,
        queries: torch.Tensor,
        query_valid: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        board, cards = super().root(prepared, objects, valid, queries, query_valid)
        return torch.zeros_like(board), cards


def blind(model: OpponentHandPredictor) -> OpponentHandPredictor:
    """Swap in the no-obs head, keeping its learned weights."""
    config = model.encoder.config
    head = BlindFilmHead(config.hidden_dim, config.num_attention_heads, attend=False)
    head.load_state_dict(model.hand.state_dict())
    model.hand = head.to(device_of(model))
    return model


def build_predictor(
    arm: str, space: ObservationSpace, settings: HandBeliefTraining
) -> OpponentHandPredictor:
    if arm not in ARMS:
        raise ValueError(f"unknown hand head arm {arm!r}")
    head, deck_attention = ARMS[arm]
    model = OpponentHandPredictor(
        ObjectEncoder(space, settings.encoder_config(frontier_model(SMALL))),
        head=head,
        deck_attention=deck_attention,
    )
    return blind(model) if arm == "no_obs" else model


def load_arm(arm: str, path: Path) -> OpponentHandPredictor:
    """Open a fitted arm; plain loading would give `no_obs` its board back."""
    model = load_hand_predictor(path)
    return blind(model) if arm == "no_obs" else model


@dataclass(frozen=True, slots=True)
class DevPoint:
    step: int
    nll: float  # nats per hidden card on the dev roots
    loss: float | None  # mean training cross-entropy since the previous point


def fit_arm(
    arm: str,
    seed: int,
    space: ObservationSpace,
    training: TrainingRoots,
    dev: list[tuple[str, HandTrajectoryRoot]],
    *,
    steps: int,
    path: Path,
) -> tuple[list[DevPoint], int, bool]:
    """Fit to `steps`, extending once to `MAX_STEPS` if dev NLL still moves."""
    settings = HandBeliefTraining(prefixes_per_row=4)
    torch.manual_seed(seed)
    model = build_predictor(arm, space, settings)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=settings.learning_rate,
        weight_decay=settings.weight_decay,
    )
    rng = np.random.default_rng(seed)
    curve = [DevPoint(0, dev_nll(model, dev), None)]
    done, losses, total = 0, [], steps
    started = perf_counter()
    while True:
        while done < total:
            chunk = min(LR_EVERY, total - done)
            for group in optimizer.param_groups:
                group["lr"] = cosine_rate(done, steps, settings.learning_rate)
            losses.append(
                train_steps(
                    model,
                    optimizer,
                    training.roots,
                    rng,
                    steps=chunk,
                    batch_size=settings.batch_size,
                    prefixes_per_row=settings.prefixes_per_row,
                    root_weights=training.weights,
                )
            )
            done += chunk
            if done % DEV_EVERY == 0 or done == total:
                curve.append(
                    DevPoint(done, dev_nll(model, dev), float(np.mean(losses)))
                )
                losses = []
                print(
                    f"{arm} seed {seed}: step {done} dev {curve[-1].nll:.4f} "
                    f"loss {curve[-1].loss:.4f} ({perf_counter() - started:.0f}s)",
                    flush=True,
                )
        converged = has_converged(curve)
        # Only a run long enough to judge convergence earns the extension.
        if converged or total >= MAX_STEPS or steps < CONVERGED_WINDOW:
            break
        total = MAX_STEPS
    save_hand_predictor(model, path)
    return curve, done, converged


def has_converged(curve: Sequence[DevPoint]) -> bool:
    last = curve[-1]
    window = [p for p in curve if p.step <= last.step - CONVERGED_WINDOW]
    return bool(window) and abs(last.nll - window[-1].nll) < CONVERGED_NATS


# ---------------------------------------------------------------------------
# Scoring


def dev_nll(
    model: OpponentHandPredictor, dev: list[tuple[str, HandTrajectoryRoot]]
) -> float:
    roots = [root for _, root in dev]
    scores = score_chunks(model, roots, None, np.random.default_rng(0))
    return sum(scores.predictor) / sum(root.conditions.hidden_size for root in roots)


@dataclass(frozen=True, slots=True)
class HeldOutRoot:
    surface: str
    game_key: str
    root: HandTrajectoryRoot

    @property
    def id(self) -> str:
        return root_id(self.surface, self.game_key, self.root.decision_index)


def held_out_roots(surfaces: Sequence[SurfaceRoots]) -> list[HeldOutRoot]:
    return [
        HeldOutRoot(surface.surface, game.game_key, root)
        for surface in surfaces
        for game in surface.held_out
        for root in game.roots
    ]


def surface_controls(roots: Sequence[HeldOutRoot], seed: int) -> np.ndarray:
    """Shuffle boards across games within each surface and turn bucket."""
    controls = np.empty(len(roots), dtype=np.int64)
    rng = np.random.default_rng(seed)
    for surface in SURFACES:
        rows = np.array([i for i, r in enumerate(roots) if r.surface == surface])
        if not len(rows):
            continue
        pairs = [(roots[i].game_key, roots[i].root) for i in rows]
        controls[rows] = rows[shuffled_indices(pairs, rng)]
    return controls


def replay_held_out(
    out: Path,
    model: OpponentHandPredictor,
    drawn: dict[str, dict[str, int]],
    fixtures: Sequence[LatencyFixture],
    rng: np.random.Generator,
) -> tuple[int, dict[int, list[float]]]:
    """Materialize each sampled hand and time `LearnedHandBelief.sample` per fixture."""
    hands = LearnedHandBelief(model)
    timed = {(f.surface, f.game_key, f.decision_index): f for f in fixtures}
    seconds: dict[int, list[float]] = {m: [] for m in LATENCY_DECKS}
    opened = 0
    warm = False
    for surface in SURFACES:
        games_dir = out / "data" / surface / "held_out"
        if not games_dir.is_dir():
            continue
        for key, game, skip_trivial in read_games(games_dir):
            for index, env, obs, _ in replay_closed_game(
                game, skip_trivial=skip_trivial
            ):
                draw = drawn.get(root_id(surface, key, index))
                if draw is not None:
                    opened += materializes(
                        game, env, obs, draw, int(rng.integers(2**63))
                    )
                fixture = timed.get((surface, key, index))
                if fixture is None:
                    continue
                if not warm:
                    hands.sample(obs, fixture.decks[:1], seed=0)
                    warm = True
                for decks in LATENCY_DECKS:
                    if len(fixture.decks) < decks:
                        continue
                    started = perf_counter()
                    hands.sample(obs, fixture.decks[:decks], seed=index)
                    seconds[decks].append(perf_counter() - started)
    return opened, seconds


@torch.no_grad()
def mlx_parity(path: Path, roots: Sequence[HeldOutRoot]) -> dict[str, object]:
    """Compare first-draw and mid-hand log probabilities and sampled hands across backends."""
    from manabot.backends.mlx.hand_prediction import (
        load_hand_predictor as load_mlx_predictor,
    )

    models = (load_hand_predictor(path), load_mlx_predictor(path))
    worst = 0.0
    same = 0
    for held in roots[:PARITY_ROOTS]:
        root = held.root
        inputs = HandInputs.batch([root.conditions])
        prefix = root.target.copy()
        prefix[np.flatnonzero(prefix)[0]] -= 1
        partial = np.stack([np.zeros_like(prefix), prefix])
        outputs = []
        hands = []
        for model in models:
            encoded = model.encode_for_sampling(root.observation, inputs.definition_ids)
            logp = model.next_card(
                encoded,
                np.zeros(2, dtype=np.int64),
                inputs.select(np.zeros(2, dtype=np.int64)),
                partial,
            )
            outputs.append(np.where(np.isfinite(logp), logp, 0.0))
            hands.append(
                model.draw(
                    encoded,
                    np.zeros(1, dtype=np.int64),
                    inputs,
                    np.random.default_rng(held.root.decision_index),
                )
            )
        worst = max(worst, float(np.abs(outputs[0] - outputs[1]).max()))
        same += bool(np.array_equal(hands[0], hands[1]))
    checked = min(len(roots), PARITY_ROOTS)
    return {"roots": checked, "max_abs_logp": worst, "identical_hands": same}


def score_fit(
    out: Path,
    arm: str,
    path: Path,
    roots: Sequence[HeldOutRoot],
    controls: np.ndarray,
    fixtures: Sequence[LatencyFixture],
    seed: int,
) -> dict[str, object]:
    model = load_arm(arm, path)
    rng = np.random.default_rng(seed)
    started = perf_counter()
    scores = score_chunks(model, [r.root for r in roots], controls, rng, draw=True)
    scored = perf_counter() - started
    drawn = {held.id: hand for held, hand in zip(roots, scores.drawn, strict=True)}
    opened, seconds = replay_held_out(out, model, drawn, fixtures, rng)
    return {
        "predictor": scores.predictor,
        "shuffled": scores.shuffled,
        "exact": scores.exact,
        "materialized": opened,
        "sampled": len(drawn),
        "latency": {
            str(decks): {
                "fixtures": len(times),
                "p50": float(np.quantile(times, 0.5)) if times else None,
                "p95": float(np.quantile(times, 0.95)) if times else None,
            }
            for decks, times in seconds.items()
        },
        # MLX forwards of the challenger heads arrive in a later pass.
        "parity": mlx_parity(path, roots) if ARMS[arm][0] in MLX_HEADS else None,
        "score_seconds": scored,
    }


# ---------------------------------------------------------------------------
# Tables


SLICES: dict[str, Callable[[RootTags], bool]] = {
    "color_screw": lambda t: t.color_screw,
    "color_screw, in hand": lambda t: t.color_screw and t.screw_in_hand,
    "open_mana": lambda t: t.open_mana,
    "open_mana, instant in hand": lambda t: t.open_mana and t.instant_in_hand,
    "open_mana, none in hand": lambda t: t.open_mana and not t.instant_in_hand,
}


def paired_rows(
    index: Sequence[dict[str, object]],
    columns: dict[str, np.ndarray],
    chosen: np.ndarray,
    rng: np.random.Generator,
    *,
    against: Sequence[tuple[str, str]],
) -> dict[str, object] | None:
    """Nats per hidden card per column, with game-resampled paired deltas."""
    if not chosen.any():
        return None
    games = np.array([str(index[i]["game"]) for i in np.flatnonzero(chosen)])
    names = list(columns)
    values = np.column_stack(
        [np.array([index[i]["hidden"] for i in np.flatnonzero(chosen)], dtype=float)]
        + [columns[name][chosen] for name in names]
    )
    keys, codes = np.unique(games, return_inverse=True)
    totals = np.zeros((len(keys), values.shape[1]))
    np.add.at(totals, codes, values)
    replicates = totals[rng.integers(len(keys), size=(1_000, len(keys)))].sum(axis=1)
    density = totals.sum(axis=0)[1:] / totals.sum(axis=0)[0]
    sampled = replicates[:, 1:] / replicates[:, :1]
    row: dict[str, object] = {
        "games": len(keys),
        "roots": int(chosen.sum()),
        "hidden_cards": int(totals[:, 0].sum()),
    }
    row.update({name: float(value) for name, value in zip(names, density)})
    for left, right in against:
        if left not in columns or right not in columns:
            continue
        i, j = names.index(left), names.index(right)
        delta = sampled[:, i] - sampled[:, j]
        row[f"{left}-{right}"] = float(density[i] - density[j])
        row[f"{left}-{right}_95"] = np.quantile(delta, [0.025, 0.975]).tolist()
    return row


def arm_tables(payload: dict[str, object]) -> dict[str, dict[str, object]]:
    """Per arm: seed-mean NLL by surface × (turn bucket or slice), paired by root."""
    index = payload["roots"]
    assert isinstance(index, list)
    fits = payload["fits"]
    assert isinstance(fits, dict)
    physical = np.array([r["physical"] for r in index])
    by_arm: dict[str, list[dict[str, object]]] = {}
    for name, fit in sorted(fits.items()):
        by_arm.setdefault(str(fit["arm"]), []).append(fit)
    means = {
        arm: {
            column: np.mean([np.asarray(f["scores"][column]) for f in runs], axis=0)
            for column in ("predictor", "shuffled")
        }
        for arm, runs in by_arm.items()
    }
    surfaces = np.array([r["surface"] for r in index])
    buckets = np.array([r["bucket"] for r in index])
    tags = [RootTags(*r["tags"]) if r["tags"] is not None else None for r in index]
    groups: dict[str, np.ndarray] = {"all": np.ones(len(index), dtype=bool)}
    groups.update({bucket: buckets == bucket for bucket in TURNS})
    for name, rule in SLICES.items():
        groups[name] = np.array([t is not None and rule(t) for t in tags])
    tables: dict[str, dict[str, object]] = {}
    for arm, columns in means.items():
        named = {"physical": physical, **columns}
        if "no_obs" in means and arm != "no_obs":
            named["no_obs"] = means["no_obs"]["predictor"]
        rng = np.random.default_rng(0)
        table: dict[str, object] = {}
        for surface in (*SURFACES, "both"):
            on = surfaces == surface if surface != "both" else np.ones(len(index), bool)
            for group, mask in groups.items():
                table[f"{surface}|{group}"] = paired_rows(
                    index,
                    named,
                    on & mask,
                    rng,
                    against=(
                        ("predictor", "shuffled"),
                        ("predictor", "physical"),
                        ("predictor", "no_obs"),
                    ),
                )
        tables[arm] = table
    return tables


def print_summary(payload: dict[str, object]) -> None:
    tables = arm_tables(payload)
    fits = payload["fits"]
    assert isinstance(fits, dict)
    print(
        "Nats per hidden card, both surfaces (seed mean; Δ = predictor − control, 95% game bootstrap)"
    )
    print(
        f"{'arm':<16}{'group':<28}{'roots':>7}{'physical':>10}{'predictor':>10}  Δ shuffled              Δ physical              Δ no_obs"
    )
    for arm, table in tables.items():
        for key, row in table.items():
            surface, group = key.split("|")
            if surface != "both":
                continue
            if row is None:
                print(f"{arm:<16}{group:<28}{0:>7}  (no held-out roots)")
                continue
            low, high = row["predictor-shuffled_95"]
            plow, phigh = row["predictor-physical_95"]
            no_obs = ""
            if "predictor-no_obs" in row:
                nlow, nhigh = row["predictor-no_obs_95"]
                no_obs = f"  {row['predictor-no_obs']:+.4f} [{nlow:+.4f},{nhigh:+.4f}]"
            print(
                f"{arm:<16}{group:<28}{row['roots']:>7}{row['physical']:>10.4f}"
                f"{row['predictor']:>10.4f}  {row['predictor-shuffled']:+.4f} "
                f"[{low:+.4f},{high:+.4f}]  {row['predictor-physical']:+.4f} "
                f"[{plow:+.4f},{phigh:+.4f}]{no_obs}"
            )
    for name, fit in sorted(fits.items()):
        scores = fit["scores"]
        latency = " ".join(
            f"{decks}:{stats['p50'] * 1e3:.1f}/{stats['p95'] * 1e3:.1f}ms"
            for decks, stats in scores["latency"].items()
            if stats["p50"] is not None
        )
        parity = scores["parity"]
        mlx = (
            "no MLX head"
            if parity is None
            else f"MLX max |Δlog p| {parity['max_abs_logp']:.2e}, identical hands "
            f"{parity['identical_hands']}/{parity['roots']}"
        )
        print(
            f"{name}: steps {fit['steps']} converged {fit['converged']} · latency p50/p95 {latency} · "
            f"materialized {scores['materialized']}/{scores['sampled']} · {mlx}"
        )


# ---------------------------------------------------------------------------
# Commands


def run(
    corpus: PoolCorpus,
    out: Path,
    *,
    arms: Sequence[str],
    seeds: int,
    games: int,
    dev_games: int,
    held_out_games: int,
    steps: int,
) -> None:
    torch.set_num_threads(2)
    space = ObservationSpace(OBSERVATION)
    surfaces = [
        prepare_surface(
            corpus,
            out,
            space,
            surface,
            games=games,
            dev_games=dev_games,
            held_out_games=held_out_games,
        )
        for surface in SURFACES
    ]
    tags, fixtures = annotate_held_out(out, surfaces)
    training = stratified(surfaces)
    dev = [
        (surface.surface, root)
        for surface in surfaces
        for game in surface.dev
        for root in game.roots
    ]
    roots = held_out_roots(surfaces)
    controls = surface_controls(roots, seed=4)
    index = [
        {
            "id": held.id,
            "surface": held.surface,
            "game": f"{held.surface}/{held.game_key}",
            "bucket": turn_bucket(held.root.turn),
            "hidden": held.root.conditions.hidden_size,
            "physical": physical_hand_nll(
                held.root.conditions.available, held.root.target
            ),
            "tags": list(tag_values(tags[held.id])) if held.id in tags else None,
        }
        for held in roots
    ]
    print(
        f"{len(training.roots)} training roots, {len(dev)} dev roots, "
        f"{len(roots)} held-out roots, {len(fixtures)} latency fixtures",
        flush=True,
    )
    fits: dict[str, object] = {}
    for arm in arms:
        for seed in range(seeds):
            name = f"{arm}-s{seed}"
            folder = out / "fits" / name
            record = folder / "fit.json"
            if record.is_file():
                fits[name] = json.loads(record.read_text())
                continue
            folder.mkdir(parents=True, exist_ok=True)
            started = perf_counter()
            curve, done, converged = fit_arm(
                arm, seed, space, training, dev, steps=steps, path=folder / CHECKPOINT
            )
            fit_seconds = perf_counter() - started
            scores = score_fit(
                out, arm, folder / CHECKPOINT, roots, controls, fixtures, seed
            )
            fits[name] = {
                "arm": arm,
                "seed": seed,
                "steps": done,
                "converged": converged,
                "fit_seconds": fit_seconds,
                "dev": [[p.step, p.nll, p.loss] for p in curve],
                "scores": scores,
            }
            atomic_json(record, fits[name])
    payload = {
        "games": {"train": games, "dev": dev_games, "held_out": held_out_games},
        "training_roots": len(training.roots),
        "dev_roots": len(dev),
        "rejected_games": {
            surface: {
                split: json.loads(
                    (out / "data" / surface / split / REJECTED).read_text()
                )
                for split in SPLIT_SEEDS
            }
            for surface in SURFACES
        },
        "capacity_overflows": {
            surface.surface: sum(
                game.capacity_overflows
                for game in (*surface.train, *surface.dev, *surface.held_out)
            )
            for surface in surfaces
        },
        "roots": index,
        "fits": fits,
    }
    atomic_json(out / "scores.json", payload)
    print_summary(payload)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    commands = parser.add_subparsers(dest="command", required=True)
    fit = commands.add_parser(
        "run", help="extract roots, fit arms and score held-out hands"
    )
    fit.add_argument("--arms", nargs="+", choices=ARMS, default=list(ARMS))
    fit.add_argument("--seeds", type=int, default=3)
    fit.add_argument("--games", type=int, default=4_000)
    fit.add_argument("--dev-games", type=int, default=50)
    fit.add_argument("--held-out-games", type=int, default=400)
    fit.add_argument("--steps", type=int, default=7_000)
    fit.add_argument("--out", type=Path, default=OUT)
    show = commands.add_parser("report", help="print the tables from scores.json")
    show.add_argument("--in", dest="source", type=Path, default=OUT)
    args = parser.parse_args(argv)
    if args.command == "report":
        print_summary(json.loads((args.source / "scores.json").read_text()))
        return
    if (
        min(args.games, args.dev_games, args.steps, args.seeds) < 1
        or args.held_out_games < 2
    ):
        fit.error(
            "request positive games, dev games, steps and seeds, and two held-out games"
        )
    path = corpus_path()
    if not path.is_file():
        parser.error(
            f"fetch the trophy corpus with `uv run --extra artifacts python -m manabot.data fetch {POOLS}`"
        )
    run(
        PoolCorpus.read(path),
        args.out,
        arms=args.arms,
        seeds=args.seeds,
        games=args.games,
        dev_games=args.dev_games,
        held_out_games=args.held_out_games,
        steps=args.steps,
    )


if __name__ == "__main__":
    main()
