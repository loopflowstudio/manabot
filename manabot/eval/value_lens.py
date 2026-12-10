"""Measure critic error against independent continuations of held-out positions.

Capture one acting-viewer root per completed game. The pilot decides slice
membership, and two separate scoring halves estimate squared calibration error
without counting their finite-rollout noise as critic error.
"""

from collections import Counter
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from itertools import batched
from pathlib import Path
from typing import Annotated, Literal

import numpy as np
from pydantic import Field, model_validator

from manabot.env.match import Match
from manabot.eval.policy_games import (
    DecisionWave,
    Failure,
    PolicyGame,
    play_policy_games,
)
from manabot.infra.config import MatchConfig
from manabot.infra.files import atomic_json
from manabot.infra.identity import SHA256_PATTERN, StrictModel
from manabot.model.world import validate_agent_decks
from manabot.policy.inference import PolicyEvaluator, V11Policy
from manabot.policy.spans import ObservationSelection
import managym
from managym.enums import ZoneEnum

MAX_GAME_STEPS = 10_000
DECILES = 10
Continuation = Literal["parent", "self"]


class LensCapture(StrictModel):
    games: int = Field(gt=0)
    roots: int = Field(gt=0)
    streams: int = Field(gt=0)
    pilot: int = Field(default=16, gt=0)
    half: int = Field(default=16, gt=0)
    max_steps: int = Field(default=MAX_GAME_STEPS, gt=0)
    seed: int = Field(default=78801, ge=0)

    @model_validator(mode="after")
    def _enough_games(self) -> "LensCapture":
        if self.roots > self.games:
            raise ValueError("root quota exceeds the opening game budget")
        return self


class ValueLensRoot(StrictModel):
    replay: str
    # Vector branches need an opening in every lane, even those whose root
    # exceeds the encoder's capacity. The native replay owns the actual root.
    match: MatchConfig
    seat: Literal[0, 1]
    progress: float = Field(ge=0, le=1)
    full_turn: int = Field(ge=0)
    hand: tuple[int, int]  # acting viewer, opponent
    creatures: tuple[int, int]

    def restore(self) -> managym.GameSnapshot:
        snapshot = managym.GameSnapshot.from_replay_json(self.replay)
        if snapshot.acting_player != self.seat or not snapshot.skip_trivial:
            raise ValueError("cached replay is not a decision for its recorded seat")
        return snapshot


def capture_stratified_roots(
    policy: PolicyEvaluator[V11Policy],
    games: Iterable[PolicyGame],
    *,
    count: int,
    streams: int,
    rng: np.random.Generator,
    max_steps: int = MAX_GAME_STEPS,
) -> tuple[list[ValueLensRoot], Counter[Failure | Literal["no_decision"]]]:
    """Take at most one root per game, targeting deciles in input order among completed games."""
    if count < 1:
        raise ValueError("root count must be positive")
    roots: list[ValueLensRoot] = []
    failures: Counter[Failure | Literal["no_decision"]] = Counter()
    for batch in batched(games, streams):
        commands: list[list[int]] = [[] for _ in batch]

        def visit(_vector: managym.VectorEnv, wave: DecisionWave) -> None:
            for slot, action in zip(wave.slots, wave.actions, strict=True):
                commands[slot].append(int(action))

        outcomes = play_policy_games(
            policy.policy.observation_space,
            batch,
            rng.bit_generator.random_raw(len(batch)).tolist(),
            policy.prepare,
            policy.forward,
            visit,
            max_steps=max_steps,
            censor_game_errors=True,
        )
        for game, actions, outcome in zip(batch, commands, outcomes, strict=True):
            if outcome.failure:
                failures[outcome.failure] += 1
            elif not actions:
                failures["no_decision"] += 1
            elif len(roots) < count:
                target = len(roots) % DECILES
                progress = np.arange(len(actions)) / max(1, len(actions) - 1)
                deciles = np.minimum((progress * DECILES).astype(int), DECILES - 1)
                indices = np.flatnonzero(deciles == target)
                # Very short games can skip a decile. Keep the nearest decision
                # and report its actual progress rather than labeling the quota.
                index = (
                    int(rng.choice(indices))
                    if len(indices)
                    else int(np.abs(progress - (target + 0.5) / DECILES).argmin())
                )
                roots.append(
                    _capture_root(policy, game, actions[:index], float(progress[index]))
                )
        if len(roots) == count:
            break
    return roots, failures


def _capture_root(
    policy: PolicyEvaluator[V11Policy],
    game: PolicyGame,
    prefix: Sequence[int],
    progress: float,
) -> ValueLensRoot:
    # Replay selected commands once, rather than cloning a native game and its
    # growing history at every candidate decision before the length is known.
    config = policy.policy.observation_space.config
    env = managym.Env(
        seed=game.seed,
        decision_memory=config.max_decision_records > 0,
        decision_memory_include_own=config.decision_memory_include_own,
    )
    obs, _ = env.reset(game.setup)
    for action in prefix:
        obs, _, terminated, truncated, _ = env.step(action)
        if terminated or truncated:
            raise RuntimeError("held-out prefix ended before its selected decision")
    snapshot = env.snapshot()
    seat = snapshot.acting_player
    if seat not in (0, 1):
        raise RuntimeError("held-out root has no acting seat")
    if obs.agent.player_index != seat:
        raise RuntimeError("held-out observation is not for the acting seat")
    setup = game.setup
    return ValueLensRoot(
        replay=snapshot.to_replay_json(),
        match=MatchConfig.from_players(
            setup[0],
            setup[1],
            decklists=setup.decklists,
            mana_floats=setup.mana_floats,
            mana_payment=setup.mana_payment,
        ),
        seat=seat,
        progress=progress,
        full_turn=(obs.turn.turn_number + 1) // 2,
        hand=(
            obs.agent.zone_counts[ZoneEnum.HAND],
            obs.opponent.zone_counts[ZoneEnum.HAND],
        ),
        creatures=(
            sum(p.characteristics.card_types.is_creature for p in obs.agent_permanents),
            sum(
                p.characteristics.card_types.is_creature
                for p in obs.opponent_permanents
            ),
        ),
    )


type Outcome = Annotated[float, Field(ge=0, le=1)]
type Outcomes = tuple[Outcome | None, ...]


class RootRolloutResult(StrictModel):
    root: ValueLensRoot
    # A terminal draw scores 0.5. A censored outcome is JSON null, read as NaN.
    pilot: Outcomes
    half_a: Outcomes
    half_b: Outcomes


class RootPack(StrictModel):
    parent_sha256: str = Field(pattern=SHA256_PATTERN)
    seed: int = Field(ge=0)
    max_steps: int = Field(gt=0)
    roots: tuple[RootRolloutResult, ...] = Field(min_length=1)

    @model_validator(mode="after")
    def _validate_draw_budget(self) -> "RootPack":
        pilot = len(self.roots[0].pilot)
        half = len(self.roots[0].half_a)
        if not (pilot and half) or any(
            (len(r.pilot), len(r.half_a), len(r.half_b)) != (pilot, half, half)
            for r in self.roots
        ):
            raise ValueError(
                "every cached root needs the same pilot and split-half budgets"
            )
        return self


def capture_root_pack(
    policy: PolicyEvaluator[V11Policy],
    parent_sha256: str,
    groups: Sequence[Sequence[managym.Deck]],
    capture: LensCapture,
) -> tuple[RootPack, Counter[Failure | Literal["no_decision"]]]:
    """Play closed-deck mirrors and freeze the pilot and both scoring halves."""
    if policy.policy.value_semantic != "signed_outcome":
        raise ValueError("value lens requires a signed-outcome critic")
    deal_seed, capture_seed, branch_seed = np.random.SeedSequence(capture.seed).spawn(3)
    rng = np.random.default_rng(deal_seed)
    config = policy.policy.observation_space.config

    def games() -> Iterable[PolicyGame]:
        # Balance populations without tying their order to progress deciles.
        for index in rng.permutation(np.arange(capture.games) % len(groups)):
            group = groups[index]
            a, b = rng.choice(len(group), size=2, replace=False)
            players = (group[a].player(), group[b].player())
            validate_agent_decks(policy.policy, players)
            yield PolicyGame(
                managym.GameSetup(
                    players,
                    decklists="closed",
                    mana_floats=(config.mana_floats,) * 2,
                    mana_payment=(config.mana_payment,) * 2,
                ),
                int(rng.bit_generator.random_raw()),
            )

    roots, failures = capture_stratified_roots(
        policy,
        games(),
        count=capture.roots,
        streams=capture.streams,
        rng=np.random.default_rng(capture_seed),
        max_steps=capture.max_steps,
    )
    if not roots:
        raise ValueError(f"no completed held-out decisions to branch: {dict(failures)}")
    seed = int(branch_seed.generate_state(1, np.uint64)[0])
    results = run_split_half_rollouts(
        policy,
        roots,
        pilot=capture.pilot,
        half=capture.half,
        streams=capture.streams,
        seed=seed,
        max_steps=capture.max_steps,
    )
    return RootPack(
        parent_sha256=parent_sha256,
        seed=seed,
        max_steps=capture.max_steps,
        roots=results,
    ), failures


def save_root_pack(path: Path, pack: RootPack) -> None:
    """Atomically create a private pack containing complete native replay inputs."""
    atomic_json(path, pack.model_dump(mode="json"), overwrite=False)


def load_root_pack(path: Path) -> RootPack:
    return RootPack.model_validate_json(path.read_bytes())


def run_split_half_rollouts(
    policy: PolicyEvaluator[V11Policy],
    roots: Sequence[ValueLensRoot],
    *,
    pilot: int,
    half: int,
    streams: int,
    seed: int,
    max_steps: int = MAX_GAME_STEPS,
) -> tuple[RootRolloutResult, ...]:
    """Branch with separate native and policy seeds for every continuation.

    A zero pilot is used for candidate self-rollouts. The scoring seed streams
    stay fixed when the pilot is omitted, allowing paired checkpoint reads.
    """
    if pilot < 0 or half < 1:
        raise ValueError(
            "rollouts need a nonnegative pilot and positive scoring halves"
        )
    snapshots = [root.restore() for root in roots]
    games = [
        _root_game(policy, root, snapshot)
        for root, snapshot in zip(roots, snapshots, strict=True)
    ]
    memory = policy.policy.observation_space.config.max_decision_records > 0
    outcomes: list[list[float | None]] = [[] for _ in roots]
    # Spawn once per root, then once per lane group. Seed assignment does not
    # depend on the batch size or on survival of any continuation.
    requests = (
        (i, int(shuffle), int(sample))
        for i, root_seed in enumerate(np.random.SeedSequence(seed).spawn(len(roots)))
        for size, group_seed in zip(
            (pilot, half, half), root_seed.spawn(3), strict=True
        )
        for shuffle, sample in group_seed.generate_state(2 * size, np.uint64).reshape(
            -1, 2
        )
    )
    for batch in batched(requests, streams):
        settled = play_policy_games(
            policy.policy.observation_space,
            [games[i] for i, _, _ in batch],
            [sample for _, _, sample in batch],
            policy.prepare,
            policy.forward,
            _ignore_wave,
            max_steps=max_steps,
            branches=[
                managym.SlotLoad.snapshot(
                    slot,
                    snapshots[i],
                    managym.RestoreOptions.shuffle_libraries(
                        shuffle,
                        enable_decision_memory=memory,
                    ),
                )
                for slot, (i, shuffle, _) in enumerate(batch)
            ],
            censor_game_errors=True,
        )
        for (i, _, _), result in zip(batch, settled, strict=True):
            outcomes[i].append(
                None
                if result.failure
                else 0.5
                if result.winner is None
                else float(result.winner == roots[i].seat)
            )
    return tuple(
        RootRolloutResult(
            root=root,
            pilot=tuple(outcome[:pilot]),
            half_a=tuple(outcome[pilot : pilot + half]),
            half_b=tuple(outcome[pilot + half :]),
        )
        for root, outcome in zip(roots, outcomes, strict=True)
    )


def _ignore_wave(_vector: managym.VectorEnv, _wave: DecisionWave) -> None:
    pass


def _root_game(
    policy: PolicyEvaluator[V11Policy],
    root: ValueLensRoot,
    snapshot: managym.GameSnapshot,
) -> PolicyGame:
    setup = Match(root.match).to_rust()
    validate_agent_decks(policy.policy, setup)
    return PolicyGame(setup, snapshot.seed)


def score_critic_on_roots(
    policy: PolicyEvaluator[V11Policy],
    roots: Sequence[ValueLensRoot],
    *,
    streams: int,
) -> np.ndarray:
    """Read signed critic values through the candidate's own observation layout."""
    if policy.policy.value_semantic != "signed_outcome":
        raise ValueError("value lens requires a signed-outcome critic")
    space = policy.policy.observation_space
    predictions = np.full(len(roots), np.nan)
    for batch in batched(enumerate(roots), streams):
        positions: list[int] = []
        rows: list[tuple[managym.ObservationBatch, int]] = []
        for i, root in batch:
            snapshot = root.restore()
            validate_agent_decks(policy.policy, Match(root.match).to_rust())
            try:
                encoded = managym.encode_observation_batch(
                    [snapshot.restore()],
                    space.layout,
                    space.config.action_overflow,
                )
            except managym.ObservationCapacity:
                continue
            positions.append(i)
            rows.append((encoded, 0))
        if rows:
            _, values = policy.forward(
                policy.prepare(
                    ObservationSelection(space, tuple(rows)),
                )
            )
            if values.shape != (len(rows),) or not np.isfinite(values).all():
                raise ValueError("critic must return one finite signed value per root")
            predictions[positions] = np.clip((values + 1) / 2, 0, 1)
    return predictions


@dataclass(frozen=True)
class SliceMetrics:
    n: int
    gap_mse: float = np.nan
    gap_mse_se: float = np.nan
    gap_rmse_pp: float = np.nan
    irreducible_var: float = np.nan
    bias_pp: float = np.nan  # outcome minus prediction
    corr: float = np.nan
    miss20_pct: float = np.nan
    sign_flip_pct: float = np.nan


@dataclass(frozen=True)
class ValueLensReport:
    roots: int
    critic_reads: int
    pilot_rollouts: int
    scoring_rollouts: int
    failed_pilot_rollouts: int
    failed_scoring_rollouts: int
    slices: dict[str, SliceMetrics]


def score_root_pack(
    policy: PolicyEvaluator[V11Policy],
    pack: RootPack,
    *,
    streams: int,
    continuations: Sequence[Continuation],
) -> dict[Continuation, ValueLensReport]:
    """Read each critic once. Replaying halves never changes the parent pilot."""
    roots = [row.root for row in pack.roots]
    predictions = score_critic_on_roots(policy, roots, streams=streams)
    reports = {}
    for mode in continuations:
        results = pack.roots
        if mode == "self":
            scoring = run_split_half_rollouts(
                policy,
                roots,
                pilot=0,
                half=len(results[0].half_a),
                streams=streams,
                seed=pack.seed,
                max_steps=pack.max_steps,
            )
            results = tuple(
                rerun.model_copy(update={"pilot": parent.pilot})
                for parent, rerun in zip(results, scoring, strict=True)
            )
        reports[mode] = summarize_value_lens(predictions, results)
    return reports


def summarize_value_lens(
    predictions: np.ndarray,
    results: Sequence[RootRolloutResult],
) -> ValueLensReport:
    """Average root-wise products, never selecting roots by a scoring half."""
    if predictions.shape != (len(results),):
        raise ValueError("expected one prediction per root")
    pilot = np.asarray([_outcome_moment(r.pilot) for r in results])
    a = np.asarray([_outcome_moment(r.half_a) for r in results])
    b = np.asarray([_outcome_moment(r.half_b) for r in results])
    second_moment = np.asarray(
        [
            (
                _outcome_moment(r.half_a, square=True)
                + _outcome_moment(r.half_b, square=True)
            )
            / 2
            for r in results
        ]
    )
    eligible = np.isfinite(predictions) & np.isfinite(a) & np.isfinite(b)
    contested = (pilot >= 0.15) & (pilot <= 0.85)
    turns = np.asarray([r.root.full_turn for r in results])
    deciles = np.asarray(
        [min(int(r.root.progress * DECILES), DECILES - 1) for r in results]
    )
    mid = (turns >= 2) & (turns <= 7)
    masks = {
        "overall": np.ones(len(results), dtype=bool),
        "contested (15-85%)": contested,
        "contested midgame (T2-7)": contested & mid,
        "contested before late (T2-5)": contested & (turns >= 2) & (turns <= 5),
        "contested late (T6+)": contested & (turns >= 6),
        "T0-1": turns <= 1,
        "T2-4": (turns >= 2) & (turns <= 4),
        "T5-7": (turns >= 5) & (turns <= 7),
        "T8+": turns >= 8,
        **{f"decile_{i}": deciles == i for i in range(DECILES)},
        "opponent hand 0-1 (T2-7)": mid
        & np.asarray([r.root.hand[1] <= 1 for r in results], dtype=bool),
        "behind board + ahead hand (T2-7)": mid
        & np.asarray(
            [
                r.root.creatures[0] < r.root.creatures[1]
                and r.root.hand[0] > r.root.hand[1]
                for r in results
            ],
            dtype=bool,
        ),
    }
    return ValueLensReport(
        roots=len(results),
        critic_reads=int(np.isfinite(predictions).sum()),
        pilot_rollouts=sum(len(r.pilot) for r in results),
        scoring_rollouts=sum(len(r.half_a) + len(r.half_b) for r in results),
        failed_pilot_rollouts=sum(r.pilot.count(None) for r in results),
        failed_scoring_rollouts=sum(
            r.half_a.count(None) + r.half_b.count(None) for r in results
        ),
        slices={
            name: _slice_metrics(predictions, a, b, second_moment, eligible & mask)
            for name, mask in masks.items()
        },
    )


def _outcome_moment(outcomes: Outcomes, *, square: bool = False) -> float:
    finite = [x * x if square else x for x in outcomes if x is not None]
    return sum(finite) / len(finite) if finite else np.nan


def _slice_metrics(
    predictions: np.ndarray,
    a: np.ndarray,
    b: np.ndarray,
    second_moment: np.ndarray,
    mask: np.ndarray,
) -> SliceMetrics:
    pred, pa, pb = predictions[mask], a[mask], b[mask]
    n = len(pred)
    if not n:
        return SliceMetrics(n=0)
    target = (pa + pb) / 2
    root_gaps = (pred - pa) * (pred - pb)
    gap_mse = float(root_gaps.mean())
    return SliceMetrics(
        n=n,
        gap_mse=gap_mse,
        gap_mse_se=float(root_gaps.std(ddof=1) / np.sqrt(n)) if n >= 2 else np.nan,
        gap_rmse_pp=100 * np.sqrt(max(0, gap_mse)),
        # E[Y^2] - E[Y]^2 also handles half-credit draws. Only the cross
        # product of independent means estimates the second term unbiasedly.
        irreducible_var=float((second_moment[mask] - pa * pb).mean()),
        bias_pp=100 * float((target - pred).mean()),
        corr=float(np.corrcoef(pred, target)[0, 1])
        if n >= 3 and np.ptp(pred) > 0 and np.ptp(target) > 0
        else np.nan,
        miss20_pct=100 * float((np.abs(target - pred) > 0.20).mean()),
        sign_flip_pct=100
        * float(
            (
                ((pred < 0.35) & (target > 0.65)) | ((pred > 0.65) & (target < 0.35))
            ).mean()
        ),
    )
