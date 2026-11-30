"""Live-gameplay opponent deck hypothesizer benchmark and closed-root demo on TLA.

Trains `OpponentDeckHypothesizer` strictly from completed closed-decklist games
recorded through `managym.recording` (`games/*.jsonl`) with zero external corpus
passed to the learner, and compares against both Same-Stream EM (64) and
Full-Corpus EM (64) on sequestered held-out TLA pools and closed games.
"""

from __future__ import annotations

import argparse
from collections import Counter
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import replace
import json
from pathlib import Path
from time import perf_counter
from typing import Literal

import numpy as np

from experiments.deck_belief_scores import (
    BASELINE,
    CALIBRATION_SAMPLES,
    REVEAL_COUNTS,
    ROOT_BANDS,
    SAMPLE_COUNTS,
    DeckStatistics,
    HeldOutDeck,
    calibration_scores,
    density_tables,
    feasibility_at_root,
    uniform_rows,
)
from experiments.tla_trophies import POOLS, ROOT, corpus_path, deck
from experiments.tla_trophies_kickstart import TEACHER
from manabot.belief.deck_belief import (
    DeckBelief,
    DeckEvidence,
    ExactDeckDensity,
    Format,
    FormatCards,
    UniformDeckBelief,
    deck_counts,
    format_cards,
)
from manabot.belief.deck_data import (
    DeckSnapshotBatchPolicy,
    DeckSnapshotPair,
    corpus_decks,
    reveal,
    reveal_at,
    validation_ids,
)
from manabot.belief.deck_eval import score_deck_arm
from manabot.belief.deck_gameplay import (
    PublicEventLog,
)
from manabot.belief.deck_hypothesis import (
    DeckBeliefTraining,
    LearnedDeckBelief,
)
from manabot.belief.deck_mixture import MixtureDeckBelief, fit_archetype_mixture
from manabot.belief.state import ViewerHistory
from manabot.infra.artifacts import StoredArtifact, materialize_artifact
from manabot.infra.files import atomic_output
from manabot.pools import Pool, PoolCorpus
from manabot.sim.search.deck_worlds import closed_flat_mc_scores
from manabot.verify.text_observation import keep_opening_hands
import managym
from managym.academy.card_faces import colors
from managym.bots import DEFAULT_MAX_PLAYOUT_STEPS
from managym.decision import Observation, PublicCommitment
from managym.disclosure import DecklistDisclosure
from managym.recording import GameEnd, GameInputs, GameRecord, PlayerSetup

DATA = ROOT / "experiments/data/deck_belief"
LIVE_DIR = DATA / "live_run"
CHECKPOINT_NAME = "opponent-deck-hypothesizer.safetensors"
COLLECTION_SEED = 0
ROOT_WORLDS = 3
ROOT_ROLLOUTS = 4
ROOT_SEARCH_SEED = 7


def training_pools(corpus: PoolCorpus) -> tuple[list[Pool], list[Pool]]:
    train = [pool for pool in corpus.pools if pool.split == "train"]
    validation = validation_ids([pool.id for pool in train])
    return (
        [pool for pool in train if pool.id not in validation],
        [pool for pool in train if pool.id in validation],
    )


def snapshot_pairs(pools: Sequence[Pool]) -> list[DeckSnapshotPair]:
    """Use every target once, borrowing the first pool as the odd pool's viewer."""
    pairs: list[DeckSnapshotPair] = []
    for index in range(0, len(pools), 2):
        first = pools[index]
        has_partner = index + 1 < len(pools)
        second = pools[index + 1] if has_partner else pools[0]
        pairs.append(
            DeckSnapshotPair(
                (first.id, second.id),
                (deck(first).player(), deck(second).player()),
                (0, 1) if has_partner else (0,),
            )
        )
    return pairs


class HeuristicSnapshotPolicy:
    """Keep independent heuristic state for both seats of one active game."""

    def __init__(self) -> None:
        self.heuristics = (
            managym.Heuristic(max_actions=64),
            managym.Heuristic(max_actions=64),
        )

    def reset(self) -> None:
        for heuristic in self.heuristics:
            heuristic.reset()

    def __call__(self, observations: Sequence[managym.Observation]) -> list[int]:
        (obs,) = observations
        return [self.heuristics[obs.agent.player_index].select_action(obs)]


@contextmanager
def w64_snapshot_policy() -> Iterator[DeckSnapshotBatchPolicy]:
    from manabot.backends.torch.checkpoint import load_checkpoint

    artifact = TEACHER.artifact
    assert artifact.sha256 is not None and artifact.size_bytes is not None
    path = materialize_artifact(
        StoredArtifact(
            uri=artifact.uri, sha256=artifact.sha256, bytes=artifact.size_bytes
        )
    )
    agent, space = load_checkpoint(str(path), live_tokens=True)
    with agent.inference_scope() as scope:

        def act(observations: Sequence[managym.Observation]) -> list[int]:
            batch = managym.encode_observation_batch(
                observations, space.layout, space.config.action_overflow
            )
            return scope.infer(batch).logits.argmax(axis=1).tolist()

        yield act


_ENGINE_ERRORS = (managym.AgentError, managym.ObservationCapacity)


def _select_actions_resilient(
    policy: DeckSnapshotBatchPolicy,
    observations: Sequence[managym.Observation],
) -> list[int | None]:
    """Run batched policy inference, falling back per-game on capacity/engine errors."""
    try:
        return [int(a) for a in policy(observations)]
    except _ENGINE_ERRORS:
        if len(observations) == 1:
            return [None]
        out: list[int | None] = []
        for obs in observations:
            try:
                out.append(int(policy([obs])[0]))
            except _ENGINE_ERRORS:
                out.append(None)
        return out


def training_deck_counts(
    corpus: PoolCorpus, fmt: Format
) -> tuple[np.ndarray, tuple[str, ...]]:
    return deck_counts([example.main for example in corpus_decks(corpus, "train")], fmt)


def baselines(corpus: PoolCorpus) -> None:
    fmt = managym.format.Limited.of_boosters(["tla"])
    counts, keys = training_deck_counts(corpus, fmt)
    arms: dict[str, ExactDeckDensity] = {"Uniform": UniformDeckBelief(fmt)}
    for components in (1, 64):
        mixture = fit_archetype_mixture(counts, keys, components=components)
        arms[f"EM ({components})"] = MixtureDeckBelief(mixture, fmt)

    rng = np.random.default_rng(0)
    shuffles = [
        reveal(example.main, rng) for example in corpus_decks(corpus, "held_out")
    ]
    print(f"Held-out nats per draw ({len(counts):,} train, {len(shuffles):,} held out)")
    print(f"{'Known':>5}" + "".join(f"{name:>12}" for name in arms), flush=True)
    for known in REVEAL_COUNTS:
        reveals = [reveal_at(cards, known) for cards in shuffles]
        losses: list[str] = []
        for belief in arms.values():
            metrics = score_deck_arm(belief, reveals, samples=0)
            assert metrics.nats_per_draw is not None
            losses.append(f"{metrics.nats_per_draw:12.3f}")
        print(f"{known:5}" + "".join(losses), flush=True)

    game, obs = authored_root("closed")
    show_closed_root(game, obs, arms, seed=ROOT_SEARCH_SEED)


def play_and_record_closed_games(
    pools: Sequence[Pool],
    games_path: Path,
    *,
    num_games: int,
    policy_kind: Literal["w64", "heuristic"],
    seed: int = 0,
    batch_size: int = 32,
    max_steps: int = DEFAULT_MAX_PLAYOUT_STEPS,
    on_batch: object | None = None,
) -> dict[str, int | float]:
    """Play closed-decklist games and write `GameRecord` JSONL lines in `self_play` format.

    Pairs train-split pools without replacement across epochs so distinct decks
    are covered before repeats.
    """
    games_path.parent.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)

    # Build pair schedule covering distinct pools before repeats.
    pair_indices: list[tuple[int, int]] = []
    n_pools = len(pools)
    while len(pair_indices) < num_games:
        order = rng.permutation(n_pools)
        for i in range(0, n_pools - 1, 2):
            pair_indices.append((int(order[i]), int(order[i + 1])))
            if len(pair_indices) >= num_games:
                break

    started = perf_counter()
    completed = errors = capped = 0

    def _run_with_policy(
        policy: DeckSnapshotBatchPolicy,
        *,
        effective_batch: int,
        reset_cb: object | None = None,
    ) -> None:
        nonlocal completed, errors, capped
        with games_path.open("w", encoding="utf-8") as handle:
            for group_start in range(0, len(pair_indices), effective_batch):
                group = pair_indices[group_start : group_start + effective_batch]
                active: list[
                    tuple[
                        int,
                        managym.Env,
                        managym.Observation,
                        list[PlayerSetup],
                        list[int],
                    ]
                ] = []
                for offset, (a_idx, b_idx) in enumerate(group):
                    if callable(reset_cb):
                        reset_cb()
                    game_seed = seed + group_start + offset
                    p0 = deck(pools[a_idx]).player()
                    p1 = deck(pools[b_idx]).player()
                    setup = managym.GameSetup(
                        [p0, p1], decklists="closed", mana_payment=("auto", "auto")
                    )
                    try:
                        env = managym.Env(seed=game_seed, skip_trivial=True)
                        obs, _ = env.reset(setup)
                    except managym.AgentError:
                        errors += 1
                        continue
                    active.append(
                        (
                            game_seed,
                            env,
                            obs,
                            [
                                PlayerSetup.retain(p0, "closed", mana_payment="auto"),
                                PlayerSetup.retain(p1, "closed", mana_payment="auto"),
                            ],
                            [],
                        )
                    )
                finished_inputs: list[GameInputs] = []
                for _ in range(max_steps):
                    if not active:
                        break
                    chosen = _select_actions_resilient(
                        policy, [item[2] for item in active]
                    )
                    next_active = []
                    for (g_seed, env, _obs, setups, actions), action in zip(
                        active, chosen, strict=True
                    ):
                        if action is None:
                            errors += 1
                            continue
                        actions.append(action)
                        try:
                            new_obs, _, done, truncated, _ = env.step(action)
                        except _ENGINE_ERRORS:
                            errors += 1
                            continue
                        if done:
                            finished_inputs.append(
                                GameInputs(
                                    seed=g_seed,
                                    players=setups,
                                    actions=actions,
                                    end=GameEnd(
                                        status="complete", winner=env.winner_index()
                                    ),
                                )
                            )
                            completed += 1
                        elif truncated:
                            capped += 1
                        else:
                            next_active.append((g_seed, env, new_obs, setups, actions))
                    active = next_active
                capped += len(active)
                for gi in finished_inputs:
                    rec = GameRecord(
                        mode="vector",
                        operation="step",
                        games=[gi],
                        skip_trivial=True,
                        identities={},
                        context={"policy": policy_kind},
                        seconds=0.0,
                    )
                    handle.write(rec.model_dump_json(by_alias=True) + "\n")
                handle.flush()
                if callable(on_batch):
                    on_batch(group_start + len(group), completed)

    if policy_kind == "w64":
        with w64_snapshot_policy() as w64_policy:
            _run_with_policy(w64_policy, effective_batch=batch_size)
    else:
        heur = HeuristicSnapshotPolicy()
        _run_with_policy(heur, effective_batch=1, reset_cb=heur.reset)

    return {
        "requested": num_games,
        "completed": completed,
        "errors": errors,
        "capped": capped,
        "seconds": perf_counter() - started,
    }


def collect_held_out_gameplay_rows(
    pools: Sequence[Pool],
    decks: Mapping[str, managym.Deck],
    cards: FormatCards,
    beliefs: Mapping[str, DeckBelief],
    *,
    policy_name: str,
    policy: DeckSnapshotBatchPolicy | None = None,
    seed: int = COLLECTION_SEED,
) -> tuple[list[HeldOutDeck], dict[str, object], dict[str, object]]:
    """Play sequestered held-out closed games recording full viewer-safe `DeckGameplayContext`."""
    name_to_idx = {name: i for i, name in enumerate(cards.names)}
    num_cards = len(cards.names)
    pairs = snapshot_pairs(pools)
    feasibility: dict[str, Counter[str]] = {name: Counter() for name in beliefs}
    heuristic = None
    batch_size = 16
    if policy is None:
        heuristic = HeuristicSnapshotPolicy()
        policy = heuristic
        batch_size = 1

    started = perf_counter()
    inspection_seconds = 0.0
    rows: list[HeldOutDeck] = []
    errors = capped = completed = hidden_exile_skipped = 0
    pools_seen: set[str] = set()

    for group_start in range(0, len(pairs), batch_size):
        group = pairs[group_start : group_start + batch_size]
        active: list[dict[str, object]] = []
        finished: list[dict[str, object]] = []
        for offset, pair in enumerate(group):
            idx = group_start + offset
            if heuristic is not None:
                heuristic.reset()
            if idx % 64 == 0:
                print(f"  {policy_name} held-out game {idx}/{len(pairs)}", flush=True)
            g_seed = seed + idx
            try:
                env = managym.Env(seed=g_seed)
                obs, _ = env.reset(
                    managym.GameSetup(
                        pair.players, decklists="closed", mana_payment=("auto", "auto")
                    )
                )
            except managym.AgentError:
                errors += 1
                continue
            active.append(
                {
                    "pair": pair,
                    "seed": g_seed,
                    "env": env,
                    "obs": obs,
                    "log": PublicEventLog(name_to_idx=name_to_idx, num_cards=num_cards),
                    "seen": (set(), set()),
                    "rows": [],
                    "roots": {},
                }
            )
        for _ in range(DEFAULT_MAX_PLAYOUT_STEPS):
            if not active:
                break
            admitted = []
            for state in active:
                env = state["env"]
                obs = state["obs"]
                pair = state["pair"]
                log = state["log"]
                assert isinstance(env, managym.Env)
                assert isinstance(obs, managym.Observation)
                assert isinstance(pair, DeckSnapshotPair)
                assert isinstance(log, PublicEventLog)
                viewer = 0 if obs.agent.player_index == 0 else 1
                target = 1 - viewer
                try:
                    known = env.known_decklist(viewer)
                    hidden_slots = env.hidden_slot_classes(viewer)
                except managym.AgentError:
                    errors += 1
                    continue
                if target in pair.target_seats:
                    main_k = known.known_main
                    side_k = known.known_sideboard
                    exile_cnt = sum(s.count for s in hidden_slots)
                    key = (
                        frozenset(main_k.items()),
                        frozenset(side_k.items()),
                        exile_cnt,
                    )
                    seen_sets = state["seen"]
                    assert isinstance(seen_sets, tuple)
                    if key not in seen_sets[viewer]:
                        seen_sets[viewer].add(key)
                        ctx = log.snapshot(obs, viewer=viewer)
                        target_id = pair.pool_ids[target]
                        full_deck = decks[target_id]
                        if exile_cnt == 0:
                            evidence = DeckEvidence(
                                cards.format_identity,
                                sum(full_deck.main.values()),
                                sum(full_deck.sideboard.values()),
                                main_k,
                                side_k,
                                gameplay=ctx,
                            )
                            residual = dict(Counter(full_deck.main) - Counter(main_k))
                            state["rows"].append(  # type: ignore[union-attr]
                                HeldOutDeck(target_id, evidence, residual)
                            )
                        else:
                            hidden_exile_skipped += 1
                        # Retain one snapshot root per ROOT_BAND for feasibility check.
                        from bisect import bisect_right

                        band = bisect_right(ROOT_BANDS, sum(main_k.values())) - 1
                        roots_map = state["roots"]
                        assert isinstance(roots_map, dict)
                        if band >= 0 and band not in roots_map:
                            from manabot.belief.deck_data import DeckSnapshot

                            snap_row = DeckSnapshot(
                                target_pool_id=target_id,
                                viewer_pool_id=pair.pool_ids[viewer],
                                seed=int(state["seed"]),  # type: ignore[arg-type]
                                viewer_seat=viewer,
                                turn=int(obs.turn.turn_number),
                                known_main=dict(sorted(main_k.items())),
                                known_sideboard=dict(sorted(side_k.items())),
                                hidden_exile=exile_cnt,
                            )
                            roots_map[band] = (snap_row, env.snapshot())
                admitted.append(state)
            active = []
            if not admitted:
                break
            actions = _select_actions_resilient(
                policy, [s["obs"] for s in admitted]  # type: ignore[misc]
            )
            for state, action in zip(admitted, actions, strict=True):
                if action is None:
                    errors += 1
                    continue
                env = state["env"]
                obs = state["obs"]
                log = state["log"]
                assert isinstance(env, managym.Env)
                assert isinstance(obs, managym.Observation)
                assert isinstance(log, PublicEventLog)
                log.record_action(obs, action)
                try:
                    new_obs, _, done, truncated, _ = env.step(action)
                except _ENGINE_ERRORS:
                    errors += 1
                    continue
                state["obs"] = new_obs
                if done:
                    finished.append(state)
                    completed += 1
                elif truncated:
                    capped += 1
                else:
                    active.append(state)
        capped += len(active)
        for state in finished:
            game_rows = state["rows"]
            assert isinstance(game_rows, list)
            rows.extend(game_rows)
            for r in game_rows:
                pools_seen.add(r.pool_id)
            roots_map = state["roots"]
            assert isinstance(roots_map, dict)
            if roots_map:
                t_ins = perf_counter()
                for root in roots_map.values():
                    feasibility_at_root(root, beliefs, feasibility)
                inspection_seconds += perf_counter() - t_ins

    return (
        rows,
        {
            "seconds": perf_counter() - started - inspection_seconds,
            "feasibility_seconds": inspection_seconds,
            "games": completed,
            "errors": errors,
            "capped": capped,
            "snapshots": len(rows),
            "hidden_exile": hidden_exile_skipped,
            "pools": len(pools_seen),
        },
        {name: dict(counts) for name, counts in feasibility.items()},
    )


def shuffle_gameplay_within_k(
    rows: Sequence[HeldOutDeck], *, seed: int = 99
) -> list[HeldOutDeck]:
    """Permute `DeckGameplayContext` across roots with identical known count K."""
    rng = np.random.default_rng(seed)
    by_k: dict[int, list[int]] = {}
    for i, row in enumerate(rows):
        by_k.setdefault(row.known, []).append(i)
    shuffled = list(rows)
    for idxs in by_k.values():
        if len(idxs) < 2:
            continue
        perm = rng.permutation(idxs)
        for dst, src in zip(idxs, perm, strict=True):
            shuffled[dst] = HeldOutDeck(
                rows[dst].pool_id,
                replace(rows[dst].evidence, gameplay=rows[src].evidence.gameplay),
                rows[dst].residual,
            )
    return shuffled


def run_live_benchmark(
    corpus: PoolCorpus,
    *,
    num_games: int,
    policy_kind: Literal["w64", "heuristic"],
    consolidation_steps: int,
    device: str,
    seed: int,
    out_dir: Path,
    eval_samples: int = CALIBRATION_SAMPLES,
    held_out_limit: int | None = None,
) -> dict[str, object]:
    """Play live closed games, train `OpponentDeckHypothesizer` strictly from `games/*.jsonl`, and score."""
    import torch

    from manabot.backends.torch.deck_hypothesis_fit import (
        create_deck_hypothesis_trainer,
        publish_checkpoint,
        step_from_games,
        train_steps,
    )

    out_dir.mkdir(parents=True, exist_ok=True)
    games_dir = out_dir / "games"
    games_path = games_dir / "live.jsonl"
    fmt = managym.format.Limited.of_boosters(["tla"])
    cards = format_cards(fmt)
    fit_pools, _val_pools = training_pools(corpus)
    held_pools = [p for p in corpus.pools if p.split == "held_out"]
    if held_out_limit is not None:
        held_pools = held_pools[:held_out_limit]
    held_decks = {p.id: deck(p) for p in held_pools}

    cfg = DeckBeliefTraining(
        format_kind="limited_boosters",
        format_sets=("tla",),
        max_games_buffer=max(4096, num_games),
        max_games_per_update=64,
        roots_per_seat=8,
        warmup_games=32,
        steps_per_update=8,
        batch_size=128,
        prefixes_per_row=2,
        trajectory_fraction=0.5,
        learning_rate=1e-3,
        weight_decay=1e-4,
    )
    trainer = create_deck_hypothesis_trainer(cfg, seed=seed, device=device, fmt=fmt)

    # 1. Stream closed-decklist games into games/live.jsonl, ingesting & training incrementally!
    if games_path.is_file():
        print(f"Reusing existing recorded games at {games_path}", flush=True)
        play_stats: dict[str, int | float] = {"reused": 1}
        while True:
            metrics = step_from_games(trainer, games_dir)
            if metrics["deck_belief/games_ingested_step"] == 0:
                break
            if trainer.games_ingested % 512 < 64:
                print(
                    f"  ingested {trainer.games_ingested:,} games | steps={trainer.steps} | "
                    f"loss={metrics.get('deck_belief/loss', float('nan')):.4f}",
                    flush=True,
                )
    else:
        print(
            f"Playing {num_games:,} closed TLA games with {policy_kind} -> {games_path}",
            flush=True,
        )

        def _on_batch(attempted: int, completed: int) -> None:
            if completed - trainer.games_ingested >= 64:
                metrics = step_from_games(trainer, games_dir)
                if completed % 256 < 64:
                    print(
                        f"  played {attempted}/{num_games} (completed={completed}) | "
                        f"ingested={trainer.games_ingested} | steps={trainer.steps} | "
                        f"loss={metrics.get('deck_belief/loss', float('nan')):.4f}",
                        flush=True,
                    )

        play_stats = play_and_record_closed_games(
            fit_pools,
            games_path,
            num_games=num_games,
            policy_kind=policy_kind,
            seed=seed,
            on_batch=_on_batch,
        )
        # Drain any remaining completed games in the journal.
        while True:
            metrics = step_from_games(trainer, games_dir)
            if metrics["deck_belief/games_ingested_step"] == 0:
                break

    print(
        f"Live stream ingested {trainer.games_ingested:,} games "
        f"({trainer.buffer.num_roots:,} trajectory roots, {trainer.steps} online steps). "
        f"Running {consolidation_steps} consolidation steps on {device}...",
        flush=True,
    )
    t_fit = perf_counter()
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        trainer.optimizer, T_max=max(1, consolidation_steps), eta_min=1e-4
    )
    chunk = 250
    done_steps = 0
    while done_steps < consolidation_steps:
        take = min(chunk, consolidation_steps - done_steps)
        m = train_steps(trainer, steps=take)
        for _ in range(take):
            scheduler.step()
        done_steps += take
        print(
            f"  consolidation {done_steps:4d}/{consolidation_steps} | "
            f"loss={m.get('deck_belief/loss', float('nan')):.4f} | "
            f"{perf_counter() - t_fit:.1f}s",
            flush=True,
        )

    ckpt_path = publish_checkpoint(trainer, out_dir / CHECKPOINT_NAME)
    print(f"Saved live hypothesizer checkpoint to {ckpt_path}", flush=True)

    # 2. Build comparison arms: Full-Corpus EM (64), Same-Stream EM (64), Live Hypothesizer
    full_counts, keys = training_deck_counts(corpus, fmt)
    full_em = MixtureDeckBelief(fit_archetype_mixture(full_counts, keys), fmt)

    stream_decks = np.stack([d for g in trainer.buffer.games for d in g.seat_decks])
    stream_em = MixtureDeckBelief(fit_archetype_mixture(stream_decks, keys), fmt)

    learned_ctx = LearnedDeckBelief(trainer.model, fmt, use_gameplay=True)
    learned_counts = LearnedDeckBelief(trainer.model, fmt, use_gameplay=False)

    # 3. Evaluate on Uniform held-out reveals (873 pools)
    u_rows = uniform_rows(held_decks, cards)
    u_arms: dict[str, Sequence[DeckBelief]] = {
        BASELINE: [full_em],
        "Same-Stream EM (64)": [stream_em],
        "Hypothesizer (live)": [learned_counts],
    }
    print(f"\nScoring uniform surface ({len(u_rows):,} rows)...", flush=True)
    u_buckets, u_pooled = density_tables(u_arms, u_rows, perms=8, seed=0)

    # Calibration on K=0 and K=12 (200 held-out pools for crisp speed)
    stats = DeckStatistics.from_format(cards)
    u_calibration: dict[str, object] = {}
    for k in SAMPLE_COUNTS:
        sub = [r for r in u_rows if r.known == k][:200]
        u_calibration[str(k)] = {
            name: calibration_scores(arm[0], sub, cards, stats, samples=eval_samples)
            for name, arm in u_arms.items()
        }

    # 4. Evaluate on Held-Out Closed Games (w64 and heuristic) WITH DeckGameplayContext!
    game_surfaces: dict[str, object] = {}
    feas_beliefs: dict[str, DeckBelief] = {
        BASELINE: full_em,
        "Same-Stream EM (64)": stream_em,
        "Hypothesizer (live+context)": learned_ctx,
    }
    for surface_name in ("w64", "heuristic"):
        print(f"\nCollecting {surface_name} held-out closed games...", flush=True)
        if surface_name == "w64":
            with w64_snapshot_policy() as w64_pol:
                g_rows, g_timing, g_feas = collect_held_out_gameplay_rows(
                    held_pools,
                    held_decks,
                    cards,
                    feas_beliefs,
                    policy_name=surface_name,
                    policy=w64_pol,
                )
        else:
            g_rows, g_timing, g_feas = collect_held_out_gameplay_rows(
                held_pools,
                held_decks,
                cards,
                feas_beliefs,
                policy_name=surface_name,
            )

        g_arms: dict[str, Sequence[DeckBelief]] = {
            BASELINE: [full_em],
            "Same-Stream EM (64)": [stream_em],
            "Hypothesizer (live+context)": [learned_ctx],
            "Hypothesizer (counts-only)": [learned_counts],
        }
        g_buckets, g_pooled = density_tables(g_arms, g_rows, perms=4, seed=0)

        # Shuffled-context control: permute DeckGameplayContext within identical K.
        shuffled_rows = shuffle_gameplay_within_k(g_rows, seed=99)
        _, shuf_pooled = density_tables(
            {
                BASELINE: [full_em],
                "Hypothesizer (shuffled-context)": [learned_ctx],
            },
            shuffled_rows,
            perms=4,
            seed=0,
        )
        game_surfaces[surface_name] = {
            "collection": g_timing,
            "feasibility": g_feas,
            "buckets": g_buckets,
            "pooled": g_pooled,
            "shuffled_context_pooled": shuf_pooled["arms"][
                "Hypothesizer (shuffled-context)"
            ],
        }

    result: dict[str, object] = {
        "policy": policy_kind,
        "device": device,
        "seed": seed,
        "play_stats": play_stats,
        "games_ingested": trainer.games_ingested,
        "stream_deck_sightings": len(stream_decks),
        "unique_stream_decks": len({tuple(d.tolist()) for d in stream_decks}),
        "buffer_roots": trainer.buffer.num_roots,
        "total_steps": trainer.steps,
        "checkpoint": str(ckpt_path),
        "surfaces": {
            "uniform": {
                "buckets": u_buckets,
                "pooled": u_pooled,
                "calibration": u_calibration,
            },
            **game_surfaces,
        },
    }
    report_path = out_dir / "live_scores.json"
    write_report_json(report_path, result)
    print(f"\nWrote live benchmark results to {report_path}", flush=True)
    return result


def write_report_json(path: Path, result: object) -> None:
    with atomic_output(path) as output:
        output.write((json.dumps(result, indent=2, allow_nan=False) + "\n").encode())


def authored_root(
    decklists: DecklistDisclosure,
) -> tuple[managym.Env, managym.Observation]:
    game = managym.Env(seed=42)
    players = [
        managym.authored_deck_setup("ur-lessons-vs-gw-allies", key)
        for key in ("ur_lessons", "gw_allies")
    ]
    obs, _ = game.reset(
        managym.GameSetup(players, decklists=decklists, mana_payment=("auto", "auto"))
    )
    obs = keep_opening_hands(game, obs)
    for _ in range(3):
        play_land = next(
            index
            for index, offer in enumerate(obs.action_space.actions)
            if offer.action_type == managym.ActionEnum.PRIORITY_PLAY_LAND
        )
        obs = game.step(play_land)[0]
    return game, obs


def root_commitments(observation: Observation) -> tuple[PublicCommitment, ...]:
    assert observation.decision is not None
    return tuple(
        PublicCommitment.from_payload(offer["public_commitment"])
        for offer in observation.decision.offers
    )


def show_action_scores(
    commitments: Sequence[PublicCommitment], scores: Sequence[float]
) -> None:
    for commitment, score in zip(commitments, scores, strict=True):
        verb = commitment.kind.replace("_", " ").capitalize()
        action = f"{verb} {commitment.card}" if commitment.card else verb
        print(f"  {action}: {score:.3f}")


def show_closed_root(
    game: managym.Env,
    obs: managym.Observation,
    arms: Mapping[str, DeckBelief],
    *,
    seed: int,
) -> None:
    viewer = obs.agent.player_index
    observation = Observation.from_json(game.semantic_observation_json(viewer))
    history = ViewerHistory.from_observation(observation)
    commitments = root_commitments(observation)
    known = ", ".join(
        f"{count} {name}"
        for name, count in sorted(game.known_decklist(viewer).known_main.items())
    )
    print(f"\nClosed TLA root, turn {obs.turn.turn_number}, seat {viewer}")
    print(f"Known opponent main-deck cards: {known or 'none'}")

    definitions = {
        card["name"]: card
        for card in json.loads(managym.card_definitions_json())
        if not card["is_token"]
    }
    for arm, belief in arms.items():
        result = closed_flat_mc_scores(
            game, belief, history, decks=ROOT_WORLDS, rollouts=ROOT_ROLLOUTS, seed=seed
        )
        print(
            f"\n{arm} | ESS {result.ess:.2f} | {result.infeasible} infeasible | "
            f"{result.exhausted} exhausted | {result.simulations} rollouts, "
            f"{result.cap_hits} capped"
        )
        for index, sample in enumerate(result.batch.samples, start=1):
            lands = 0
            by_color: Counter[str] = Counter()
            for name, count in sample.deck.main.items():
                definition = definitions[name]
                if "Land" in definition["types"]["types"]:
                    lands += count
                else:
                    for color in colors(definition):
                        by_color[color] += count
            color_counts = " ".join(f"{color} {by_color[color]}" for color in "WUBRG")
            print(
                f"  Deck {index}: {lands} lands | nonland copies by color {color_counts}"
            )
        show_action_scores(commitments, result.scores)


def load_demo_hypothesizer(fmt: Format, checkpoint: Path | None) -> DeckBelief:
    from manabot.backends.torch.deck_hypothesis import (
        OpponentDeckHypothesizer,
        load_deck_hypothesizer,
    )

    path = LIVE_DIR / CHECKPOINT_NAME if checkpoint is None else checkpoint
    if path.is_file():
        return LearnedDeckBelief(load_deck_hypothesizer(path, fmt), fmt)
    return LearnedDeckBelief(OpponentDeckHypothesizer(fmt).eval(), fmt)


def demo(corpus: PoolCorpus, *, seed: int, checkpoint: Path | None = None) -> None:
    if not 0 <= seed < 2**64:
        raise ValueError("--seed must be an unsigned 64-bit integer")
    fmt = managym.format.Limited.of_boosters(["tla"])
    mixture = fit_archetype_mixture(*training_deck_counts(corpus, fmt))
    beliefs: dict[str, DeckBelief] = {
        "Uniform": UniformDeckBelief(fmt),
        BASELINE: MixtureDeckBelief(mixture, fmt),
        "Hypothesizer (live)": load_demo_hypothesizer(fmt, checkpoint),
    }

    game, obs = authored_root("closed")
    show_closed_root(game, obs, beliefs, seed=seed)

    open_game, open_obs = authored_root("open")
    viewer = open_obs.agent.player_index
    observation = Observation.from_json(open_game.semantic_observation_json(viewer))
    scores, simulations, caps = open_game.flat_mc_scores(
        ROOT_WORLDS, ROOT_ROLLOUTS, seed
    )
    print(f"\nOpen-decklist ceiling | {simulations} rollouts, {caps} capped")
    show_action_scores(root_commitments(observation), scores)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser(
        "baselines", help="score the three deck priors and show a closed root"
    )
    live = commands.add_parser(
        "live",
        help="play closed games, train OpponentDeckHypothesizer from games/*.jsonl, and score",
    )
    live.add_argument("--games", type=int, default=4000)
    live.add_argument("--policy", choices=("w64", "heuristic"), default="w64")
    live.add_argument("--steps", type=int, default=2500)
    live.add_argument("--device", default="mps")
    live.add_argument("--seed", type=int, default=0)
    live.add_argument("--out", type=Path, default=LIVE_DIR)
    live.add_argument("--samples", type=int, default=CALIBRATION_SAMPLES)
    live.add_argument("--held-out-limit", type=int, default=None)

    demo_parser = commands.add_parser(
        "demo", help="compare closed deck beliefs with the open-decklist ceiling"
    )
    demo_parser.add_argument(
        "--seed",
        type=int,
        default=ROOT_SEARCH_SEED,
        help="deck sampling and rollout seed",
    )
    demo_parser.add_argument("--checkpoint", type=Path, default=None)

    args = parser.parse_args(argv)
    path = corpus_path()
    if not path.is_file():
        parser.error(
            f"the trophy corpus {path} is missing. Fetch it with "
            f"`uv run --extra artifacts python -m manabot.data fetch {POOLS}`."
        )
    corpus = PoolCorpus.read(path)
    if args.command == "live":
        run_live_benchmark(
            corpus,
            num_games=args.games,
            policy_kind=args.policy,
            consolidation_steps=args.steps,
            device=args.device,
            seed=args.seed,
            out_dir=args.out,
            eval_samples=args.samples,
            held_out_limit=args.held_out_limit,
        )
    elif args.command == "demo":
        demo(corpus, seed=args.seed, checkpoint=args.checkpoint)
    else:
        baselines(corpus)


if __name__ == "__main__":
    main()
