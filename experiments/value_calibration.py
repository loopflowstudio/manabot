"""Value-head (V) calibration, 32-rollout decomposition, and impatience diagnostics.

Evaluates a frozen policy checkpoint on TLA trophy decks across four diagnostic
tracks:

1. **Overall, phase, and progress calibration:** vectorized self-play (held-out
   and optional train split) plus optional native heuristic v4 games, reporting
   20-bin reliability curves, deal-clustered ECE, Murphy Brier decomposition,
   ROC-AUC, slope, elapsed-turn vs. turns-remaining accuracy, length-normalized
   progress (0-100%), and early-leader comeback rates.
2. **Conditional subgroup bias:** deal-bootstrapped bias (`true - pred`) sliced
   by board-vs-hand tension, low life vs. hand size, unplayable high-MV cards in
   hand, and even-board hand differential.
3. **32-rollout true-p*(s) scatter and variance decomposition:** captures
   independent root snapshots across Turns 0-7 and runs K `shuffle_libraries`
   rollouts per root to separate total Brier into irreducible future-draw/policy
   variance vs. unbiased split-half gap to `p*(s_both_hands)`, plus inspection
   of the largest `|V - p_K|` misses with exact hands and boards.
4. **Actor filtering and impatience:** measures Main 1 vs. Main 2 vs.
   opponent-turn spell casting and per-action-type retention/advantage under
   `policy_lambda` in `{0.5, 0.95, 1.0}` and top-25% `|A|` filtering.

Entry points:
    uv run --extra mlx python -m experiments.value_calibration run --checkpoint PATH --out-dir DIR
    uv run --with matplotlib python -m experiments.value_calibration plot --data-dir DIR --out-dir DIR
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
import time
from typing import Any, Literal

import numpy as np
from numpy.typing import NDArray

from experiments import tla_trophies as trophies
from manabot.backends import resolve
from manabot.env.match import Match as GameMatch
from manabot.env.observation import ACTION_TYPE_DIM, ObservationSpace, step_buffers
from manabot.policy.returns import transition_gae
from manabot.policy.spans import ObservationSelection
import managym

TRAIN_SEED = 1_492_900
MAX_GAME_STEPS = 4_000
BackendName = Literal["mlx", "torch"]
PrecisionName = Literal["float32", "bfloat16", "tf32", "bf16"]


# -- Data records -------------------------------------------------------------


@dataclass(frozen=True)
class GameSpec:
    """One scheduled evaluation game and which seats are scored."""

    game_id: int
    deal_index: int
    leg: int
    seed: int
    setup: managym.GameSetup
    player_policies: tuple[str, str]
    agent_seats: tuple[int, ...]


@dataclass
class RootSample:
    """One captured mid-game or opening root state for multi-rollout scoring."""

    game_id: int
    deal_index: int
    seat: int
    full_turn: int
    v: float
    pred: float
    my_life: int
    opp_life: int
    my_hand: int
    opp_hand: int
    my_creatures: int
    opp_creatures: int
    my_power: int
    opp_power: int
    my_lands: int
    opp_lands: int
    my_hand_max_mv: int
    snapshot: managym.GameSnapshot
    parent_outcome: float = -1.0


@dataclass(frozen=True)
class CalibrationSummary:
    """Aggregate reliability, Murphy Brier decomposition, and ranking metrics."""

    n: int
    mean_pred: float
    mean_true: float
    bias_pp: float
    ece_pp: float
    ece_ci_lo: float
    ece_ci_hi: float
    brier: float
    reliability: float
    resolution: float
    uncertainty: float
    bss: float
    auc: float
    slope: float
    overshoot_pct: float


# -- Match construction & CSR feature extraction ------------------------------


def build_specs(
    split: Literal["held_out", "train"],
    deals: int,
    opponent: Literal["self", "heuristic"],
) -> list[GameSpec]:
    """Build four crossed deck/seat legs per TLA trophy deal."""
    pools = trophies.playable(split)
    needed = 2 * deals
    if len(pools) < needed:
        raise ValueError(f"{split} has {len(pools)} pools, need {needed}")
    corpus_sha = trophies.corpus_input().sha256
    specs: list[GameSpec] = []
    game_id = 0
    for idx in range(deals):
        deal = trophies.held_out_deal(idx)
        if split == "train":
            deal = deal.model_copy(update={"seed": TRAIN_SEED + idx})
        pairing = trophies.held_out_pairing(
            deal, pools, corpus_sha, arena=f"v-cal-{split}"
        )
        for leg in range(4):
            setup = GameMatch(pairing.matchup.match(leg)).to_rust()
            if opponent == "self":
                policies = ("agent", "agent")
                agent_seats: tuple[int, ...] = (0, 1)
            else:
                ckpt_seat = leg % 2
                policies = (
                    ("agent", "heuristic") if ckpt_seat == 0 else ("heuristic", "agent")
                )
                agent_seats = (ckpt_seat,)
            specs.append(
                GameSpec(
                    game_id=game_id,
                    deal_index=idx,
                    leg=leg,
                    seed=deal.seed,
                    setup=setup,
                    player_policies=policies,
                    agent_seats=agent_seats,
                )
            )
            game_id += 1
    return specs


def _csr_dtypes(space: ObservationSpace) -> dict[str, np.dtype[Any]]:
    return {
        key: np.dtype([(name, dt) for name, dt, _ in space.layout.csr_fields[key]])
        for key in (
            "agent_player",
            "opponent_player",
            "agent_cards",
            "agent_permanents",
            "opponent_permanents",
            "actions",
        )
    }


def _extract_batch_features(
    batch: managym.ObservationBatch,
    dtypes: dict[str, np.dtype[Any]],
    action_type_names: list[str],
    pass_idx: int,
    cast_idx: int,
) -> dict[str, Any]:
    """Decode board, hand, life, phase, and legal-action features from one batch."""
    tables = batch.tables()
    ap = np.frombuffer(tables["agent_player"][2], dtype=dtypes["agent_player"])
    op = np.frombuffer(tables["opponent_player"][2], dtype=dtypes["opponent_player"])
    n_rows = len(ap)

    half_turn = np.rint(ap["turn"] * 20.0).astype(np.int16)
    full_turn = ((half_turn + 1) // 2).astype(np.int16)
    my_life = np.rint(ap["life"] * 20.0).astype(np.int16)
    opp_life = np.rint(op["life"] * 20.0).astype(np.int16)
    my_hand = np.rint(ap["hand_count"] * 60.0).astype(np.int16)
    opp_hand = np.rint(op["hand_count"] * 60.0).astype(np.int16)
    is_active = (ap["is_active"] > 0.5).astype(np.bool_)
    phase_main1 = (ap["phase_precombat_main"] > 0.5).astype(np.bool_)
    phase_main2 = (ap["phase_postcombat_main"] > 0.5).astype(np.bool_)
    action_counts = np.asarray(batch.action_counts, dtype=np.int16)

    def perm_stats(
        key: str,
    ) -> tuple[NDArray[np.int16], NDArray[np.int16], NDArray[np.int16]]:
        _, off_b, data_b = tables[key]
        off = np.frombuffer(off_b, dtype=np.int32)
        arr = np.frombuffer(data_b, dtype=dtypes[key])
        creatures = np.zeros(n_rows, dtype=np.int16)
        power = np.zeros(n_rows, dtype=np.int16)
        lands = np.zeros(n_rows, dtype=np.int16)
        if len(arr) == 0:
            return creatures, power, lands
        is_c = arr["is_creature"] > 0.5
        is_l = arr["is_land"] > 0.5
        pw = np.where(is_c, np.rint(arr["power"] * 10.0), 0.0).astype(np.int32)
        c_i = is_c.astype(np.int32)
        l_i = is_l.astype(np.int32)
        for r in range(n_rows):
            a, b = int(off[r]), int(off[r + 1])
            if b > a:
                creatures[r] = int(c_i[a:b].sum())
                power[r] = int(pw[a:b].sum())
                lands[r] = int(l_i[a:b].sum())
        return creatures, power, lands

    my_creatures, my_power, my_lands = perm_stats("agent_permanents")
    opp_creatures, opp_power, opp_lands = perm_stats("opponent_permanents")

    _, c_off_b, c_data_b = tables["agent_cards"]
    c_off = np.frombuffer(c_off_b, dtype=np.int32)
    c_arr = np.frombuffer(c_data_b, dtype=dtypes["agent_cards"])
    hand_nonlands = np.zeros(n_rows, dtype=np.int16)
    hand_max_mv = np.zeros(n_rows, dtype=np.int16)
    hand_high_mv = np.zeros(n_rows, dtype=np.int16)
    hand_unplayable_high_mv = np.zeros(n_rows, dtype=np.int16)
    if len(c_arr) > 0:
        in_hand = c_arr["zone_hand"] > 0.5
        is_nonland = in_hand & (c_arr["is_land"] < 0.5)
        mv = np.rint(c_arr["mana_value"] * 10.0).astype(np.int16)
        for r in range(n_rows):
            a, b = int(c_off[r]), int(c_off[r + 1])
            if b > a:
                nl = is_nonland[a:b]
                if nl.any():
                    mvs = mv[a:b][nl]
                    hand_nonlands[r] = int(len(mvs))
                    hand_max_mv[r] = int(mvs.max())
                    hand_high_mv[r] = int((mvs >= 4).sum())
                    hand_unplayable_high_mv[r] = int(
                        ((mvs >= 4) & (mvs > my_lands[r])).sum()
                    )

    _, a_off_b, a_data_b = tables["actions"]
    a_off = np.frombuffer(a_off_b, dtype=np.int32)
    a_arr = np.frombuffer(a_data_b, dtype=dtypes["actions"])
    action_types = np.full(len(a_arr), -1, dtype=np.int16)
    for ti, tn in enumerate(action_type_names):
        action_types = np.where(a_arr[tn] > 0.5, ti, action_types)
    cast_and_pass = np.zeros(n_rows, dtype=np.bool_)
    for r in range(n_rows):
        a, b = int(a_off[r]), int(a_off[r + 1])
        if b > a:
            sub = action_types[a:b]
            cast_and_pass[r] = bool((sub == pass_idx).any() and (sub == cast_idx).any())

    return {
        "half_turn": half_turn,
        "full_turn": full_turn,
        "my_life": my_life,
        "opp_life": opp_life,
        "my_hand": my_hand,
        "opp_hand": opp_hand,
        "my_creatures": my_creatures,
        "opp_creatures": opp_creatures,
        "my_power": my_power,
        "opp_power": opp_power,
        "my_lands": my_lands,
        "opp_lands": opp_lands,
        "hand_nonlands": hand_nonlands,
        "hand_max_mv": hand_max_mv,
        "hand_high_mv": hand_high_mv,
        "hand_unplayable_high_mv": hand_unplayable_high_mv,
        "is_active": is_active,
        "phase_main1": phase_main1,
        "phase_main2": phase_main2,
        "action_count": action_counts,
        "action_offsets": a_off,
        "action_types": action_types,
        "cast_and_pass": cast_and_pass,
    }


# -- Rollout collection -------------------------------------------------------


def collect_games(
    policy: Any,
    space: ObservationSpace,
    specs: list[GameSpec],
    *,
    num_streams: int = 64,
    rng_seed: int = 202601,
    label: str = "held_out_self_play",
    n_roots_early: int = 0,
    n_roots_mid: int = 0,
) -> tuple[dict[str, NDArray[Any]], list[RootSample]]:
    """Run vectorized games and optionally capture independent root snapshots."""
    rng = np.random.default_rng(rng_seed)
    n_slots = min(num_streams, len(specs))
    vec = managym.VectorEnv(
        num_envs=n_slots,
        seed=rng_seed,
        skip_trivial=True,
        player_policies=("agent", "agent"),
    )
    bufs = step_buffers(n_slots)
    vec.set_observation_layout(bufs, space.layout, space.config.action_overflow)

    dtypes = _csr_dtypes(space)
    action_type_names = [
        name for name, _, _ in space.layout.csr_fields["actions"][:ACTION_TYPE_DIM]
    ]
    pass_idx = action_type_names.index("pass_priority")
    cast_idx = action_type_names.index("cast_spell")

    target_turn_for_game: dict[int, int] = {}
    if n_roots_early + n_roots_mid > 0:
        early_turns = rng.choice([0, 1], size=n_roots_early, p=[0.5, 0.5])
        mid_turns = rng.integers(2, 8, size=n_roots_mid)
        for g_idx, t in enumerate(early_turns):
            target_turn_for_game[g_idx] = int(t)
        for offset_idx, t in enumerate(mid_turns):
            target_turn_for_game[n_roots_early + offset_idx] = int(t)

    next_spec = 0
    slot_specs: list[GameSpec | None] = []
    for _ in range(n_slots):
        slot_specs.append(specs[next_spec])
        next_spec += 1

    vec.reset_each_into_buffers(
        [s.setup for s in slot_specs if s is not None],
        seeds=[s.seed for s in slot_specs if s is not None],
        player_policies=[s.player_policies for s in slot_specs if s is not None],
    )

    slot_records: list[list[tuple[Any, ...]]] = [[] for _ in range(n_slots)]
    slot_steps = [0] * n_slots
    captured_game_ids: set[int] = set()
    roots_by_game: dict[int, RootSample] = {}

    fields_order: list[tuple[str, np.dtype[Any]]] = [
        ("v", np.dtype(np.float32)),
        ("seat", np.dtype(np.int8)),
        ("half_turn", np.dtype(np.int16)),
        ("full_turn", np.dtype(np.int16)),
        ("my_life", np.dtype(np.int16)),
        ("opp_life", np.dtype(np.int16)),
        ("my_hand", np.dtype(np.int16)),
        ("opp_hand", np.dtype(np.int16)),
        ("my_creatures", np.dtype(np.int16)),
        ("opp_creatures", np.dtype(np.int16)),
        ("my_power", np.dtype(np.int16)),
        ("opp_power", np.dtype(np.int16)),
        ("my_lands", np.dtype(np.int16)),
        ("opp_lands", np.dtype(np.int16)),
        ("hand_nonlands", np.dtype(np.int16)),
        ("hand_max_mv", np.dtype(np.int16)),
        ("hand_high_mv", np.dtype(np.int16)),
        ("hand_unplayable_high_mv", np.dtype(np.int16)),
        ("action_count", np.dtype(np.int16)),
        ("chosen_action_type", np.dtype(np.int16)),
        ("cast_and_pass", np.dtype(np.bool_)),
        ("phase_main1", np.dtype(np.bool_)),
        ("phase_main2", np.dtype(np.bool_)),
        ("is_active", np.dtype(np.bool_)),
    ]
    out_cols: dict[str, list[NDArray[Any]]] = {
        name: []
        for name, _ in fields_order
        + [
            ("outcome", np.dtype(np.float32)),
            ("game_id", np.dtype(np.int32)),
            ("deal_id", np.dtype(np.int32)),
            ("step_idx", np.dtype(np.int32)),
            ("game_len", np.dtype(np.int32)),
        ]
    }

    completed_games = 0
    draws = 0
    truncated_games = 0
    ckpt_wins = 0.0
    t0 = time.perf_counter()

    def finalize_slot(slot: int, winner: int | None, truncated: bool) -> None:
        nonlocal completed_games, draws, truncated_games, ckpt_wins
        gs = slot_specs[slot]
        assert gs is not None
        recs = slot_records[slot]
        slot_records[slot] = []
        slot_steps[slot] = 0
        if truncated:
            truncated_games += 1
            roots_by_game.pop(gs.game_id, None)
            return
        completed_games += 1
        if winner is None:
            draws += 1
            if len(gs.agent_seats) == 1:
                ckpt_wins += 0.5
        elif len(gs.agent_seats) == 1 and winner == gs.agent_seats[0]:
            ckpt_wins += 1.0
        if gs.game_id in roots_by_game:
            rt = roots_by_game[gs.game_id]
            rt.parent_outcome = (
                0.5 if winner is None else (1.0 if winner == rt.seat else 0.0)
            )
        if not recs:
            return
        n = len(recs)
        for col_i, (name, dtype) in enumerate(fields_order):
            out_cols[name].append(np.array([r[col_i] for r in recs], dtype=dtype))
        seats = np.array([r[1] for r in recs], dtype=np.int8)
        outcomes = (
            np.full(n, 0.5, dtype=np.float32)
            if winner is None
            else (seats == winner).astype(np.float32)
        )
        out_cols["outcome"].append(outcomes)
        out_cols["game_id"].append(np.full(n, gs.game_id, dtype=np.int32))
        out_cols["deal_id"].append(np.full(n, gs.deal_index, dtype=np.int32))
        out_cols["step_idx"].append(np.arange(n, dtype=np.int32))
        out_cols["game_len"].append(np.full(n, n, dtype=np.int32))

    def refill_done_slots(slots_to_check: list[int]) -> list[int]:
        nonlocal next_spec
        refilled = True
        while refilled:
            refilled = False
            done_mask = (bufs["terminated"] > 0) | (bufs["truncated"] > 0)
            to_refill: list[managym.SlotLoad] = []
            infos: list[dict[str, Any]] | None = None
            for s in slots_to_check:
                if slot_specs[s] is not None and done_mask[s]:
                    if infos is None:
                        infos = vec.get_last_info()
                    w = infos[s].get("winner_index")
                    finalize_slot(
                        s,
                        int(w) if w is not None else None,
                        bool(bufs["truncated"][s] > 0),
                    )
                    if next_spec < len(specs):
                        gs = specs[next_spec]
                        next_spec += 1
                        slot_specs[s] = gs
                        to_refill.append(
                            managym.SlotLoad.fresh(
                                s,
                                gs.setup,
                                seed=gs.seed,
                                player_policies=gs.player_policies,
                            )
                        )
                    else:
                        slot_specs[s] = None
            if to_refill:
                vec.load_slots_into_buffers(to_refill)
                refilled = True
        return [i for i, gs in enumerate(slot_specs) if gs is not None]

    active_slots = refill_done_slots(list(range(n_slots)))
    total_decisions = 0

    while active_slots:
        rows = vec.observation_rows()
        actors = vec.current_agent_indices()
        batch_feats: dict[int, dict[str, Any]] = {}
        for s in active_slots:
            b = rows[s][0]
            if id(b) not in batch_feats:
                batch_feats[id(b)] = _extract_batch_features(
                    b, dtypes, action_type_names, pass_idx, cast_idx
                )

        sel = ObservationSelection(space, tuple(rows[s] for s in active_slots))
        prepared = policy.prepare(sel, inference=True)
        logits, values = policy.evaluate(prepared)

        snap_mask = [False] * n_slots
        want_snap: list[tuple[int, int]] = []
        if target_turn_for_game:
            for batch_i, s in enumerate(active_slots):
                gs = slot_specs[s]
                assert gs is not None
                if (
                    gs.game_id in target_turn_for_game
                    and gs.game_id not in captured_game_ids
                ):
                    b, r_idx = rows[s]
                    t_now = int(batch_feats[id(b)]["full_turn"][r_idx])
                    t_target = target_turn_for_game[gs.game_id]
                    if t_now >= t_target and (
                        t_target == 0 or t_now > t_target or rng.random() < 0.35
                    ):
                        snap_mask[s] = True
                        want_snap.append((batch_i, s))

        if want_snap:
            snaps = vec.snapshot_slots(snap_mask)
            for batch_i, s in want_snap:
                snap = snaps[s]
                gs = slot_specs[s]
                assert gs is not None
                if snap is not None and snap.acting_player is not None:
                    b, r_idx = rows[s]
                    f = batch_feats[id(b)]
                    v_val = float(values[batch_i])
                    roots_by_game[gs.game_id] = RootSample(
                        game_id=gs.game_id,
                        deal_index=gs.deal_index,
                        seat=int(actors[s]),
                        full_turn=int(f["full_turn"][r_idx]),
                        v=v_val,
                        pred=float(np.clip((v_val + 1.0) / 2.0, 0.0, 1.0)),
                        my_life=int(f["my_life"][r_idx]),
                        opp_life=int(f["opp_life"][r_idx]),
                        my_hand=int(f["my_hand"][r_idx]),
                        opp_hand=int(f["opp_hand"][r_idx]),
                        my_creatures=int(f["my_creatures"][r_idx]),
                        opp_creatures=int(f["opp_creatures"][r_idx]),
                        my_power=int(f["my_power"][r_idx]),
                        opp_power=int(f["opp_power"][r_idx]),
                        my_lands=int(f["my_lands"][r_idx]),
                        opp_lands=int(f["opp_lands"][r_idx]),
                        my_hand_max_mv=int(f["hand_max_mv"][r_idx]),
                        snapshot=snap,
                    )
                    captured_game_ids.add(gs.game_id)

        actions = [0] * n_slots
        active_mask = [False] * n_slots
        for batch_i, s in enumerate(active_slots):
            active_mask[s] = True
            b, r_idx = rows[s]
            f = batch_feats[id(b)]
            legal = prepared.legal[batch_i]
            legal_idx = np.flatnonzero(legal)
            row_logits = logits[batch_i, legal_idx].astype(np.float64)
            row_logits -= row_logits.max()
            probs = np.exp(row_logits)
            probs /= probs.sum()
            chosen = int(rng.choice(legal_idx, p=probs))
            actions[s] = chosen

            a0 = int(f["action_offsets"][r_idx])
            a1 = int(f["action_offsets"][r_idx + 1])
            chosen_type = (
                int(f["action_types"][a0 + chosen]) if a0 + chosen < a1 else -1
            )
            slot_records[s].append(
                (
                    float(values[batch_i]),
                    int(actors[s]),
                    int(f["half_turn"][r_idx]),
                    int(f["full_turn"][r_idx]),
                    int(f["my_life"][r_idx]),
                    int(f["opp_life"][r_idx]),
                    int(f["my_hand"][r_idx]),
                    int(f["opp_hand"][r_idx]),
                    int(f["my_creatures"][r_idx]),
                    int(f["opp_creatures"][r_idx]),
                    int(f["my_power"][r_idx]),
                    int(f["opp_power"][r_idx]),
                    int(f["my_lands"][r_idx]),
                    int(f["opp_lands"][r_idx]),
                    int(f["hand_nonlands"][r_idx]),
                    int(f["hand_max_mv"][r_idx]),
                    int(f["hand_high_mv"][r_idx]),
                    int(f["hand_unplayable_high_mv"][r_idx]),
                    int(f["action_count"][r_idx]),
                    chosen_type,
                    bool(f["cast_and_pass"][r_idx]),
                    bool(f["phase_main1"][r_idx]),
                    bool(f["phase_main2"][r_idx]),
                    bool(f["is_active"][r_idx]),
                )
            )
            slot_steps[s] += 1
            total_decisions += 1

        cap_failed: list[int] = []
        try:
            vec.step_into_buffers(actions, active_mask)
        except managym.ObservationCapacity:
            for s in active_slots:
                one_mask = [False] * n_slots
                one_mask[s] = True
                try:
                    vec.step_into_buffers(actions, one_mask)
                except managym.ObservationCapacity:
                    cap_failed.append(s)

        cap_set = set(cap_failed)
        done_mask = (bufs["terminated"] > 0) | (bufs["truncated"] > 0)
        step_cap = [
            s
            for s in active_slots
            if s not in cap_set and slot_steps[s] >= MAX_GAME_STEPS and not done_mask[s]
        ]
        done_slots = [s for s in active_slots if s not in cap_set and done_mask[s]]

        if done_slots or step_cap or cap_failed:
            infos = vec.get_last_info()
            to_refill: list[managym.SlotLoad] = []
            for s in [*done_slots, *step_cap, *cap_failed]:
                if s in done_slots:
                    w = infos[s].get("winner_index")
                    finalize_slot(
                        s,
                        int(w) if w is not None else None,
                        bool(bufs["truncated"][s] > 0),
                    )
                else:
                    finalize_slot(s, None, True)
                if next_spec < len(specs):
                    gs = specs[next_spec]
                    next_spec += 1
                    slot_specs[s] = gs
                    to_refill.append(
                        managym.SlotLoad.fresh(
                            s,
                            gs.setup,
                            seed=gs.seed,
                            player_policies=gs.player_policies,
                        )
                    )
                else:
                    slot_specs[s] = None
            if to_refill:
                vec.load_slots_into_buffers(to_refill)
                active_slots = refill_done_slots(
                    [i for i, gs in enumerate(slot_specs) if gs is not None]
                )
            else:
                active_slots = [i for i, gs in enumerate(slot_specs) if gs is not None]

            if completed_games % 128 == 0 and completed_games > 0:
                dt = time.perf_counter() - t0
                print(
                    f"[{label}] {completed_games}/{len(specs)} games, "
                    f"{total_decisions:,} decs ({total_decisions / dt:,.0f} dec/s, {dt:.1f}s)",
                    flush=True,
                )

    dt = time.perf_counter() - t0
    extra = (
        f", ckpt win={ckpt_wins / completed_games:.3%}"
        if specs and len(specs[0].agent_seats) == 1 and completed_games
        else ""
    )
    print(
        f"[{label}] DONE: {completed_games} games ({draws} draws, {truncated_games} trunc), "
        f"{total_decisions:,} decs in {dt:.1f}s ({total_decisions / dt:,.0f} dec/s){extra}",
        flush=True,
    )
    data: dict[str, NDArray[Any]] = {k: np.concatenate(v) for k, v in out_cols.items()}
    data["meta_completed_games"] = np.array([completed_games], dtype=np.int64)
    data["meta_draws"] = np.array([draws], dtype=np.int64)
    data["meta_truncated"] = np.array([truncated_games], dtype=np.int64)
    data["meta_action_type_names"] = np.array(action_type_names)
    roots = [roots_by_game[g] for g in sorted(roots_by_game.keys())]
    return data, roots


def run_root_rollouts(
    policy: Any,
    space: ObservationSpace,
    roots: list[RootSample],
    init_setup: managym.GameSetup,
    *,
    rollouts_per_root: int = 32,
    num_streams: int = 128,
    rng_seed: int = 202699,
) -> NDArray[np.float32]:
    """Run K `shuffle_libraries` continuations from each root snapshot.

    Returns `[N_roots, K]` win outcomes from each root's acting seat perspective
    (`NaN` if a rollout hits observation capacity or step cap).
    """
    rng = np.random.default_rng(rng_seed)
    tasks: list[tuple[int, int, int]] = [
        (r_idx, k, 900_000 + r_idx * 100 + k)
        for r_idx in range(len(roots))
        for k in range(rollouts_per_root)
    ]
    outcomes = np.full((len(roots), rollouts_per_root), np.nan, dtype=np.float32)
    if not tasks:
        return outcomes

    n_slots = min(num_streams, len(tasks))
    vec = managym.VectorEnv(
        num_envs=n_slots,
        seed=rng_seed,
        skip_trivial=True,
        player_policies=("agent", "agent"),
    )
    bufs = step_buffers(n_slots)
    vec.set_observation_layout(bufs, space.layout, space.config.action_overflow)
    vec.reset_each_into_buffers(
        [init_setup] * n_slots,
        seeds=[rng_seed + i for i in range(n_slots)],
        player_policies=[("agent", "agent")] * n_slots,
    )

    next_task = 0
    slot_tasks: list[tuple[int, int, int] | None] = [None] * n_slots
    slot_steps = [0] * n_slots
    init_loads: list[managym.SlotLoad] = []
    for s in range(n_slots):
        t = tasks[next_task]
        next_task += 1
        slot_tasks[s] = t
        r_idx, _k, shuf_seed = t
        init_loads.append(
            managym.SlotLoad.snapshot(
                s,
                roots[r_idx].snapshot,
                managym.RestoreOptions.shuffle_libraries(seed=shuf_seed),
            )
        )
    vec.load_slots_into_buffers(init_loads)

    active_slots = list(range(n_slots))
    done_rollouts = 0
    total_decs = 0
    t0 = time.perf_counter()

    while active_slots:
        rows = vec.observation_rows()
        sel = ObservationSelection(space, tuple(rows[s] for s in active_slots))
        prepared = policy.prepare(sel, inference=True)
        logits, _ = policy.evaluate(prepared)

        actions = [0] * n_slots
        active_mask = [False] * n_slots
        for batch_i, s in enumerate(active_slots):
            active_mask[s] = True
            legal_idx = np.flatnonzero(prepared.legal[batch_i])
            row_logits = logits[batch_i, legal_idx].astype(np.float64)
            row_logits -= row_logits.max()
            probs = np.exp(row_logits)
            probs /= probs.sum()
            actions[s] = int(rng.choice(legal_idx, p=probs))
            slot_steps[s] += 1
            total_decs += 1

        cap_failed: list[int] = []
        try:
            vec.step_into_buffers(actions, active_mask)
        except managym.ObservationCapacity:
            for s in active_slots:
                one_mask = [False] * n_slots
                one_mask[s] = True
                try:
                    vec.step_into_buffers(actions, one_mask)
                except managym.ObservationCapacity:
                    cap_failed.append(s)

        cap_set = set(cap_failed)
        done_mask = (bufs["terminated"] > 0) | (bufs["truncated"] > 0)
        step_cap = [
            s
            for s in active_slots
            if s not in cap_set and slot_steps[s] >= MAX_GAME_STEPS and not done_mask[s]
        ]
        done_slots = [s for s in active_slots if s not in cap_set and done_mask[s]]

        if done_slots or step_cap or cap_failed:
            infos = vec.get_last_info()
            to_refill: list[managym.SlotLoad] = []
            for s in [*done_slots, *step_cap, *cap_failed]:
                st = slot_tasks[s]
                assert st is not None
                r_idx, k, _ = st
                if s in done_slots and not bool(bufs["truncated"][s] > 0):
                    w = infos[s].get("winner_index")
                    if w is None:
                        outcomes[r_idx, k] = 0.5
                    else:
                        outcomes[r_idx, k] = 1.0 if int(w) == roots[r_idx].seat else 0.0
                else:
                    outcomes[r_idx, k] = np.nan
                slot_steps[s] = 0
                done_rollouts += 1
                if next_task < len(tasks):
                    nt = tasks[next_task]
                    next_task += 1
                    slot_tasks[s] = nt
                    nr_idx, _nk, nshuf = nt
                    to_refill.append(
                        managym.SlotLoad.snapshot(
                            s,
                            roots[nr_idx].snapshot,
                            managym.RestoreOptions.shuffle_libraries(seed=nshuf),
                        )
                    )
                else:
                    slot_tasks[s] = None
            if to_refill:
                vec.load_slots_into_buffers(to_refill)
            active_slots = [i for i, x in enumerate(slot_tasks) if x is not None]

            if done_rollouts % 1024 == 0 or done_rollouts == len(tasks):
                dt = time.perf_counter() - t0
                print(
                    f"[rollouts] {done_rollouts}/{len(tasks)}, {total_decs:,} decs "
                    f"({total_decs / dt:,.0f} dec/s, {dt:.1f}s)",
                    flush=True,
                )

    return outcomes


# -- Metrics & analysis -------------------------------------------------------


def roc_auc(scores: NDArray[np.floating], labels: NDArray[np.floating]) -> float:
    """Exact rank-based ROC-AUC for binary outcomes (ignores 0.5 draws)."""
    binary = (labels == 0.0) | (labels == 1.0)
    s = scores[binary]
    y = labels[binary] > 0.5
    n_pos = int(y.sum())
    n_neg = int((~y).sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    order = np.argsort(s, kind="mergesort")
    ranks = np.empty_like(order, dtype=np.float64)
    ranks[order] = np.arange(1, len(s) + 1, dtype=np.float64)
    # Average tied ranks
    sorted_s = s[order]
    diff = np.r_[True, sorted_s[1:] != sorted_s[:-1], True]
    starts = np.flatnonzero(diff)
    for a, b in zip(starts[:-1], starts[1:], strict=True):
        if b - a > 1:
            ranks[order[a:b]] = 0.5 * (a + 1 + b)
    return float((ranks[y].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def calibration_summary(
    v: NDArray[np.floating],
    outcome: NDArray[np.floating],
    deal_id: NDArray[np.integer],
    *,
    bins: int = 20,
    n_boot: int = 400,
) -> tuple[CalibrationSummary, list[dict[str, Any]]]:
    """Compute 20-bin reliability table, ECE with deal-bootstrap CI, Murphy Brier, AUC, and slope."""
    pred = np.clip((v + 1.0) / 2.0, 0.0, 1.0).astype(np.float64)
    y = outcome.astype(np.float64)
    n = len(pred)
    if n == 0:
        empty = CalibrationSummary(0, *(float("nan"),) * 14)
        return empty, []

    bin_idx = np.minimum((pred * bins).astype(np.int64), bins - 1)
    bin_rows: list[dict[str, Any]] = []
    ece = 0.0
    reliability = 0.0
    resolution = 0.0
    base = float(y.mean())
    for b in range(bins):
        m = bin_idx == b
        cnt = int(m.sum())
        if cnt == 0:
            continue
        mp = float(pred[m].mean())
        mt = float(y[m].mean())
        w = cnt / n
        ece += w * abs(mt - mp)
        reliability += w * (mt - mp) ** 2
        resolution += w * (mt - base) ** 2
        bin_rows.append(
            {
                "bin_lo_pct": b * (100.0 / bins),
                "bin_hi_pct": (b + 1) * (100.0 / bins),
                "n": cnt,
                "share_pct": w * 100.0,
                "mean_pred_pct": mp * 100.0,
                "true_win_pct": mt * 100.0,
                "gap_pp": (mt - mp) * 100.0,
            }
        )

    brier = float(((pred - y) ** 2).mean())
    uncertainty = base * (1.0 - base)
    bss = 1.0 - brier / uncertainty if uncertainty > 0 else float("nan")
    var_p = float(pred.var())
    slope = (
        float(np.cov(pred, y, bias=True)[0, 1] / var_p)
        if var_p > 1e-12
        else float("nan")
    )
    overshoot = float(((v < -1.0) | (v > 1.0)).mean()) * 100.0

    # Deal-clustered bootstrap for ECE
    uniq_d, inv = np.unique(deal_id, return_inverse=True)
    ece_lo, ece_hi = float("nan"), float("nan")
    if len(uniq_d) >= 8:
        k = len(uniq_d)
        deal_bin_cnt = np.zeros((k, bins), dtype=np.float64)
        deal_bin_p = np.zeros((k, bins), dtype=np.float64)
        deal_bin_y = np.zeros((k, bins), dtype=np.float64)
        np.add.at(deal_bin_cnt, (inv, bin_idx), 1.0)
        np.add.at(deal_bin_p, (inv, bin_idx), pred)
        np.add.at(deal_bin_y, (inv, bin_idx), y)
        rng = np.random.default_rng(42)
        boot_ece = np.empty(n_boot, dtype=np.float64)
        for bi in range(n_boot):
            draw = rng.integers(0, k, size=k)
            c = deal_bin_cnt[draw].sum(axis=0)
            p_sum = deal_bin_p[draw].sum(axis=0)
            y_sum = deal_bin_y[draw].sum(axis=0)
            tot = c.sum()
            boot_ece[bi] = (
                np.abs(y_sum - p_sum).sum() / tot * 100.0 if tot > 0 else np.nan
            )
        ece_lo, ece_hi = (float(x) for x in np.nanpercentile(boot_ece, [2.5, 97.5]))

    summary = CalibrationSummary(
        n=n,
        mean_pred=float(pred.mean()) * 100.0,
        mean_true=base * 100.0,
        bias_pp=(base - float(pred.mean())) * 100.0,
        ece_pp=ece * 100.0,
        ece_ci_lo=ece_lo,
        ece_ci_hi=ece_hi,
        brier=brier,
        reliability=reliability,
        resolution=resolution,
        uncertainty=uncertainty,
        bss=bss,
        auc=roc_auc(pred, y),
        slope=slope,
        overshoot_pct=overshoot,
    )
    return summary, bin_rows


def deal_bootstrap_bias(
    pred: NDArray[np.floating],
    outcome: NDArray[np.floating],
    deal_id: NDArray[np.integer],
    mask: NDArray[np.bool_],
    *,
    n_boot: int = 500,
) -> dict[str, Any]:
    """Compute subgroup mean predicted win%, true win%, bias, and 95% deal-bootstrap CI."""
    idx = np.flatnonzero(mask)
    if len(idx) == 0:
        return {
            "n": 0,
            "pred_pct": float("nan"),
            "true_pct": float("nan"),
            "bias_pp": float("nan"),
            "ci_lo": float("nan"),
            "ci_hi": float("nan"),
        }
    p = pred[idx].astype(np.float64)
    y = outcome[idx].astype(np.float64)
    d = deal_id[idx]
    mp = float(p.mean())
    mt = float(y.mean())
    bias = (mt - mp) * 100.0
    uniq_d, inv = np.unique(d, return_inverse=True)
    if len(uniq_d) < 5:
        return {
            "n": int(len(idx)),
            "pred_pct": mp * 100.0,
            "true_pct": mt * 100.0,
            "bias_pp": bias,
            "ci_lo": float("nan"),
            "ci_hi": float("nan"),
        }
    sums_diff = np.bincount(inv, weights=(y - p))
    counts = np.bincount(inv)
    rng = np.random.default_rng(77)
    k = len(uniq_d)
    boots = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        draw = rng.integers(0, k, size=k)
        boots[b] = (sums_diff[draw].sum() / counts[draw].sum()) * 100.0
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return {
        "n": int(len(idx)),
        "pred_pct": mp * 100.0,
        "true_pct": mt * 100.0,
        "bias_pp": bias,
        "ci_lo": float(lo),
        "ci_hi": float(hi),
    }


def conditional_bias_table(data: dict[str, NDArray[Any]]) -> list[dict[str, Any]]:
    """Evaluate conditional calibration bias across board, hand, and life regimes."""
    pred = np.clip((data["v"] + 1.0) / 2.0, 0.0, 1.0)
    outcome = data["outcome"]
    deal_id = data["deal_id"]
    turn = data["full_turn"]
    ml, ol = data["my_life"], data["opp_life"]
    mh, oh = data["my_hand"], data["opp_hand"]
    mc, oc = data["my_creatures"], data["opp_creatures"]
    mpw, opw = data["my_power"], data["opp_power"]
    h_unplay = data["hand_unplayable_high_mv"]

    mid = (turn >= 2) & (turn <= 8)
    even_board = (turn >= 3) & (turn <= 8) & (np.abs(mc - oc) <= 1)
    slices: list[tuple[str, NDArray[np.bool_]]] = [
        ("ALL decisions", np.ones_like(turn, dtype=bool)),
        ("Turn 0 (mulligan)", turn == 0),
        ("Early (T1-3)", (turn >= 1) & (turn <= 3)),
        ("Mid (T4-7)", (turn >= 4) & (turn <= 7)),
        ("Late (T8+)", turn >= 8),
        (
            "Behind board (opp_cr-my_cr>=2) & Ahead hand (mh-oh>=2)",
            mid & ((oc - mc) >= 2) & ((mh - oh) >= 2),
        ),
        (
            "Behind power (opw-mpw>=4) & Ahead hand (mh-oh>=2)",
            mid & ((opw - mpw) >= 4) & ((mh - oh) >= 2),
        ),
        (
            "Behind board (opp_cr-my_cr>=2) & Holding unplayable MV>=4",
            mid & ((oc - mc) >= 2) & (h_unplay >= 1),
        ),
        (
            "Behind board (opp_cr-my_cr>=2) & Empty/small hand (mh<=1)",
            mid & ((oc - mc) >= 2) & (mh <= 1),
        ),
        (
            "Ahead board (my_cr-opp_cr>=2) & Behind hand (oh-mh>=2)",
            mid & ((mc - oc) >= 2) & ((oh - mh) >= 2),
        ),
        (
            "Ahead power (mpw-opw>=4) & Behind hand (oh-mh>=2)",
            mid & ((mpw - opw) >= 4) & ((oh - mh) >= 2),
        ),
        (
            "Ahead board (my_cr-opp_cr>=2) & Opp empty hand (oh<=1)",
            mid & ((mc - oc) >= 2) & (oh <= 1),
        ),
        (
            "Opp low life (<=6) & Opp big hand (>=4)",
            (turn >= 2) & (ol <= 6) & (oh >= 4),
        ),
        (
            "Opp low life (<=6) & Opp small hand (<=1)",
            (turn >= 2) & (ol <= 6) & (oh <= 1),
        ),
        ("My low life (<=6) & My big hand (>=4)", (turn >= 2) & (ml <= 6) & (mh >= 4)),
        (
            "My low life (<=6) & My small hand (<=1)",
            (turn >= 2) & (ml <= 6) & (mh <= 1),
        ),
        ("Hand diff <= -3 (even board)", even_board & ((mh - oh) <= -3)),
        (
            "Hand diff -2..-1 (even board)",
            even_board & ((mh - oh) >= -2) & ((mh - oh) <= -1),
        ),
        ("Hand diff 0 (even board)", even_board & ((mh - oh) == 0)),
        (
            "Hand diff +1..+2 (even board)",
            even_board & ((mh - oh) >= 1) & ((mh - oh) <= 2),
        ),
        ("Hand diff >= +3 (even board)", even_board & ((mh - oh) >= 3)),
    ]
    rows: list[dict[str, Any]] = []
    for name, mask in slices:
        row = deal_bootstrap_bias(pred, outcome, deal_id, mask)
        row["name"] = name
        rows.append(row)
    return rows


def patience_and_filtering_analysis(data: dict[str, NDArray[Any]]) -> dict[str, Any]:
    """Measure Main 1 vs. Main 2 spell timing and top-25% |A| filtering by action type."""
    names = [str(x) for x in data["meta_action_type_names"]]
    pass_idx = names.index("pass_priority")
    cast_idx = names.index("cast_spell")

    # Pack same-seat trajectories from completed games
    game_id = data["game_id"]
    seat = data["seat"]
    v = data["v"]
    outcome = data["outcome"]
    ty = data["chosen_action_type"]
    both = data["cast_and_pass"].astype(bool)
    m1 = data["phase_main1"].astype(bool)
    m2 = data["phase_main2"].astype(bool)
    is_act = data["is_active"].astype(bool)

    m1_both = both & m1 & is_act
    m2_both = both & m2 & is_act
    opp_both = both & (~is_act)
    m1_casts = int((ty[m1_both] == cast_idx).sum())
    m2_casts = int((ty[m2_both] == cast_idx).sum())
    timing = {
        "main1_cast_pass_n": int(m1_both.sum()),
        "main1_cast_pct": float((ty[m1_both] == cast_idx).mean() * 100.0)
        if m1_both.any()
        else float("nan"),
        "main1_pass_pct": float((ty[m1_both] == pass_idx).mean() * 100.0)
        if m1_both.any()
        else float("nan"),
        "main2_cast_pass_n": int(m2_both.sum()),
        "main2_cast_pct": float((ty[m2_both] == cast_idx).mean() * 100.0)
        if m2_both.any()
        else float("nan"),
        "main1_share_of_own_turn_casts_pct": (
            float(m1_casts / (m1_casts + m2_casts) * 100.0)
            if (m1_casts + m2_casts) > 0
            else float("nan")
        ),
        "opp_turn_cast_pass_n": int(opp_both.sum()),
        "opp_turn_cast_pct": float((ty[opp_both] == cast_idx).mean() * 100.0)
        if opp_both.any()
        else float("nan"),
    }

    # Group rows into contiguous same-(game, seat) trajectories preserving order
    key = game_id.astype(np.int64) * 2 + seat.astype(np.int64)
    order = np.argsort(key, kind="stable")
    sorted_key = key[order]
    ends = np.r_[sorted_key[:-1] != sorted_key[1:], True]
    v_seq = v[order].astype(np.float32)[:, None]
    y_signed = (outcome[order] * 2.0 - 1.0).astype(np.float32)
    r_seq = np.where(ends, y_signed, 0.0).astype(np.float32)[:, None]
    e_seq = ends[:, None]

    # Map computed advantages back to original decision coordinates
    inv_order = np.empty_like(order)
    inv_order[order] = np.arange(len(order))

    by_lambda: dict[str, list[dict[str, Any]]] = {}
    for lam in (0.5, 0.95, 1.0):
        adv_seq, _ = transition_gae(
            r_seq, v_seq, e_seq, np.zeros(1, dtype=np.float32), 1.0, lam
        )
        adv = adv_seq[inv_order, 0]
        q75 = max(float(np.quantile(np.abs(adv), 0.75)), 0.01)
        kept = np.abs(adv) >= q75
        rows: list[dict[str, Any]] = []
        groups: list[tuple[str, NDArray[np.bool_]]] = [
            ("pass_priority (all)", ty == pass_idx),
            ("cast_spell (all)", ty == cast_idx),
            ("Main 1 (cast+pass): chose PASS", m1_both & (ty == pass_idx)),
            ("Main 1 (cast+pass): chose CAST", m1_both & (ty == cast_idx)),
            ("Opp turn (cast+pass): chose PASS", opp_both & (ty == pass_idx)),
            ("Opp turn (cast+pass): chose CAST", opp_both & (ty == cast_idx)),
        ]
        for label, m in groups:
            if not m.any():
                continue
            km = m & kept
            a_k = adv[km]
            rows.append(
                {
                    "group": label,
                    "n": int(m.sum()),
                    "retention_pct": float(kept[m].mean() * 100.0),
                    "mean_abs_a": float(np.abs(adv[m]).mean()),
                    "mean_a_all": float(adv[m].mean()),
                    "mean_a_kept": float(a_k.mean()) if len(a_k) else float("nan"),
                    "kept_pos_pct": float((a_k > 0).mean() * 100.0)
                    if len(a_k)
                    else float("nan"),
                }
            )
        by_lambda[f"{lam:.2f}"] = rows

    return {"timing": timing, "by_lambda": by_lambda}


def _fmt_card(card: Any) -> str:
    ch = card.characteristics
    mc = ch.mana_cost
    mv = (
        f" [mv={mc.mana_value}]" if mc is not None and mc.mana_value is not None else ""
    )
    if ch.power is not None and ch.toughness is not None and ch.card_types.is_creature:
        return f"{ch.name}{mv} ({ch.power}/{ch.toughness})"
    return f"{ch.name}{mv}"


def _fmt_perm(perm: Any) -> str:
    ch = perm.characteristics
    tapped = " [T]" if getattr(perm, "tapped", False) else ""
    if ch.power is not None and ch.toughness is not None and ch.card_types.is_creature:
        dmg = getattr(perm, "damage", 0)
        d_str = f" dmg={dmg}" if dmg else ""
        return f"{ch.name} {ch.power}/{ch.toughness}{d_str}{tapped}"
    return f"{ch.name}{tapped}"


def inspect_root_state(root: RootSample) -> dict[str, str]:
    """Render viewer hand/board and opponent hidden hand from a root snapshot."""
    env = root.snapshot.restore()
    my_obs = env.observation_for_player(root.seat)
    opp_obs = env.observation_for_player(1 - root.seat)

    my_hand = [_fmt_card(c) for c in my_obs.agent_cards if str(c.zone).endswith("Hand")]
    opp_hand = [
        _fmt_card(c) for c in opp_obs.agent_cards if str(c.zone).endswith("Hand")
    ]
    my_lands = sum(
        1 for p in my_obs.agent_permanents if p.characteristics.card_types.is_land
    )
    my_nonlands = [
        _fmt_perm(p)
        for p in my_obs.agent_permanents
        if not p.characteristics.card_types.is_land
    ]
    opp_lands = sum(
        1 for p in my_obs.opponent_permanents if p.characteristics.card_types.is_land
    )
    opp_nonlands = [
        _fmt_perm(p)
        for p in my_obs.opponent_permanents
        if not p.characteristics.card_types.is_land
    ]
    return {
        "my_hand": ", ".join(my_hand) or "empty",
        "my_board": f"({my_lands} lands) {', '.join(my_nonlands) or 'none'}",
        "opp_board": f"({opp_lands} lands) {', '.join(opp_nonlands) or 'none'}",
        "opp_hidden_hand": ", ".join(opp_hand) or "empty",
    }


def rollout_decomposition(
    roots: list[RootSample],
    rollout_outcomes: NDArray[np.float32],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Compute exact unbiased split-half Brier decomposition and top-12 misses."""
    p_pred = np.array([r.pred for r in roots], dtype=np.float64)
    p_k = np.nanmean(rollout_outcomes, axis=1)
    half = rollout_outcomes.shape[1] // 2
    p_a = np.nanmean(rollout_outcomes[:, :half], axis=1)
    p_b = np.nanmean(rollout_outcomes[:, half : 2 * half], axis=1)
    r_turn = np.array([r.full_turn for r in roots], dtype=np.int32)
    r_oh = np.array([r.opp_hand for r in roots], dtype=np.int32)
    r_mh = np.array([r.my_hand for r in roots], dtype=np.int32)
    r_oc = np.array([r.opp_creatures for r in roots], dtype=np.int32)
    r_mc = np.array([r.my_creatures for r in roots], dtype=np.int32)

    def summarize(label: str, mask: NDArray[np.bool_]) -> dict[str, Any]:
        idx = np.flatnonzero(mask & np.isfinite(p_a) & np.isfinite(p_b))
        if len(idx) == 0:
            return {"label": label, "n": 0}
        pp, pa, pb, pk = p_pred[idx], p_a[idx], p_b[idx], p_k[idx]
        total_brier = float(np.nanmean((pp[:, None] - rollout_outcomes[idx]) ** 2))
        irred = float(0.5 * (pa * (1.0 - pb) + pb * (1.0 - pa)).mean())
        gap_mse = float(((pp - pa) * (pp - pb)).mean())
        gap_rmse = float(np.sqrt(max(0.0, gap_mse)))
        corr = float(np.corrcoef(pp, pk)[0, 1]) if len(idx) > 2 else float("nan")
        return {
            "label": label,
            "n": int(len(idx)),
            "total_brier": total_brier,
            "irreducible_draw_var": irred,
            "gap_mse": gap_mse,
            "gap_rmse_pp": gap_rmse * 100.0,
            "bias_pp": float((pk - pp).mean()) * 100.0,
            "miss20_pct": float((np.abs(pp - pk) > 0.20).mean()) * 100.0,
            "miss25_pct": float((np.abs(pp - pk) > 0.25).mean()) * 100.0,
            "sign_flip_pct": float(
                (((pp < 0.35) & (pk > 0.65)) | ((pp > 0.65) & (pk < 0.35))).mean()
            )
            * 100.0,
            "corr": corr,
        }

    decomp = [
        summarize("All sampled roots (T0-7)", np.ones(len(roots), dtype=bool)),
        summarize("Turn 0-1 (opening)", r_turn <= 1),
        summarize("Turns 2-4 (early-mid)", (r_turn >= 2) & (r_turn <= 4)),
        summarize("Turns 5-7 (mid)", (r_turn >= 5) & (r_turn <= 7)),
        summarize("Uncertain (0.15<=p32<=0.85)", (p_k >= 0.15) & (p_k <= 0.85)),
        summarize("Opp hand 0-1 cards (T2-7)", (r_turn >= 2) & (r_oh <= 1)),
        summarize(
            "Opp hand 2-3 cards (T2-7)", (r_turn >= 2) & (r_oh >= 2) & (r_oh <= 3)
        ),
        summarize("Opp hand 4+ cards (T2-7)", (r_turn >= 2) & (r_oh >= 4)),
        summarize(
            "Behind board+Ahead hand (T2-7)",
            (r_turn >= 2) & ((r_oc - r_mc) >= 1) & ((r_mh - r_oh) >= 1),
        ),
    ]

    mid_idx = np.flatnonzero((r_turn >= 2) & np.isfinite(p_k))
    order = mid_idx[np.argsort(-np.abs(p_k[mid_idx] - p_pred[mid_idx]))]
    top_misses: list[dict[str, Any]] = []
    for rank, idx in enumerate(order[:12], 1):
        r = roots[int(idx)]
        info = inspect_root_state(r)
        top_misses.append(
            {
                "rank": rank,
                "game_id": r.game_id,
                "turn": r.full_turn,
                "seat": r.seat,
                "pred_pct": r.pred * 100.0,
                "p_k_pct": float(p_k[idx]) * 100.0,
                "err_pp": float(p_k[idx] - r.pred) * 100.0,
                "life": [r.my_life, r.opp_life],
                "hand": [r.my_hand, r.opp_hand],
                "creatures": [r.my_creatures, r.opp_creatures],
                "power": [r.my_power, r.opp_power],
                "lands": [r.my_lands, r.opp_lands],
                **info,
            }
        )
    return decomp, top_misses


# -- Plotting (lazy matplotlib import) ----------------------------------------


def render_plots(data_dir: Path, out_dir: Path) -> None:
    """Render reliability, phase, distance, progress, and 32-rollout diagnostic charts."""
    import matplotlib.pyplot as plt

    out_dir.mkdir(parents=True, exist_ok=True)
    summary = json.loads((data_dir / "summary.json").read_text())
    sp = np.load(data_dir / "held_out_self_play.npz")

    bg, fg, grid = "#FBF8F1", "#2B241D", "#E5DDD0"
    red, teal, ochre, plum, muted = (
        "#A63A2B",
        "#2A6B78",
        "#C5892B",
        "#6D3E5E",
        "#8B7D6B",
    )
    plt.rcParams.update(
        {
            "figure.facecolor": bg,
            "axes.facecolor": bg,
            "axes.edgecolor": muted,
            "axes.labelcolor": fg,
            "text.color": fg,
            "xtick.color": fg,
            "ytick.color": fg,
            "grid.color": grid,
            "font.size": 9.5,
        }
    )

    # 1. Main reliability diagram + density
    fig, (ax1, ax2) = plt.subplots(
        2,
        1,
        figsize=(8.5, 8.2),
        dpi=160,
        gridspec_kw={"height_ratios": [3.2, 1.0]},
        sharex=True,
    )
    ax1.plot(
        [0, 100],
        [0, 100],
        "--",
        color=muted,
        lw=1.2,
        label="Perfect calibration (y = x)",
    )
    bins_sp = summary["overall"]["held_out_self_play"]["bins"]
    ax1.plot(
        [b["mean_pred_pct"] for b in bins_sp],
        [b["true_win_pct"] for b in bins_sp],
        "-o",
        color=red,
        lw=2.0,
        label=f"Held-out self-play (ECE={summary['overall']['held_out_self_play']['ece_pp']:.2f}pp)",
    )
    if "held_out_vs_heuristic" in summary["overall"]:
        bins_h = summary["overall"]["held_out_vs_heuristic"]["bins"]
        ax1.plot(
            [b["mean_pred_pct"] for b in bins_h],
            [b["true_win_pct"] for b in bins_h],
            "-s",
            color=ochre,
            lw=1.8,
            label="Held-out vs Heuristic v4",
        )
    ax1.set_ylabel("Empirical true win rate (%)")
    ax1.set_title("Value Head (V) Reliability Diagram")
    ax1.set_xlim(0, 100)
    ax1.set_ylim(0, 100)
    ax1.grid(True, alpha=0.7)
    ax1.legend(loc="lower right", frameon=True, facecolor=bg, edgecolor=grid)

    ax2.bar(
        [(b["bin_lo_pct"] + b["bin_hi_pct"]) / 2.0 for b in bins_sp],
        [b["share_pct"] for b in bins_sp],
        width=4.4,
        color=red,
        alpha=0.7,
    )
    ax2.set_xlabel("V estimated win probability (V + 1) / 2 (%)")
    ax2.set_ylabel("Share of states (%)")
    ax2.grid(True, axis="y", alpha=0.7)
    plt.tight_layout()
    fig.savefig(out_dir / "v_calibration_main.png", dpi=160)
    plt.close(fig)

    # 2. Four-panel deep diagnostic (if rollout_roots.npz exists)
    roots_path = data_dir / "rollout_roots.npz"
    if roots_path.exists():
        roots = np.load(roots_path)
        fig, axes = plt.subplots(2, 2, figsize=(13.5, 10.5), dpi=160)
        fig.suptitle(
            "Value Head (V) Deep Diagnostic — 32-Rollout Decomposition & Conditional Bias",
            fontsize=13.5,
            fontweight="bold",
            y=0.98,
        )

        # Panel A: 32-rollout scatter
        ax = axes[0, 0]
        pred_r = roots["pred"] * 100.0
        p32_r = roots["p_k"] * 100.0
        turn_r = roots["full_turn"]
        for lbl, mask, col, mk in [
            ("Turn 0–1", turn_r <= 1, ochre, "^"),
            ("Turns 2–4", (turn_r >= 2) & (turn_r <= 4), teal, "o"),
            ("Turns 5–7", (turn_r >= 5) & (turn_r <= 7), red, "s"),
        ]:
            ax.scatter(
                pred_r[mask],
                p32_r[mask],
                label=f"{lbl} (n={int(mask.sum())})",
                color=col,
                marker=mk,
                s=36,
                alpha=0.78,
                edgecolors="white",
                linewidths=0.4,
            )
        ax.plot([0, 100], [0, 100], "--", color=muted, lw=1.2)
        ax.set_xlim(0, 100)
        ax.set_ylim(0, 100)
        ax.set_xlabel("V estimated win probability (%)")
        ax.set_ylabel("32-rollout win rate (%)")
        ax.set_title("A. V(s) vs. 32-Rollout Win Rate (shuffle_libraries)")
        ax.grid(True, alpha=0.7)
        ax.legend(
            loc="upper left", frameon=True, facecolor=bg, edgecolor=grid, fontsize=8.5
        )

        # Panel B: Split-half Brier decomposition
        ax = axes[0, 1]
        decomp_map = {d["label"]: d for d in summary["rollout_decomposition"]}
        picks_b = [
            ("Turn 0-1 (opening)", "Turn 0–1"),
            ("Turns 2-4 (early-mid)", "Turns 2–4"),
            ("Turns 5-7 (mid)", "Turns 5–7"),
            ("Opp hand 0-1 cards (T2-7)", "Opp hand\n0–1"),
            ("Opp hand 2-3 cards (T2-7)", "Opp hand\n2–3"),
            ("Opp hand 4+ cards (T2-7)", "Opp hand\n4+"),
        ]
        rows_b = [
            (short, decomp_map[full])
            for full, short in picks_b
            if full in decomp_map and decomp_map[full]["n"] > 0
        ]
        x = np.arange(len(rows_b))
        irred = [r["irreducible_draw_var"] for _, r in rows_b]
        gap = [max(0.0, r["gap_mse"]) for _, r in rows_b]
        ax.bar(x, irred, color=teal, alpha=0.85, label="Irreducible draw + policy var")
        ax.bar(
            x, gap, bottom=irred, color=red, alpha=0.85, label="Gap to p*(both hands)"
        )
        for i, (_, r) in enumerate(rows_b):
            ax.text(
                i,
                r["total_brier"] + 0.005,
                f"RMSE\n{r['gap_rmse_pp']:.1f}pp",
                ha="center",
                va="bottom",
                fontsize=8,
            )
        ax.axhline(0.25, color=muted, ls="--", lw=1.0)
        ax.set_xticks(x)
        ax.set_xticklabels(
            [f"{short}\n(n={r['n']})" for short, r in rows_b], fontsize=8.2
        )
        ax.set_ylabel("Brier score decomposition")
        ax.set_ylim(0, 0.31)
        ax.set_title("B. Unbiased Split-Half Brier Decomposition")
        ax.grid(True, axis="y", alpha=0.7)
        ax.legend(
            loc="upper right", frameon=True, facecolor=bg, edgecolor=grid, fontsize=8
        )

        # Panel C: Conditional subgroup bias
        ax = axes[1, 0]
        cond_map = {c["name"]: c for c in summary["conditional"]}
        picks_c = [
            (
                "Behind board + Ahead hand",
                "Behind board (opp_cr-my_cr>=2) & Ahead hand (mh-oh>=2)",
            ),
            (
                "Behind board + Unplayable MV>=4",
                "Behind board (opp_cr-my_cr>=2) & Holding unplayable MV>=4",
            ),
            (
                "Behind board + Small hand (<=1)",
                "Behind board (opp_cr-my_cr>=2) & Empty/small hand (mh<=1)",
            ),
            (
                "Ahead board + Behind hand",
                "Ahead board (my_cr-opp_cr>=2) & Behind hand (oh-mh>=2)",
            ),
            (
                "Ahead board + Opp empty hand",
                "Ahead board (my_cr-opp_cr>=2) & Opp empty hand (oh<=1)",
            ),
            ("Opp life<=6 + Opp hand>=4", "Opp low life (<=6) & Opp big hand (>=4)"),
            ("My life<=6 + My hand>=4", "My low life (<=6) & My big hand (>=4)"),
        ]
        lbls_c, vals_c, elo, ehi, cols_c = [], [], [], [], []
        for short, full in picks_c:
            r = cond_map.get(full)
            if not r or r["n"] == 0 or not np.isfinite(r["bias_pp"]):
                continue
            b = r["bias_pp"]
            lbls_c.append(f"{short} (n={r['n']:,})")
            vals_c.append(b)
            elo.append(max(0.0, b - r["ci_lo"]) if np.isfinite(r["ci_lo"]) else 0.0)
            ehi.append(max(0.0, r["ci_hi"] - b) if np.isfinite(r["ci_hi"]) else 0.0)
            cols_c.append(teal if b >= 0 else red)
        y = np.arange(len(lbls_c))
        ax.barh(y, vals_c, color=cols_c, alpha=0.82)
        ax.errorbar(
            vals_c,
            y,
            xerr=[elo, ehi],
            fmt="none",
            ecolor=fg,
            elinewidth=1.1,
            capsize=2.5,
        )
        ax.axvline(0, color=fg, lw=1.0)
        ax.set_yticks(y)
        ax.set_yticklabels(lbls_c, fontsize=8.2)
        ax.invert_yaxis()
        ax.set_xlabel("Actual win % − V predicted win % (pp)")
        ax.set_title("C. Conditional Calibration Bias")
        ax.grid(True, axis="x", alpha=0.7)

        # Panel D: Even-board hand advantage
        ax = axes[1, 1]
        picks_d = [
            ("<= -3", "Hand diff <= -3 (even board)"),
            ("-2..-1", "Hand diff -2..-1 (even board)"),
            ("0", "Hand diff 0 (even board)"),
            ("+1..+2", "Hand diff +1..+2 (even board)"),
            (">= +3", "Hand diff >= +3 (even board)"),
        ]
        xd, pd, td = [], [], []
        for short, full in picks_d:
            r = cond_map.get(full)
            if r and r["n"] > 0:
                xd.append(f"{short}\n(n={r['n']:,})")
                pd.append(r["pred_pct"])
                td.append(r["true_pct"])
        xi = np.arange(len(xd))
        ax.plot(xi, pd, "-o", color=ochre, lw=2.0, label="Mean V pred %")
        ax.plot(xi, td, "-s", color=plum, lw=2.0, label="Actual win %")
        ax.set_xticks(xi)
        ax.set_xticklabels(xd, fontsize=8.5)
        ax.set_ylabel("Win probability (%)")
        ax.set_ylim(15, 85)
        ax.set_title("D. Hand Advantage on Even Board (T3–8)")
        ax.grid(True, alpha=0.7)
        ax.legend(
            loc="upper left", frameon=True, facecolor=bg, edgecolor=grid, fontsize=8.5
        )

        plt.tight_layout(rect=[0, 0, 1, 0.955])
        fig.savefig(out_dir / "v_diagnostic.png", dpi=160)
        plt.close(fig)

    # Suppress unused variable lint on loaded array if only summary is plotted
    _ = sp["v"]
    print(f"Saved plots to {out_dir}", flush=True)


# -- CLI ----------------------------------------------------------------------


def _load_policy(
    checkpoint: Path, backend_name: BackendName, precision: PrecisionName
) -> tuple[Any, ObservationSpace]:
    backend = (
        resolve(backend_name, precision=precision)
        if backend_name == "mlx"
        else resolve(backend_name)
    )
    policy, space = backend.load_policy(
        checkpoint, bucketed_shapes=True, live_tokens=True
    )
    if hasattr(policy, "prepare_inference"):
        policy.prepare_inference()
    return policy, space


def run_command(args: argparse.Namespace) -> None:
    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    policy, space = _load_policy(args.checkpoint, args.backend, args.precision)
    print(
        f"Loaded {args.checkpoint} (backend={args.backend}, precision={args.precision})",
        flush=True,
    )

    overall: dict[str, Any] = {}
    sp_specs = build_specs("held_out", args.held_out_deals, "self")
    sp_data, roots = collect_games(
        policy,
        space,
        sp_specs,
        num_streams=args.streams,
        rng_seed=args.seed,
        label="held_out_self_play",
        n_roots_early=args.roots_early,
        n_roots_mid=args.roots_mid,
    )
    np.savez_compressed(out_dir / "held_out_self_play.npz", **sp_data)
    sp_sum, sp_bins = calibration_summary(
        sp_data["v"], sp_data["outcome"], sp_data["deal_id"]
    )
    overall["held_out_self_play"] = {**sp_sum.__dict__, "bins": sp_bins}

    if args.train_deals > 0:
        tr_specs = build_specs("train", args.train_deals, "self")
        tr_data, _ = collect_games(
            policy,
            space,
            tr_specs,
            num_streams=args.streams,
            rng_seed=args.seed + 1001,
            label="train_self_play",
        )
        np.savez_compressed(out_dir / "train_self_play.npz", **tr_data)
        tr_sum, tr_bins = calibration_summary(
            tr_data["v"], tr_data["outcome"], tr_data["deal_id"]
        )
        overall["train_self_play"] = {**tr_sum.__dict__, "bins": tr_bins}

    if args.heuristic_deals > 0:
        h_specs = build_specs("held_out", args.heuristic_deals, "heuristic")
        h_data, _ = collect_games(
            policy,
            space,
            h_specs,
            num_streams=args.streams,
            rng_seed=args.seed + 2002,
            label="held_out_vs_heuristic",
        )
        np.savez_compressed(out_dir / "held_out_vs_heuristic.npz", **h_data)
        h_sum, h_bins = calibration_summary(
            h_data["v"], h_data["outcome"], h_data["deal_id"]
        )
        overall["held_out_vs_heuristic"] = {**h_sum.__dict__, "bins": h_bins}

    conditional = conditional_bias_table(sp_data)
    patience = patience_and_filtering_analysis(sp_data)

    decomp: list[dict[str, Any]] = []
    top_misses: list[dict[str, Any]] = []
    if roots and args.rollouts > 0:
        rollout_outcomes = run_root_rollouts(
            policy,
            space,
            roots,
            sp_specs[0].setup,
            rollouts_per_root=args.rollouts,
            num_streams=max(args.streams, 64),
            rng_seed=args.seed + 9000,
        )
        np.savez_compressed(
            out_dir / "rollout_roots.npz",
            pred=np.array([r.pred for r in roots], dtype=np.float64),
            p_k=np.nanmean(rollout_outcomes, axis=1),
            rollout_outcomes=rollout_outcomes,
            full_turn=np.array([r.full_turn for r in roots], dtype=np.int32),
            opp_hand=np.array([r.opp_hand for r in roots], dtype=np.int32),
            my_hand=np.array([r.my_hand for r in roots], dtype=np.int32),
        )
        decomp, top_misses = rollout_decomposition(roots, rollout_outcomes)

    summary = {
        "checkpoint": str(args.checkpoint),
        "overall": overall,
        "conditional": conditional,
        "patience": patience,
        "rollout_decomposition": decomp,
        "top_misses": top_misses,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    print(f"Wrote {out_dir / 'summary.json'}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Value-head calibration, 32-rollout decomposition, and impatience diagnostics."
    )
    sub = parser.add_subparsers(dest="command", required=True)

    run_p = sub.add_parser(
        "run", help="Collect evaluation games, rollouts, and summary.json"
    )
    run_p.add_argument("--checkpoint", type=Path, required=True)
    run_p.add_argument("--out-dir", type=Path, required=True)
    run_p.add_argument("--backend", choices=("mlx", "torch"), default="mlx")
    run_p.add_argument(
        "--precision",
        choices=("float32", "bfloat16", "tf32", "bf16"),
        default="bfloat16",
    )
    run_p.add_argument("--held-out-deals", type=int, default=160)
    run_p.add_argument("--train-deals", type=int, default=0)
    run_p.add_argument("--heuristic-deals", type=int, default=0)
    run_p.add_argument("--roots-early", type=int, default=30)
    run_p.add_argument("--roots-mid", type=int, default=130)
    run_p.add_argument("--rollouts", type=int, default=32)
    run_p.add_argument("--streams", type=int, default=64)
    run_p.add_argument("--seed", type=int, default=202601)

    plot_p = sub.add_parser(
        "plot", help="Render diagnostic charts from a completed run directory"
    )
    plot_p.add_argument("--data-dir", type=Path, required=True)
    plot_p.add_argument("--out-dir", type=Path, required=True)

    args = parser.parse_args()
    if args.command == "run":
        run_command(args)
    else:
        render_plots(args.data_dir, args.out_dir)


if __name__ == "__main__":
    main()
