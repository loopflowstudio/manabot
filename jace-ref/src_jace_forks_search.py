"""Belief-conditioned local rollout search and opponent-world sampling.

Samples opponent hidden hands from public-observation `BeliefState`
distributions and evaluates legal root actions across paired CRN worlds in one
wide batched forward pass per ply.

Uses `managym 0.2.7` viewer-safe decklist hypothesis and hand materialization:
on closed-decklist games, `_materialize_world` builds a format-legal proposed
opponent `Deck` from `env.known_decklist(viewer)` + belief samples + pinned
counterfactuals (including cards absent from the opponent's true deck), calls
`env.hypothesize_decklist(known, proposed, seed)` to rewrite hidden zones and
reseed live RNG, and places the sampled hidden hand via
`branch.materialize_sampled_hand(...)`. On open-decklist games, it samples
directly from `env.hidden_hand_constraints_json(viewer)` without touching
public zones. Per-action branches reseed live RNG via
`world.snapshot().restore(RestoreOptions.exact(reseed=...))`.
"""

from __future__ import annotations

import random
import time
from dataclasses import dataclass
from typing import TYPE_CHECKING

import managym
import torch
from managym.enums import ZoneEnum

from jace.belief import (
    GAMEPLAY_SIGNAL_DIM,
    BayesianDeckPoolPrior,
    BeliefHistoryBatch,
    BeliefNet,
    BeliefOverride,
    BeliefState,
    FormatPrior,
    PriorBackendName,
    SetTransformerPrior,
    infer_belief_state,
    project_belief_overrides,
)
from jace.forks._search_select import (
    _action_stats,
    _select_action,
    _should_expand_probe,
)
from jace.forks._worlds import extract_revealed_hand_cards, materialize_world
from jace.forks.batch import (
    batched_eval,
    engine_error_types,
    hero_win_prob,
    safe_step,
    terminal_score,
)

if TYPE_CHECKING:
    from collections.abc import Sequence

    from torch import Tensor

    from jace.manabot_seam import ObservationSpace, PolicyInference

__all__ = (
    "SearchConfig",
    "SearchResult",
    "build_belief_from_obs",
    "extract_public_belief_inputs",
    "extract_revealed_hand_cards",
    "run_local_search",
    "sample_opponent_worlds",
)

_WORLD_STRIDE = 9973
_BRANCH_MULT = 1_000_003
_COLORS = 5
_TURN_SCALE = 20.0
_PHASE_SCALE = 10.0
_STEP_SCALE = 15.0
_LIFE_SCALE = 20.0
_BASIC_SLOTS = {"Plains": 0, "Island": 1, "Swamp": 2, "Mountain": 3, "Forest": 4}
_PUBLIC_ZONES = frozenset(
    int(z) for z in (ZoneEnum.BATTLEFIELD, ZoneEnum.GRAVEYARD, ZoneEnum.STACK, ZoneEnum.EXILE, ZoneEnum.COMMAND)
)


@dataclass(frozen=True, slots=True)
class SearchConfig:
    worlds: int = 16
    horizon_plies: int | None = 24
    max_plies: int = 240
    temperature: float = 0.0
    prior_only: bool = False
    prior_alpha: float = 0.0
    confidence_skip_prob: float | None = None
    probe_worlds: int = 0
    probe_expand_confidence: float = 0.90
    probe_expand_margin: float = 0.0


@dataclass(frozen=True, slots=True)
class SearchResult:
    chosen_action: int
    action_values: tuple[float, ...]
    action_ci95: tuple[tuple[float, float], ...]
    policy_priors: tuple[float, ...]
    worlds_sampled: int
    rollout_horizon: int | None
    elapsed_ms: float
    warnings: tuple[str, ...] = ()


@dataclass(slots=True)
class _SearchBranch:
    world_idx: int
    action_idx: int
    hero_idx: int
    env: managym.Env
    obs: managym.Observation | None
    rng: random.Random
    done: bool = False
    failed: bool = False
    steps: int = 0
    leaf_value: float | None = None


def _add_public_counts(
    counts: Tensor, perms: Sequence[managym.Permanent], *, cards: Sequence[managym.Card], idx_map: dict[str, int]
) -> None:
    for perm in perms:
        if (idx := None if bool(perm.is_token) else idx_map.get(str(perm.characteristics.name))) is not None:
            counts[idx] += 1.0
    for card in cards:
        ok = not bool(card.is_token) and int(card.zone) in _PUBLIC_ZONES
        if (idx := idx_map.get(str(card.characteristics.name)) if ok else None) is not None:
            counts[idx] += 1.0


def _opp_board_tells(
    opp: managym.Player, perms: Sequence[managym.Permanent]
) -> tuple[list[float], float, float, float, float]:
    pool = [float(v) for v in opp.mana]
    colors = [pool[i] if i < len(pool) else 0.0 for i in range(_COLORS)]
    untapped = attacked = blocked = recent_lands = 0.0
    for p in perms:
        if p.characteristics.card_types.is_land and not bool(p.tapped):
            untapped += 1.0
            if (slot := _BASIC_SLOTS.get(str(p.characteristics.name))) is not None:
                colors[slot] += 1.0
        attacked = 1.0 if (attacked or bool(p.attacking) or bool(p.attacked_this_turn)) else 0.0
        blocked = 1.0 if (blocked or bool(p.blocking)) else 0.0
        recent_lands += 1.0 if (p.characteristics.card_types.is_land and bool(p.entered_this_turn)) else 0.0
    return colors, untapped + sum(pool), attacked, blocked, recent_lands


def extract_public_belief_inputs(
    obs: managym.Observation, *, card_names: Sequence[str], hero_seat: int
) -> tuple[Tensor, Tensor, int, int]:
    if int(obs.agent.player_index) == hero_seat:
        hero, opp, perms, cards = obs.agent, obs.opponent, obs.opponent_permanents, obs.opponent_cards
    else:
        hero, opp, perms, cards = obs.opponent, obs.agent, obs.agent_permanents, obs.agent_cards
    revealed = torch.zeros(len(card_names), dtype=torch.float32)
    _add_public_counts(revealed, perms, cards=cards, idx_map={n: i for i, n in enumerate(card_names)})
    colors, total_open, attacked, blocked, recent_lands = _opp_board_tells(opp, perms)
    turn_sig = (
        obs.turn.turn_number / _TURN_SCALE,
        int(obs.turn.phase) / _PHASE_SCALE,
        int(obs.turn.step) / _STEP_SCALE,
    )
    opp_sig = (0.0 if bool(opp.is_active) else 1.0, attacked, blocked, float(opp.spells_cast), recent_lands)
    raw_sig = [*colors, total_open, *turn_sig, *opp_sig, hero.life / _LIFE_SCALE, opp.life / _LIFE_SCALE]
    sig = torch.tensor(raw_sig[:GAMEPLAY_SIGNAL_DIM], dtype=torch.float32)
    return revealed, sig, int(opp.zone_counts[int(ZoneEnum.HAND)]), int(opp.zone_counts[int(ZoneEnum.LIBRARY)])


def _prior_only_belief(
    raw_deck: Tensor, *, card_names: tuple[str, ...], hand_sz: int, lib_sz: int, backend_name: PriorBackendName
) -> BeliefState:
    unseen = hand_sz + lib_sz
    if unseen <= 0:
        z = torch.zeros(len(card_names), dtype=torch.float32)
        return BeliefState(card_names, z, z.clone(), hand_sz, lib_sz, backend_name)
    w = raw_deck.to(dtype=torch.float32).clamp_min(0.0)
    w = w if float(w.sum().item()) > 0.0 else torch.ones_like(w)
    deck = w * (float(unseen) / float(w.sum().item()))
    return BeliefState(card_names, deck, deck * (float(hand_sz) / float(unseen)), hand_sz, lib_sz, backend_name)


def _merge_revealed_hand_override(
    obs: managym.Observation, *, hero_seat: int, overrides: BeliefOverride | None
) -> BeliefOverride | None:
    known_hand = extract_revealed_hand_cards(obs, hero_seat=hero_seat)
    if not known_hand:
        return overrides
    if overrides is None:
        return BeliefOverride(pinned_in_hand=known_hand)
    merged_pins = dict(overrides.pinned_in_hand)
    for name, count in known_hand.items():
        merged_pins[name] = max(merged_pins.get(name, 0), count)
    excluded = frozenset(name for name in overrides.excluded_cards if name not in known_hand)
    return BeliefOverride(
        pinned_in_hand=merged_pins,
        excluded_cards=excluded,
        copy_multipliers=dict(overrides.copy_multipliers),
    )


def build_belief_from_obs(
    obs: managym.Observation,
    *,
    prior: FormatPrior,
    hero_seat: int,
    belief_net: BeliefNet | None = None,
    prior_only: bool = False,
    prior_backend: BayesianDeckPoolPrior | None = None,
    history: BeliefHistoryBatch | None = None,
) -> tuple[BeliefState, Tensor]:
    revealed, signals, hand_sz, lib_sz = extract_public_belief_inputs(
        obs, card_names=prior.card_names, hero_seat=hero_seat
    )
    backend = prior_backend if prior_backend is not None else BayesianDeckPoolPrior()
    name: PriorBackendName = "set_transformer" if isinstance(backend, SetTransformerPrior) else "bayesian_pool"
    if not prior_only and belief_net is not None:
        state = infer_belief_state(
            belief_net,
            prior=prior,
            revealed_counts=revealed,
            gameplay_signals=signals,
            opp_hand_size=hand_sz,
            opp_library_size=lib_sz,
            prior_backend=backend,
            history=history,
        )
    else:
        state = _prior_only_belief(
            backend.posterior_deck(revealed, prior),
            card_names=prior.card_names,
            hand_sz=hand_sz,
            lib_sz=lib_sz,
            backend_name=name,
        )
    known_hand = {
        k: v for k, v in extract_revealed_hand_cards(obs, hero_seat=hero_seat).items() if k in prior.card_names
    }
    if known_hand and sum(known_hand.values()) <= hand_sz:
        state = project_belief_overrides(
            state,
            (BeliefOverride(pinned_in_hand=known_hand),),
            revealed_counts=revealed,
            copy_limits=prior.copy_limits,
        )
    return state, revealed


def sample_opponent_worlds(
    env: managym.Env,
    belief: BeliefState,
    *,
    opp_seat: int,
    k: int,
    seed: int,
    revealed_counts: Tensor | None = None,
    copy_limits: Tensor | None = None,
    overrides: BeliefOverride | None = None,
    already_projected: bool = False,
    unmaterialized_pins: set[str] | None = None,
    world_offset: int = 0,
) -> list[managym.Env]:
    eff = belief
    if overrides is not None and not already_projected:
        rev = (
            revealed_counts if revealed_counts is not None else torch.zeros(len(belief.card_names), dtype=torch.float32)
        )
        eff = project_belief_overrides(belief, (overrides,), revealed_counts=rev, copy_limits=copy_limits)
    missing_pins = unmaterialized_pins if unmaterialized_pins is not None else set()
    return [
        materialize_world(
            env,
            eff,
            opp_seat=opp_seat,
            overrides=overrides,
            world_seed=seed + (world_offset + w) * _WORLD_STRIDE,
            unmaterialized_pins=missing_pins,
        )
        for w in range(max(0, k))
    ]


def _safe_restore_reseed(snap: managym.GameSnapshot, *, reseed: int) -> managym.Env | None:
    try:
        return snap.restore(managym.RestoreOptions.exact(reseed=reseed))
    except engine_error_types():
        return None


def _spawn_branches(
    worlds: Sequence[managym.Env], *, num_actions: int, hero_idx: int, seed: int, world_offset: int = 0
) -> list[_SearchBranch]:
    branches: list[_SearchBranch] = []
    for w_idx, world_env in enumerate(worlds):
        pseed = seed * _BRANCH_MULT + (world_offset + w_idx) * _WORLD_STRIDE
        snap = world_env.snapshot()
        for a_idx in range(num_actions):
            b_env = _safe_restore_reseed(snap, reseed=pseed)
            if b_env is not None:
                nobs, done, failed = safe_step(b_env, a_idx)
                br = _SearchBranch(
                    world_offset + w_idx, a_idx, hero_idx, b_env, nobs, random.Random(pseed), done, failed, 1
                )
            else:
                br = _SearchBranch(
                    world_offset + w_idx,
                    a_idx,
                    hero_idx,
                    world_env,
                    None,
                    random.Random(pseed),
                    done=True,
                    failed=True,
                )
            branches.append(br)
    return branches


def _step_branches(
    branches: Sequence[_SearchBranch], *, scope: PolicyInference, obs_space: ObservationSpace, config: SearchConfig
) -> None:
    limit = config.max_plies if config.horizon_plies is None else min(config.max_plies, config.horizon_plies)
    for _ in range(limit + 1):
        active = [b for b in branches if not b.done and b.obs is not None]
        if not active:
            break
        probs_b, vals_b, _ = batched_eval(scope, obs_space=obs_space, observations=[b.obs for b in active if b.obs])
        for b, probs, val in zip(active, probs_b, vals_b, strict=True):
            if not probs:
                b.done, b.failed = True, True
            elif b.steps >= limit:
                b.leaf_value = hero_win_prob(b.env, hero_idx=b.hero_idx, active_value=val)
                b.done = True
            else:
                b.obs, b.done, b.failed = safe_step(b.env, b.rng.choices(range(len(probs)), weights=probs, k=1)[0])
                b.steps += 1


def format_pin_materialization_warnings(unmaterialized_pins: set[str]) -> tuple[str, ...]:
    if not unmaterialized_pins:
        return ()
    names = ", ".join(sorted(unmaterialized_pins))
    prefix = "Could not materialize pinned card(s) under the current decklist constraints"
    return (f"{prefix}: {names}.",)


def run_local_search(
    env: managym.Env,
    obs: managym.Observation,
    *,
    scope: PolicyInference,
    obs_space: ObservationSpace,
    belief: BeliefState,
    config: SearchConfig,
    seed: int,
    revealed_counts: Tensor | None = None,
    copy_limits: Tensor | None = None,
    overrides: BeliefOverride | None = None,
    already_projected: bool = False,
) -> SearchResult:
    t0 = time.perf_counter()
    n_act = len(obs.action_space.actions)
    probs_list, _, _ = batched_eval(scope, obs_space=obs_space, observations=[obs])
    priors = probs_list[0] if probs_list and probs_list[0] else tuple([1.0 / max(1, n_act)] * n_act)
    conf_skip = config.confidence_skip_prob is not None and bool(priors) and max(priors) >= config.confidence_skip_prob
    if n_act <= 1 or config.worlds <= 0 or conf_skip:
        best_prior = max(range(n_act), key=lambda i: priors[i]) if n_act > 0 else 0
        ms = (time.perf_counter() - t0) * 1000.0
        return SearchResult(
            best_prior, (0.5,) * n_act, ((0.0, 1.0),) * n_act, tuple(priors), 0, config.horizon_plies, ms
        )
    hero, opp = int(obs.agent.player_index), int(obs.opponent.player_index)
    known_hand = extract_revealed_hand_cards(obs, hero_seat=hero)
    eff_overrides = _merge_revealed_hand_override(obs, hero_seat=hero, overrides=overrides)
    proj_done, unmaterialized_pins = already_projected and not known_hand, set()
    per_act: list[list[float]] = [[] for _ in range(n_act)]

    def _run_chunk(k: int, offset: int) -> int:
        worlds = sample_opponent_worlds(
            env,
            belief,
            opp_seat=opp,
            k=k,
            seed=seed,
            revealed_counts=revealed_counts,
            copy_limits=copy_limits,
            overrides=eff_overrides,
            already_projected=proj_done,
            unmaterialized_pins=unmaterialized_pins,
            world_offset=offset,
        )
        branches = _spawn_branches(worlds, num_actions=n_act, hero_idx=hero, seed=seed, world_offset=offset)
        _step_branches(branches, scope=scope, obs_space=obs_space, config=config)
        for b in branches:
            if not b.failed:
                per_act[b.action_idx].append(terminal_score(b.env, hero_idx=hero, leaf_value=b.leaf_value))
        return len(worlds)

    first_k = config.probe_worlds if 0 < config.probe_worlds < config.worlds else config.worlds
    total_worlds = _run_chunk(first_k, 0)
    stats = [_action_stats(s) for s in per_act]
    vals, ci95 = tuple(s[0] for s in stats), tuple(s[1] for s in stats)
    chosen = _select_action(
        vals, priors=priors, temperature=config.temperature, seed=seed, prior_alpha=config.prior_alpha
    )
    if first_k < config.worlds and _should_expand_probe(
        vals,
        priors=priors,
        probe_chosen=chosen,
        expand_confidence=config.probe_expand_confidence,
        expand_margin=config.probe_expand_margin,
    ):
        total_worlds += _run_chunk(config.worlds - first_k, first_k)
        stats = [_action_stats(s) for s in per_act]
        vals, ci95 = tuple(s[0] for s in stats), tuple(s[1] for s in stats)
        chosen = _select_action(
            vals, priors=priors, temperature=config.temperature, seed=seed, prior_alpha=config.prior_alpha
        )
    ms = (time.perf_counter() - t0) * 1000.0
    warnings = format_pin_materialization_warnings(unmaterialized_pins)
    return SearchResult(chosen, vals, ci95, tuple(priors), total_worlds, config.horizon_plies, ms, warnings)
