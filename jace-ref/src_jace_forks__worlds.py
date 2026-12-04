"""Viewer-safe opponent world materialization on `managym 0.2.7`.

Constructs format-legal opponent decklist hypotheses and materialized hidden
hands using `env.known_decklist`, `env.hypothesize_decklist`,
`env.hidden_hand_constraints_json`, and `env.materialize_sampled_hand`.
"""

from __future__ import annotations

import functools
import json
import math
import random
from typing import TYPE_CHECKING, Protocol

import managym
from managym.enums import ZoneEnum

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from jace.belief import BeliefOverride, BeliefState

__all__ = ("extract_revealed_hand_cards", "materialize_world")

_FALLBACK_BASIC = "Mountain"


class _HandCardObs(Protocol):
    @property
    def agent(self) -> object: ...
    @property
    def agent_cards(self) -> Sequence[object]: ...
    @property
    def opponent_cards(self) -> Sequence[object]: ...


def extract_revealed_hand_cards(obs: _HandCardObs, *, hero_seat: int) -> dict[str, int]:
    agent_idx = int(getattr(obs.agent, "player_index", -1))
    cards = obs.opponent_cards if agent_idx == hero_seat else obs.agent_cards
    hand_zone = int(ZoneEnum.HAND)
    counts: dict[str, int] = {}
    for card in cards:
        if not bool(getattr(card, "is_token", False)) and int(getattr(card, "zone", -1)) == hand_zone:
            chars = getattr(card, "characteristics", None)
            name = str(getattr(chars, "name", ""))
            if name:
                counts[name] = counts.get(name, 0) + 1
    return counts


@functools.lru_cache(maxsize=1)
def _eligible_catalog_cards() -> frozenset[str]:
    defs = managym.content_pool(managym.WORLD_SETUP)["definitions"]
    return frozenset(str(entry["registry_name"]) for entry in defs if entry.get("eligibility") == "eligible")


def _sample_from_candidates(entries: list[tuple[str, float, int]], *, count: int, rng: random.Random) -> dict[str, int]:
    picked: dict[str, int] = {}
    if count <= 0 or not entries:
        return picked
    names = [item[0] for item in entries]
    weights = [item[1] for item in entries]
    avail = [item[2] for item in entries]
    for _ in range(count):
        active = [w if c > 0 else 0.0 for w, c in zip(weights, avail, strict=True)]
        draw_weights = active if sum(active) > 0.0 else weights
        if sum(draw_weights) <= 0.0:
            break
        idx = rng.choices(range(len(names)), weights=draw_weights, k=1)[0]
        avail[idx] = max(0, avail[idx] - 1)
        picked[names[idx]] = picked.get(names[idx], 0) + 1
    return picked


def _add_counts(target: dict[str, int], extra: Mapping[str, int]) -> None:
    for name, count in extra.items():
        if count > 0:
            target[name] = target.get(name, 0) + count


def _hidden_pins(overrides: BeliefOverride | None, *, known_hand: Mapping[str, int]) -> dict[str, int]:
    if overrides is None:
        return {}
    return {
        name: extra
        for name, count in sorted(overrides.pinned_in_hand.items())
        if (extra := count - known_hand.get(name, 0)) > 0
    }


def _place_constrained_pins(
    pins: Mapping[str, int],
    *,
    pool: dict[str, int],
    budget: int,
    unmaterialized_pins: set[str],
) -> dict[str, int]:
    hand: dict[str, int] = {}
    remaining = budget
    for name, need in pins.items():
        take = min(need, pool.get(name, 0), remaining)
        if take > 0:
            hand[name] = take
            pool[name] -= take
            remaining -= take
        if take < need:
            unmaterialized_pins.add(name)
    return hand


def _fill_from_pool(
    hand: dict[str, int],
    *,
    pool: dict[str, int],
    belief: BeliefState,
    excluded: frozenset[str],
    needed: int,
    rng: random.Random,
) -> dict[str, int]:
    if needed <= 0:
        return hand
    probs_list = belief.hand_probs.detach().cpu().tolist()
    prob_map = {n: max(1e-6, float(p)) for n, p in zip(belief.card_names, probs_list, strict=True)}
    preferred = [(n, prob_map.get(n, 1e-6), c) for n, c in sorted(pool.items()) if c > 0 and n not in excluded]
    fallback = [(n, prob_map.get(n, 1e-6), c) for n, c in sorted(pool.items()) if c > 0 and n in excluded]
    for group in (preferred, fallback):
        rem = needed - sum(hand.values())
        if rem <= 0:
            break
        cap = min(rem, sum(item[2] for item in group))
        _add_counts(hand, _sample_from_candidates(group, count=cap, rng=rng))
    return hand


def _materialize_open_world(
    env: managym.Env,
    belief: BeliefState,
    *,
    viewer: int,
    overrides: BeliefOverride | None,
    world_seed: int,
    unmaterialized_pins: set[str],
) -> managym.Env:
    constraints_json = env.hidden_hand_constraints_json(viewer)
    constraints = json.loads(constraints_json)
    known_hand = {str(k): int(v) for k, v in constraints.get("known_hand", {}).items()}
    hidden_slots = max(0, int(constraints.get("hand_size", 0)) - sum(known_hand.values()))
    if hidden_slots == 0:
        return env.snapshot().restore(managym.RestoreOptions.determinize(viewer=viewer, seed=world_seed))
    pool = {str(k): int(v) for k, v in constraints.get("pool", {}).items() if int(v) > 0}
    pins = _hidden_pins(overrides, known_hand=known_hand)
    target_hand = _place_constrained_pins(pins, pool=pool, budget=hidden_slots, unmaterialized_pins=unmaterialized_pins)
    excluded = overrides.excluded_cards if overrides is not None else frozenset()
    _fill_from_pool(
        target_hand,
        pool=pool,
        belief=belief,
        excluded=excluded,
        needed=hidden_slots,
        rng=random.Random(world_seed),
    )
    return env.materialize_sampled_hand(viewer, constraints_json, target_hand, world_seed)


def _place_closed_pins(
    pins: Mapping[str, int],
    *,
    catalog: frozenset[str],
    hidden_slots: int,
    unmaterialized_pins: set[str],
) -> dict[str, int]:
    target_hand: dict[str, int] = {}
    for name, count in pins.items():
        if name not in catalog:
            unmaterialized_pins.add(name)
            continue
        take = min(count, max(0, hidden_slots - sum(target_hand.values())))
        if take > 0:
            target_hand[name] = target_hand.get(name, 0) + take
    return target_hand


def _sample_closed_hand(
    belief: BeliefState,
    *,
    catalog: frozenset[str],
    hidden_slots: int,
    known_hand: Mapping[str, int],
    overrides: BeliefOverride | None,
    rng: random.Random,
    unmaterialized_pins: set[str],
) -> dict[str, int]:
    excluded = overrides.excluded_cards if overrides is not None else frozenset()
    pins = _hidden_pins(overrides, known_hand=known_hand)
    target_hand = _place_closed_pins(
        pins, catalog=catalog, hidden_slots=hidden_slots, unmaterialized_pins=unmaterialized_pins
    )
    probs = belief.hand_probs.detach().cpu().tolist()
    copies = belief.deck_copies.detach().cpu().tolist()
    hand_entries = [
        (n, float(p), max(0, max(1, math.ceil(float(q))) - target_hand.get(n, 0)))
        for n, p, q in zip(belief.card_names, probs, copies, strict=True)
        if n in catalog and n not in excluded and float(p) > 0.0
    ]
    hand_rem = max(0, hidden_slots - sum(target_hand.values()))
    _add_counts(target_hand, _sample_from_candidates(hand_entries, count=hand_rem, rng=rng))
    if (pad := hidden_slots - sum(target_hand.values())) > 0:
        target_hand[_FALLBACK_BASIC] = target_hand.get(_FALLBACK_BASIC, 0) + pad
    return target_hand


def _build_proposed_main(
    known: managym.KnownDecklist,
    belief: BeliefState,
    *,
    target_hand: Mapping[str, int],
    catalog: frozenset[str],
    excluded: frozenset[str],
    rng: random.Random,
) -> dict[str, int]:
    proposed_main = dict(known.known_main)
    _add_counts(proposed_main, target_hand)
    lib_rem = max(0, int(known.main_size) - sum(proposed_main.values()))
    copies = belief.deck_copies.detach().cpu().tolist()
    lib_entries = [
        (n, max(1e-6, float(q)), max(1, math.ceil(float(q)) - proposed_main.get(n, 0)))
        for n, q in zip(belief.card_names, copies, strict=True)
        if n in catalog and n not in excluded and float(q) > 0.0
    ]
    _add_counts(proposed_main, _sample_from_candidates(lib_entries, count=lib_rem, rng=rng))
    if (pad := int(known.main_size) - sum(proposed_main.values())) > 0:
        proposed_main[_FALLBACK_BASIC] = proposed_main.get(_FALLBACK_BASIC, 0) + pad
    return proposed_main


def _materialize_closed_world(
    env: managym.Env,
    belief: BeliefState,
    *,
    viewer: int,
    known: managym.KnownDecklist,
    overrides: BeliefOverride | None,
    world_seed: int,
    unmaterialized_pins: set[str],
) -> managym.Env:
    viewer_obs = env.observation_for_player(viewer)
    known_hand = extract_revealed_hand_cards(viewer_obs, hero_seat=viewer)
    actual_hand_size = int(viewer_obs.opponent.zone_counts[int(ZoneEnum.HAND)])
    hidden_slots = max(0, actual_hand_size - sum(known_hand.values()))
    catalog = _eligible_catalog_cards()
    rng = random.Random(world_seed)
    target_hand = _sample_closed_hand(
        belief,
        catalog=catalog,
        hidden_slots=hidden_slots,
        known_hand=known_hand,
        overrides=overrides,
        rng=rng,
        unmaterialized_pins=unmaterialized_pins,
    )
    excluded = overrides.excluded_cards if overrides is not None else frozenset()
    proposed_main = _build_proposed_main(
        known, belief, target_hand=target_hand, catalog=catalog, excluded=excluded, rng=rng
    )
    proposed_sb = dict(known.known_sideboard)
    if (sb_pad := int(known.sideboard_size) - sum(proposed_sb.values())) > 0:
        proposed_sb[_FALLBACK_BASIC] = proposed_sb.get(_FALLBACK_BASIC, 0) + sb_pad
    branch = env.hypothesize_decklist(known, managym.Deck(proposed_main, proposed_sb or None), world_seed)
    if hidden_slots == 0:
        return branch
    constraints_json = branch.hidden_hand_constraints_json(viewer)
    return branch.materialize_sampled_hand(viewer, constraints_json, target_hand, world_seed)


def materialize_world(
    env: managym.Env,
    belief: BeliefState,
    *,
    opp_seat: int,
    overrides: BeliefOverride | None,
    world_seed: int,
    unmaterialized_pins: set[str],
) -> managym.Env:
    viewer = 1 - opp_seat
    known = env.known_decklist(viewer)
    if known.complete:
        return _materialize_open_world(
            env,
            belief,
            viewer=viewer,
            overrides=overrides,
            world_seed=world_seed,
            unmaterialized_pins=unmaterialized_pins,
        )
    return _materialize_closed_world(
        env,
        belief,
        viewer=viewer,
        known=known,
        overrides=overrides,
        world_seed=world_seed,
        unmaterialized_pins=unmaterialized_pins,
    )
