"""Paired choices on recorded hands and conditional redraws at replay roots."""

from bisect import bisect_left
from collections import Counter, defaultdict
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from itertools import batched
import json
from pathlib import Path
from typing import TypedDict

import numpy as np

from manabot.belief.deck_gameplay import JournalCursor, replay_closed_game
import managym
from managym.enums import ActionEnum, ActionSpaceEnum, ZoneEnum

type Choose = Callable[[Sequence[managym.Observation]], list[int]]
type Tags = dict[str, dict[int, set[str]]]


class SensitivityRow(TypedDict):
    slice: str
    attempted: int
    admitted: int
    changed_hand: int
    changed_choice: int
    changed_with_different_hand: int
    changed_with_both_offers_legal: int
    replay_agreement: int


@dataclass(frozen=True, slots=True)
class ChoicePair:
    observed: managym.Observation
    redrawn: managym.Observation
    recorded: int
    tags: frozenset[str]


def hand(observation: managym.Observation) -> Counter[int]:
    return Counter(
        card.registry_key
        for card in observation.agent_cards
        if int(card.zone) == ZoneEnum.HAND
    )


def redraw(
    env: managym.Env, observed: managym.Observation, deck: managym.Deck, seed: int
) -> managym.Observation | None:
    """Use the other seat's knowledge to redraw the actor's residual hand.

    The native hypothesis also samples unseen library slots and hidden objects.
    Keep the original actor-visible context and reject branches where a second
    visible zone or continuation changed.
    """
    actor = observed.agent.player_index
    try:
        sampled = env.hypothesize_decklist(
            env.known_decklist(1 - actor), deck, seed
        ).decision_observation()
    except managym.AgentError:
        # A retained private payment or replacement can pin an unsampleable prompt.
        return None
    dealt = hand(sampled)
    if (
        sampled.agent.player_index != actor
        or dealt.total() != hand(observed).total()
        or not dealt >= Counter(observed.agent.known_hand)
        or sampled.continuation_json() != observed.continuation_json()
    ):
        return None

    before = json.loads(observed.toJSON())
    after = json.loads(sampled.toJSON())
    context_before = before.copy()
    context_after = after.copy()
    for context in (context_before, context_after):
        for key in ("action_space", "recent_events", "policy_history"):
            context.pop(key, None)
        context["agent"] = {
            key: value
            for key, value in context["agent"].items()
            if key != "unseen_counts"
        }
        context["agent_cards"] = {
            card["id"]: card
            for card in context["agent_cards"]
            if card["zone"] != ZoneEnum.HAND
        }
        context["agent_sideboard"] = Counter(
            card["registry_key"] for card in context["agent_sideboard"]
        )
    if context_before != context_after:
        return None
    before["action_space"] = after["action_space"]
    before["agent_cards"] = after["agent_cards"]
    before["agent_sideboard"] = after["agent_sideboard"]
    if "unseen_counts" in after["agent"]:
        before["agent"]["unseen_counts"] = after["agent"]["unseen_counts"]
    else:
        before["agent"].pop("unseen_counts", None)
    return managym.Observation.from_json(
        json.dumps(before), continuation_json=observed.continuation_json()
    )


def offers(obs: managym.Observation) -> list[tuple[object, ...]]:
    """Compare offers across draws, including the printing of any hand focus."""
    keys = {
        card.id: ("hand", card.registry_key)
        for card in obs.agent_cards
        if int(card.zone) == ZoneEnum.HAND
    }
    keys.update(
        (card.candidate_id, ("sideboard", card.registry_key))
        for card in obs.agent_sideboard
    )
    return [
        (
            int(action.action_type),
            tuple(keys.get(key, ("public", key)) for key in action.focus),
            action.declared,
            action.mode_index,
            action.ability_index,
            action.continuation_index,
            action.name_index,
            action.name_group,
            action.spell_profile,
            action.play_route,
            action.division_amount,
            action.description,
        )
        for action in obs.action_space.actions
    ]


def decision_tags(
    viewer_decisions: Sequence[int],
    opponent_decisions: Sequence[int],
    root_tags: dict[int, frozenset[str]],
) -> dict[int, set[str]]:
    """Attach a root's public-history slices to the last opposing choice it saw."""
    tagged: dict[int, set[str]] = defaultdict(set)
    for index in viewer_decisions:
        position = bisect_left(opponent_decisions, index)
        if position and index in root_tags:
            tagged[opponent_decisions[position - 1]].update(root_tags[index])
    return tagged


def measure_hand_sensitivity(
    path: Path, choose: Choose, tags: Tags, slices: Sequence[str], seed: int
) -> list[SensitivityRow]:
    """Measure semantic choice changes with one constrained redraw per decision."""
    _, games = JournalCursor().read_new_games(path)
    rng = np.random.default_rng(seed)
    action_slices = (
        "open_mana_opportunity",
        "pass_with_open_mana",
        "attack_offer",
        "land_play",
    )
    rows: dict[str, SensitivityRow] = {
        label: {
            "slice": label,
            "attempted": 0,
            "admitted": 0,
            "changed_hand": 0,
            "changed_choice": 0,
            "changed_with_different_hand": 0,
            "changed_with_both_offers_legal": 0,
            "replay_agreement": 0,
        }
        for label in ("all", *slices, *action_slices)
    }
    for key, game, skip_trivial in games:
        decks = [managym.Deck(p.decklist, p.sideboard) for p in game.players]
        pairs = []
        for index, env, obs, action in replay_closed_game(
            game, skip_trivial=skip_trivial
        ):
            labels = {"all", *tags.get(key, {}).get(index, ())}
            recorded = obs.action_space.actions[action]
            kind = int(recorded.action_type)
            if kind == ActionEnum.PRIORITY_PLAY_LAND:
                labels.add("land_play")
            elif kind == ActionEnum.DECLARE_ATTACKER and recorded.declared:
                labels.add("attack_offer")
            if (
                int(obs.action_space.action_space_type) == ActionSpaceEnum.PRIORITY
                and obs.turn.active_player_id != obs.agent.id
                and sum(
                    land.characteristics.card_types.is_land and not land.tapped
                    for land in obs.agent_permanents
                )
                >= 2
            ):
                labels.add("open_mana_opportunity")
                if kind == ActionEnum.PRIORITY_PASS_PRIORITY:
                    labels.add("pass_with_open_mana")
            for label in labels:
                rows[label]["attempted"] += 1
            replacement = redraw(
                env, obs, decks[obs.agent.player_index], int(rng.integers(2**63))
            )
            if replacement is not None:
                pairs.append(ChoicePair(obs, replacement, action, frozenset(labels)))
        for group in batched(pairs, 16):
            originals = choose([pair.observed for pair in group])
            redraws = choose([pair.redrawn for pair in group])
            for pair, first, second in zip(group, originals, redraws, strict=True):
                original_offers = offers(pair.observed)
                replacement_offers = offers(pair.redrawn)
                original = original_offers[first]
                replacement = replacement_offers[second]
                different = original != replacement
                changed_hand = hand(pair.observed) != hand(pair.redrawn)
                both_legal = (
                    original in replacement_offers and replacement in original_offers
                )
                agrees = original == original_offers[pair.recorded]
                for label in pair.tags:
                    row = rows[label]
                    row["admitted"] += 1
                    row["changed_hand"] += changed_hand
                    row["changed_choice"] += different
                    row["changed_with_different_hand"] += different and changed_hand
                    row["changed_with_both_offers_legal"] += (
                        different and changed_hand and both_legal
                    )
                    row["replay_agreement"] += agrees
    return list(rows.values())
