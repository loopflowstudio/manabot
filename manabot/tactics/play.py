"""Build a closed-decklist position and play it through its goal boundary."""

from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from functools import cache
import hashlib
import json

from manabot.env.match import Match
from manabot.infra.config import MatchConfig
from manabot.tactics.choices import (
    HERO,
    VILLAIN,
    PlayedAction,
    PositionError,
    action_evidence,
    resolve_choice,
    subjects,
)
from manabot.tactics.position import (
    AttachmentTarget,
    Hand,
    Line,
    PermanentSetup,
    Position,
    Side,
    TokenSetup,
)
from manabot.verify.text_observation import keep_opening_hands
import managym

Solver = Callable[[managym.Env, managym.Observation], int]


@dataclass(frozen=True)
class Play:
    env: managym.Env
    obs: managym.Observation
    line: tuple[PlayedAction, ...] = ()

    root_hand: Hand = ()
    """Hidden cards dealt at the tested root, identifying this world throughout play."""

    def fork(self) -> "Play":
        return replace(self, env=self.env.clone_env())


class OpeningMainSkipped(PositionError):
    """The deal had no native hero priority offer at the injection point."""


@cache
def suite_format(*, tla: bool) -> managym.format.Limited:
    """Scoped Limited rules for deck validation and the closed-decklist control."""
    limited = managym.format.Limited
    if tla:
        return limited.of_boosters(["tla"])
    return limited(eligible_card_names())


@cache
def eligible_card_names() -> tuple[str, ...]:
    return tuple(
        row["registry_name"]
        for row in managym.content_pool("world")["definitions"]
        if row["eligibility"] == "eligible"
    )


@cache
def format_card_names(*, tla: bool) -> tuple[str, ...]:
    if not tla:
        return eligible_card_names()
    legal = suite_format(tla=True).cards
    return tuple(
        row["registry_name"]
        for row in managym.content_pool("world")["definitions"]
        if legal[row["card_def_id"]]
    )


def deck_issues(position: Position, *, tla: bool = False) -> list[str]:
    rules = suite_format(tla=tla)
    return [
        f"{side} deck: {issue.message}"
        for side, deck in (
            ("hero", position.decks.hero),
            ("villain", position.decks.villain),
        )
        for issue in rules.issues(deck)
    ]


def matchup(position: Position) -> managym.GameSetup:
    return Match(
        MatchConfig(
            hero="hero",
            villain="villain",
            hero_deck=position.decks.hero,
            villain_deck=position.decks.villain,
            world=managym.WORLD_SETUP,
            decklists="closed",
        )
    ).to_rust()


def _seat_index(side: Side | None, default: int) -> int:
    if side is None:
        return default
    return HERO if side == "hero" else VILLAIN


def _resolve_attachment_host(
    position: Position,
    target: AttachmentTarget,
    obs: managym.Observation,
) -> int:
    permanents = (
        obs.agent_permanents if target.side == "hero" else obs.opponent_permanents
    )
    matches = [
        perm.id for perm in permanents if perm.characteristics.name == target.card
    ]
    if target.index >= len(matches):
        raise PositionError(
            f"{position.key}: attachment target {target.side}/{target.card}[{target.index}] not found"
        )
    return matches[target.index]


def build_worlds(
    position: Position, seed: int, setup: managym.GameSetup
) -> tuple[Play, ...]:
    """Build the root once, then deal each world's hidden villain hand into a fork.

    The prelude runs once with villain's hand empty and every hand's cards
    parked on the bottom of villain's library, so the worlds share card ids
    and history and differ only in the cards dealt at the tested decision.
    Without a hidden-card count there is one world, the root itself.
    """
    root = build_position(position, seed, setup)
    if position.villain_hidden_cards is None:
        return (root,)
    hands = position.worlds
    if len(hands) < 2:
        raise PositionError(
            f"{position.key}: villain_hidden_cards needs at least two possible hands"
        )
    edit = managym.GameStateEdit
    worlds: list[Play] = []
    for hand in hands:
        env = root.env.clone_env()
        obs = env.edit_game_state(
            [edit.move_card(VILLAIN, name, to="hand", zone="library") for name in hand]
        )
        worlds.append(Play(env, obs, root_hand=hand))
    return tuple(worlds)


def build_position(
    position: Position,
    seed: int,
    setup: managym.GameSetup,
) -> Play:
    """Rebuild the root using journaled GameStateEdits so replays open in Academy."""
    env = managym.Env(seed=seed)
    obs = keep_opening_hands(env, env.reset(setup)[0])
    if (
        obs.turn.turn_number != 1
        or obs.turn.phase != managym.PhaseEnum.PRECOMBAT_MAIN
        or obs.agent.player_index != HERO
        or obs.action_space.action_space_type != managym.ActionSpaceEnum.PRIORITY
    ):
        raise OpeningMainSkipped(
            f"{position.key}: deal {seed} skipped hero turn-one main priority"
        )

    edit = managym.GameStateEdit
    # Batch 1: move both opening hands to the bottom of their libraries.
    obs = env.edit_game_state([edit.clear_hand(HERO), edit.clear_hand(VILLAIN)])

    # Batch 2: reserve hidden-hand copies, move cards into zones, create tokens, set life.
    place_edits: list[managym.GameStateEdit] = []
    if position.villain_hidden_cards is not None:
        for name, count in position.villain_reserve().items():
            for _ in range(count):
                place_edits.append(
                    edit.move_card(VILLAIN, name, to="library_bottom", zone="library")
                )

    placed_specs: dict[int, list[PermanentSetup | TokenSetup]] = {HERO: [], VILLAIN: []}
    attached_specs: list[tuple[int, PermanentSetup]] = []
    for seat, authored in (
        (HERO, position.setup.hero),
        (VILLAIN, position.setup.villain),
    ):
        for name in authored.hand:
            place_edits.append(edit.move_card(seat, name, to="hand", zone="library"))
        for name in authored.graveyard:
            place_edits.append(
                edit.move_card(seat, name, to="graveyard", zone="library")
            )
        for name in authored.exile:
            place_edits.append(edit.move_card(seat, name, to="exile", zone="library"))
        for perm in authored.battlefield:
            if perm.attached_to is not None:
                attached_specs.append((seat, perm))
                continue
            controller = _seat_index(perm.controller, seat)
            place_edits.append(
                edit.move_to_battlefield(
                    seat,
                    perm.name,
                    zone="library",
                    controller=controller if perm.controller is not None else None,
                    ready=perm.ready,
                    tapped=perm.tapped,
                )
            )
            placed_specs[controller].append(perm)
        for token in authored.tokens:
            place_edits.append(
                edit.create_token(
                    token.key, seat, ready=token.ready, tapped=token.tapped
                )
            )
            placed_specs[seat].append(token)
        place_edits.append(edit.set_life(seat, authored.life))

    if place_edits:
        obs = env.edit_game_state(place_edits)

    # Batch 3: apply damage and counters to placed permanents, and attach Auras.
    attr_edits: list[managym.GameStateEdit] = []
    for seat, permanents in (
        (HERO, obs.agent_permanents),
        (VILLAIN, obs.opponent_permanents),
    ):
        for spec, perm in zip(placed_specs[seat], permanents, strict=True):
            if (
                isinstance(spec, PermanentSetup)
                and spec.name != perm.characteristics.name
            ):
                raise PositionError(
                    f"{position.key}: injected battlefield order or name changed"
                )
            if spec.damage:
                attr_edits.append(edit.set_damage(perm.id, spec.damage))
            for kind, count in sorted(spec.counters.items()):
                attr_edits.append(edit.set_counters(perm.id, kind, count))

    attached_by_controller: dict[int, list[PermanentSetup]] = {HERO: [], VILLAIN: []}
    counts_before = {
        HERO: len(obs.agent_permanents),
        VILLAIN: len(obs.opponent_permanents),
    }
    for seat, perm in attached_specs:
        assert perm.attached_to is not None
        host_id = _resolve_attachment_host(position, perm.attached_to, obs)
        controller = _seat_index(perm.controller, seat)
        attr_edits.append(
            edit.move_to_battlefield(
                seat,
                perm.name,
                zone="library",
                controller=controller if perm.controller is not None else None,
                ready=perm.ready,
                tapped=perm.tapped,
                attached_to=host_id,
            )
        )
        attached_by_controller[controller].append(perm)

    if attr_edits:
        obs = env.edit_game_state(attr_edits)

    # Batch 4: apply counters or damage on newly attached Auras, if any.
    aura_attrs: list[managym.GameStateEdit] = []
    for seat, permanents in (
        (HERO, obs.agent_permanents[counts_before[HERO] :]),
        (VILLAIN, obs.opponent_permanents[counts_before[VILLAIN] :]),
    ):
        for spec, perm in zip(attached_by_controller[seat], permanents, strict=True):
            if spec.name != perm.characteristics.name:
                raise PositionError(
                    f"{position.key}: injected Aura order or name changed"
                )
            if spec.damage:
                aura_attrs.append(edit.set_damage(perm.id, spec.damage))
            for kind, count in sorted(spec.counters.items()):
                aura_attrs.append(edit.set_counters(perm.id, kind, count))
    if aura_attrs:
        obs = env.edit_game_state(aura_attrs)

    play = Play(env, obs)
    if len(obs.action_space.actions) == 1:
        play = replace(play, obs=env.step(0)[0])
    play = play_line(play, position, position.prelude)
    if finished(play, position) or play.obs.agent.player_index != HERO:
        raise PositionError(
            f"{position.key}: the prelude must stop at a live hero decision"
        )
    return replace(play, line=())


def finished(play: Play, position: Position) -> bool:
    return play.obs.game_over or play.obs.turn.turn_number > position.win_by


def solved(play: Play, position: Position) -> bool:
    return (
        play.obs.game_over
        and play.obs.turn.turn_number <= position.win_by
        and play.env.winner_index() == HERO
    )


def commit(play: Play, index: int) -> Play:
    """Step the owned environment in place and retain the selected offer."""
    actions = play.obs.action_space.actions
    if index < 0 or index >= len(actions):
        raise PositionError(f"solver chose {index} from {len(actions)} offered actions")
    evidence = action_evidence(play.obs, index, actions[index], subjects(play.obs))
    return Play(
        play.env, play.env.step(index)[0], (*play.line, evidence), play.root_hand
    )


def branch(plays: Sequence[Play], index: int) -> tuple[Play, ...]:
    """Take the same action in a fork of every world."""
    return tuple(commit(play.fork(), index) for play in plays)


def play_line(play: Play, position: Position, line: Line) -> Play:
    """Replay the authored variation as the native chooser of each decision."""
    for step, choice in enumerate(line):
        if finished(play, position):
            ending = (
                "the game ended"
                if play.obs.game_over
                else f"turn {position.win_by} (win_by) passed"
            )
            raise PositionError(
                f"{ending} before step {step} of the line: "
                f"{choice.model_dump_json(exclude_none=True)}"
            )
        play = commit(play, resolve_choice(play.obs, choice))
    return play


# ---------------------------------------------------------------------------
# Hero view

# Fields naming a game entity: object, card, permanent, stack and player ids.
# Renaming one that holds a plain number only merges views, which can make a
# proof harder but never hands the hero hidden information.
ENTITY_FIELDS = frozenset(
    {
        "focus",
        "attached_to",
        "blocking",
        "attacked_permanent",
        "damaged_permanents",
        "combat_damage_to_players",
    }
)


def names_entity(field: str) -> bool:
    return field == "id" or field.endswith(("_id", "_ids")) or field in ENTITY_FIELDS


def canonical_ids(value: object, names: dict[int, int], entity: bool = False) -> object:
    """Rename entity ids by first appearance in a fixed traversal."""
    if isinstance(value, dict):
        return {
            key: canonical_ids(item, names, entity or names_entity(key))
            for key, item in value.items()
        }
    if isinstance(value, (list, tuple)):
        return [canonical_ids(item, names, entity) for item in value]
    if entity and isinstance(value, int) and not isinstance(value, bool):
        return names.setdefault(value, len(names))
    return value


def hero_view_key(obs: managym.Observation, *, events: bool = False) -> str:
    """Identify what the acting hero observes, equal up to renaming entity ids.

    Two states with one key are one hero decision: the canonical viewer state
    and the offered actions agree once ids are renamed by first appearance,
    so a card id that differs only because villain drew or played another
    copy in another world does not reveal which world it is.

    The win proof leaves out `recent_events`: they batch everything since the
    last stop, and trivial-decision skipping drops villain's stop only in a
    world where villain holds nothing castable, so their batching would tell
    the proof villain's hand. Trap, cook and scoring searches include events
    because the policy reads them.
    """
    view = json.loads(obs.toJSON())
    if not events:
        view.pop("recent_events", None)
    # The native viewer JSON omits the decision's focus and mana-ability flags.
    space = obs.action_space
    view["action_space"]["focus"] = space.focus
    for offer, action in zip(
        view["action_space"]["actions"], space.actions, strict=True
    ):
        offer["is_mana_ability"] = action.is_mana_ability
    text = json.dumps(canonical_ids(view, {}), separators=(",", ":"))
    return hashlib.blake2b(text.encode(), digest_size=16).hexdigest()
