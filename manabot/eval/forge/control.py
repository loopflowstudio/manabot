"""Measure position loss before comparing seats across rules engines."""

from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, field
from functools import partial
import random
from time import perf_counter

from manabot.eval.forge.decks import ScheduledPair
from manabot.eval.forge.protocol import DEFAULT_GAME_SECONDS, SeatId
from manabot.eval.forge.seats import (
    EvaluationSeat,
    NativeChoice,
    TimedChoice,
    heuristic_seat,
    summarize_search,
)
from manabot.eval.forge.translate import MAX_SUBDECISIONS, PublicIds, match_offers
from manabot.infra.confidence import wilson_interval
from managym import (
    Action,
    ActionSpaceEnum,
    AgentError,
    Env,
    GameSetup,
    Observation,
    StackObjectKindEnum,
)
from managym._managym import _build_external_position

U64_MASK = 2**64 - 1
COMBAT = (ActionSpaceEnum.DECLARE_ATTACKER, ActionSpaceEnum.DECLARE_BLOCKER)


def _focus_map(
    live: Observation, rebuilt: Observation, ids: PublicIds
) -> dict[int, int]:
    # Projection keys are original card-object IDs, even for permanents.
    permanent_ids = {
        p.object_id: p.id for p in (*live.agent_permanents, *live.opponent_permanents)
    }
    return {
        **{new: old for old, new in ids["card"].items()},
        **{
            new: permanent_ids[old]
            for old, new in ids["permanent"].items()
            if old in permanent_ids
        },
        **{new: old for old, new in ids["stack"].items()},
        rebuilt.agent.id: live.agent.id,
        rebuilt.opponent.id: live.opponent.id,
    }


def _key(action: Action, focus: tuple[int, ...]) -> tuple:
    # Slot, display text and frame offsets are local to the observation.
    return (
        int(action.action_type),
        focus,
        action.declared,
        action.mode_index,
        action.name_definition,
        action.name_index,
        action.name_group,
        action.name_group_artifact_only,
        action.ability_index,
        action.pays_directly,
        action.is_mana_ability,
        action.spell_profile,
        action.route_mana_value,
        action.quota_type,
        action.play_route,
        action.announces_x,
        action.division_amount,
    )


def _offer_keys(
    actions: Sequence[Action],
    refs: dict[int, int] | None = None,
    aliases: dict[int, int] | None = None,
) -> list[tuple | None]:
    keys = []
    for action in actions:
        focus = tuple(action.focus)
        if refs is not None:
            if any(i not in refs for i in focus):
                keys.append(None)
                continue
            focus = tuple(refs[i] for i in focus)
        if aliases and focus:
            focus = (aliases.get(focus[0], focus[0]), *focus[1:])
        keys.append(_key(action, focus))
    return keys


def _join(
    env: Env, live: Observation, rebuilt: Observation, ids: PublicIds
) -> dict[int, int]:
    """Return rebuilt slot -> live slot only for unambiguous semantic offers."""
    left = live.action_space
    right = rebuilt.action_space
    if left.action_space_type != right.action_space_type:
        return {}
    live_actions = left.actions
    rebuilt_actions = right.actions
    refs = _focus_map(live, rebuilt, ids)

    def join(aliases: dict[int, int] | None = None) -> dict[int, int]:
        return match_offers(
            enumerate(_offer_keys(rebuilt_actions, refs, aliases)),
            enumerate(_offer_keys(live_actions, aliases=aliases)),
        )

    joined = join()
    if len(joined) == max(len(live_actions), len(rebuilt_actions)):
        return joined
    # The engine may choose a different physical representative of a folded
    # offer after rebuilding. Use only aliases the live engine proved equivalent.
    decision = env.decision()
    aliases = (
        {
            alias.id.entity: focus[0]
            for offer in decision.offers
            if (focus := live_actions[offer.id].focus)
            for alias in offer.aliases
            if alias.kind == "object"
        }
        if decision is not None
        else {}
    )
    return join(aliases) if aliases else joined


@dataclass
class Decisions:
    candidate: int = 0
    projected: int = 0
    combat_batches: int = 0
    live_offers: int = 0
    rebuilt_offers: int = 0
    matched_offers: int = 0
    choices_agree: int = 0
    stack_abilities_matched: int = 0
    stack_abilities_mismatched: int = 0
    stack_abilities_opaque: int = 0
    live_only: Counter[str] = field(default_factory=Counter)
    changed_inputs: Counter[str] = field(default_factory=Counter)

    @property
    def stack_abilities_resolved(self) -> int:
        return self.stack_abilities_matched + self.stack_abilities_mismatched

    def compare(
        self,
        live: Observation,
        live_slot: int,
        rebuilt_slot: int,
        rebuilt_offers: int,
        joined: dict[int, int],
    ) -> int:
        """Count a projected decision and return the slot to play in the live game."""
        self.projected += 1
        self.live_offers += len(live.action_space.actions)
        self.rebuilt_offers += rebuilt_offers
        self.matched_offers += len(joined)
        equivalent = joined.get(rebuilt_slot)
        if equivalent is None:
            kind = str(live.action_space.action_space_type).rsplit(".", 1)[-1]
            self.live_only[f"{kind}: no unambiguous live offer"] += 1
            return live_slot
        self.choices_agree += int(equivalent == live_slot)
        return equivalent

    def add(self, other: "Decisions") -> None:
        self.candidate += other.candidate
        self.projected += other.projected
        self.combat_batches += other.combat_batches
        self.live_offers += other.live_offers
        self.rebuilt_offers += other.rebuilt_offers
        self.matched_offers += other.matched_offers
        self.choices_agree += other.choices_agree
        self.stack_abilities_matched += other.stack_abilities_matched
        self.stack_abilities_mismatched += other.stack_abilities_mismatched
        self.stack_abilities_opaque += other.stack_abilities_opaque
        self.live_only.update(other.live_only)
        self.changed_inputs.update(other.changed_inputs)

    def receipt(self) -> dict:
        return {
            **vars(self),
            "stack_abilities_resolved": self.stack_abilities_resolved,
            "live_only": dict(self.live_only),
            "changed_inputs": dict(self.changed_inputs),
        }


def _reconstructed_choice(
    env: Env,
    obs: Observation,
    live_slot: int,
    choose: NativeChoice,
    projection_seed: int,
    sample_seed: int,
    counts: Decisions,
) -> int:
    kind = str(obs.action_space.action_space_type).rsplit(".", 1)[-1]
    counts.candidate += 1
    try:
        branch, ids, loss = _build_external_position(env, seed=projection_seed)
        rebuilt = branch.decision_observation()
    except AgentError as error:
        counts.live_only[f"{kind}: {error}"] += 1
        return live_slot
    _measure_input_loss(obs, rebuilt, counts)
    _measure_stack_ability_agreement(obs, rebuilt, ids, loss.opaque_stack_ids, counts)
    joined = _join(env, obs, rebuilt, ids)
    rebuilt_slot = choose(branch, rebuilt, sample_seed, loss=loss)
    return counts.compare(
        obs, live_slot, rebuilt_slot, len(rebuilt.action_space.actions), joined
    )


def _measure_stack_ability_agreement(
    live: Observation,
    rebuilt: Observation,
    ids: PublicIds,
    opaque_ids: Sequence[int],
    counts: Decisions,
) -> None:
    opaque = set(opaque_ids)
    counterparts = {item.stack_object_id: item for item in rebuilt.stack_objects}
    for item in live.stack_objects:
        if item.kind == StackObjectKindEnum.SPELL:
            continue
        stack_id = item.stack_object_id
        if stack_id in opaque:
            counts.stack_abilities_opaque += 1
            continue
        other = counterparts.get(ids["stack"].get(stack_id, -1))
        if (
            other is not None
            and other.kind == item.kind
            and other.source_card_registry_key == item.source_card_registry_key
            and other.ability_index is not None
            and other.ability_index == item.ability_index
        ):
            counts.stack_abilities_matched += 1
        else:
            counts.stack_abilities_mismatched += 1


def _measure_input_loss(
    obs: Observation, rebuilt: Observation, counts: Decisions
) -> None:
    for name, differs in (
        ("recent_events", bool(obs.recent_events)),
        (
            "decision_memory",
            obs.decision_memory_json() != rebuilt.decision_memory_json(),
        ),
        ("continuation", bool(obs.continuation) != bool(rebuilt.continuation)),
    ):
        if differs:
            counts.changed_inputs[name] += 1


@dataclass(frozen=True)
class Declaration:
    offers: list[tuple | None]
    slot: int


def _combat_seed(batch_seed: int, declarer: int) -> int:
    # Use common randomness for the same creature even when the queue reorders.
    return random.Random(f"{batch_seed}:{declarer}").getrandbits(64)


def _declare(
    env: Env,
    obs: Observation,
    choose: NativeChoice,
    projection_seed: int,
    batch_seed: int,
    counts: Decisions,
) -> dict[int, Declaration]:
    kind = obs.action_space.action_space_type
    declarations: dict[int, Declaration] = {}
    try:
        branch, ids, loss = _build_external_position(env, seed=projection_seed)
        row = branch.decision_observation()
    except AgentError:
        return declarations
    counts.combat_batches += 1
    _measure_input_loss(obs, row, counts)
    _measure_stack_ability_agreement(obs, row, ids, loss.opaque_stack_ids, counts)
    refs = _focus_map(obs, row, ids)
    for _ in range(MAX_SUBDECISIONS):
        if row.game_over or row.action_space.action_space_type != kind:
            break
        if row.agent.player_index != obs.agent.player_index:
            break
        actions = row.action_space.actions
        declarer = refs.get(actions[0].focus[0])
        if declarer is None or declarer in declarations:
            break
        slot = (
            choose(branch, row, _combat_seed(batch_seed, declarer), loss=loss)
            if len(actions) > 1
            else 0
        )
        offers = _offer_keys(actions, refs)
        declarations[declarer] = Declaration(offers, slot)
        try:
            row, *_ = branch.step(slot)
        except AgentError:
            break
    return declarations


def _combat_choice(
    row: Observation, live_slot: int, plan: Declaration | None, counts: Decisions
) -> int:
    counts.candidate += 1
    kind = str(row.action_space.action_space_type).rsplit(".", 1)[-1]
    if plan is None:
        counts.live_only[f"{kind}: declarer missing from reconstructed batch"] += 1
        return live_slot
    keys = _offer_keys(row.action_space.actions)
    joined = match_offers(enumerate(plan.offers), enumerate(keys))
    return counts.compare(row, live_slot, plan.slot, len(plan.offers), joined)


@dataclass
class ControlGame:
    deck_id: str
    seed: int
    seat: SeatId
    arm: str
    outcome: str
    decisions: Decisions
    opening: str
    search: list[TimedChoice]

    def receipt(self) -> dict:
        return {
            "deck_id": self.deck_id,
            "seed": self.seed,
            "seat": self.seat,
            "arm": self.arm,
            "outcome": self.outcome,
            "opening": self.opening,
            "decisions": self.decisions.receipt(),
        }


def _game(
    policy: EvaluationSeat,
    setup: GameSetup,
    seed: int,
    seat: SeatId,
    deck_id: str,
    *,
    reconstruct: bool,
    game_seconds: int,
) -> ControlGame:
    env = policy.env(seed & U64_MASK)
    obs, _ = env.reset(setup)
    opening = env.state_digest()
    search: list[TimedChoice] = []
    deadline = perf_counter() + game_seconds
    live = partial(
        policy.open_game(rows=None if reconstruct else search), deadline=deadline
    )
    rebuilt = partial(policy.open_game(rows=search), deadline=deadline)
    opponent = heuristic_seat()
    rng = random.Random(seed & U64_MASK)
    counts = Decisions()
    batch: dict[int, Declaration] = {}
    batch_at = None
    batch_seed = 0
    while not obs.game_over and perf_counter() < deadline:
        if obs.agent.player_index == seat:
            sample_seed = rng.getrandbits(64)
            projection_seed = rng.getrandbits(64)
            kind = obs.action_space.action_space_type
            if kind in COMBAT:
                declarer = obs.action_space.actions[0].focus[0]
                at = (obs.turn.turn_number, kind)
                if batch_at != at:
                    batch_at = at
                    batch_seed = sample_seed
                    if reconstruct:
                        batch = _declare(
                            env, obs, rebuilt, projection_seed, batch_seed, counts
                        )
                slot = live(env, obs, _combat_seed(batch_seed, declarer))
                if reconstruct:
                    slot = _combat_choice(obs, slot, batch.get(declarer), counts)
            else:
                batch_at = None
                slot = live(env, obs, sample_seed)
                if reconstruct:
                    slot = _reconstructed_choice(
                        env, obs, slot, rebuilt, projection_seed, sample_seed, counts
                    )
        else:
            batch_at = None
            slot = opponent(env, obs)
        obs, *_ = env.step(slot)
    winner = env.winner_index()
    outcome = (
        "timeout_draw"
        if not obs.game_over
        else "draw"
        if winner is None
        else "win"
        if winner == seat
        else "loss"
    )
    return ControlGame(
        deck_id,
        seed,
        seat,
        "rebuilt" if reconstruct else "live",
        outcome,
        counts,
        opening,
        search,
    )


def play_control(
    pairs: Sequence[ScheduledPair],
    policy: EvaluationSeat,
    *,
    game_seconds: int = DEFAULT_GAME_SECONDS,
) -> dict:
    started = perf_counter()
    games: list[ControlGame] = []
    for pair in pairs:
        for request in pair.games(game_timeout_seconds=game_seconds):
            seed, seat = request.seed, request.seat
            setup = policy.setup(request, control=True)
            live = _game(
                policy,
                setup,
                seed,
                seat,
                pair.deck_id,
                reconstruct=False,
                game_seconds=request.game_timeout_seconds,
            )
            rebuilt = _game(
                policy,
                setup,
                seed,
                seat,
                pair.deck_id,
                reconstruct=True,
                game_seconds=request.game_timeout_seconds,
            )
            if live.opening != rebuilt.opening:
                raise RuntimeError(
                    f"control opening did not reproduce for {seed=} {seat=}"
                )
            games.extend((live, rebuilt))

    def rate(count: int, total: int) -> float | None:
        return count / total if total else None

    arms = {}
    counts = Decisions()
    for arm in ("live", "rebuilt"):
        outcomes = Counter(g.outcome for g in games if g.arm == arm)
        points = outcomes["win"] + outcomes["draw"] / 2
        terminal = sum(outcomes.values()) - outcomes["timeout_draw"]
        arms[arm] = {
            "games": {k: outcomes[k] for k in ("win", "loss", "draw", "timeout_draw")},
            "win_rate": points / terminal if terminal else None,
            "wilson_95_ci": wilson_interval(points, terminal) if terminal else None,
        }
        if policy.search is not None:
            arms[arm]["search"] = summarize_search(
                [row for game in games if game.arm == arm for row in game.search]
            )
    for game in games:
        counts.add(game.decisions)

    # Take the difference only on identical seat/deal legs that both finished.
    scores = {"win": 1.0, "draw": 0.5, "loss": 0.0}
    deltas = [
        scores[branch.outcome] - scores[live.outcome]
        for live, branch in zip(games[::2], games[1::2], strict=True)
        if live.outcome in scores and branch.outcome in scores
    ]
    return {
        "pairs": len(pairs),
        **arms,
        "matched_terminal_deals": len(deltas),
        "rebuilt_minus_live_win_rate": sum(deltas) / len(deltas) if deltas else None,
        "action_agreement": rate(counts.choices_agree, counts.projected),
        "rebuilt_stack_ability_agreement": rate(
            counts.stack_abilities_matched, counts.stack_abilities_resolved
        ),
        "legal_set_agreement": {
            "live_in_rebuilt": rate(counts.matched_offers, counts.live_offers),
            "rebuilt_in_live": rate(counts.matched_offers, counts.rebuilt_offers),
        },
        "decisions": counts.receipt(),
        "games_per_minute": 60
        * sum(g.outcome in scores for g in games)
        / (perf_counter() - started),
        "legs": [game.receipt() for game in games],
    }
