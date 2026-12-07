"""Measure position loss before comparing seats across rules engines."""

from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, field
import random
from time import perf_counter

from manabot.eval.forge.decks import ScheduledPair
from manabot.eval.forge.protocol import SeatId
from manabot.eval.forge.seats import EvaluationSeat, NativeChoice, heuristic_seat
from manabot.eval.forge.translate import MAX_SUBDECISIONS, PublicIds
from manabot.infra.confidence import wilson_interval
from managym import Action, ActionSpaceEnum, AgentError, Env, GameSetup, Observation
from managym._managym import _build_external_position

MAX_GAME_SECONDS = 120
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


def _projected_keys(obs: Observation, refs: dict[int, int]) -> list[tuple | None]:
    return [
        _key(action, tuple(refs[i] for i in action.focus))
        if all(i in refs for i in action.focus)
        else None
        for action in obs.action_space.actions
    ]


def _unique_action_join(
    real: list[tuple], projected: list[tuple | None]
) -> dict[int, int]:
    counts = Counter(real)
    incoming = Counter(projected)
    unique = {k: i for i, k in enumerate(real) if counts[k] == 1}
    return {
        i: unique[k]
        for i, k in enumerate(projected)
        if k in unique and incoming[k] == 1
    }


def _join(
    env: Env, live: Observation, rebuilt: Observation, ids: PublicIds
) -> dict[int, int]:
    """Return rebuilt slot -> live slot only for unambiguous semantic offers."""
    left = live.action_space
    right = rebuilt.action_space
    if left.action_space_type != right.action_space_type:
        return {}
    refs = _focus_map(live, rebuilt, ids)
    live_focus = [tuple(a.focus) for a in left.actions]
    rebuilt_focus = [
        tuple(refs[i] for i in a.focus) if all(i in refs for i in a.focus) else None
        for a in right.actions
    ]

    def join(aliases: dict[int, int]) -> dict[int, int]:
        def source_key(action: Action, focus: tuple[int, ...]) -> tuple:
            if focus:
                focus = (aliases.get(focus[0], focus[0]), *focus[1:])
            return _key(action, focus)

        real = [source_key(a, f) for a, f in zip(left.actions, live_focus, strict=True)]
        projected = [
            source_key(a, f) if f is not None else None
            for a, f in zip(right.actions, rebuilt_focus, strict=True)
        ]
        return _unique_action_join(real, projected)

    joined = join({})
    if len(joined) == max(len(left.actions), len(right.actions)):
        return joined
    # The engine may choose a different physical representative of a folded
    # offer after rebuilding. Use only aliases the live engine proved equivalent.
    decision = env.decision()
    aliases = (
        {
            alias.id.entity: live_focus[offer.id][0]
            for offer in decision.offers
            if live_focus[offer.id]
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
    live_only: Counter[str] = field(default_factory=Counter)
    changed_inputs: Counter[str] = field(default_factory=Counter)

    def add(self, other: "Decisions") -> None:
        self.candidate += other.candidate
        self.projected += other.projected
        self.combat_batches += other.combat_batches
        self.live_offers += other.live_offers
        self.rebuilt_offers += other.rebuilt_offers
        self.matched_offers += other.matched_offers
        self.choices_agree += other.choices_agree
        self.live_only.update(other.live_only)
        self.changed_inputs.update(other.changed_inputs)

    def receipt(self) -> dict:
        return {
            **vars(self),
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
        branch, ids = _build_external_position(env, seed=projection_seed)
        rebuilt = branch.decision_observation()
    except AgentError as error:
        counts.live_only[f"{kind}: {error}"] += 1
        return live_slot
    counts.projected += 1
    counts.live_offers += len(obs.action_space.actions)
    counts.rebuilt_offers += len(rebuilt.action_space.actions)
    _measure_input_loss(obs, rebuilt, counts)
    joined = _join(env, obs, rebuilt, ids)
    counts.matched_offers += len(joined)
    rebuilt_slot = choose(branch, rebuilt, sample_seed)
    live_equivalent = joined.get(rebuilt_slot)
    if live_equivalent is None:
        counts.live_only[f"{kind}: no unambiguous live offer"] += 1
        return live_slot
    counts.choices_agree += int(live_equivalent == live_slot)
    return live_equivalent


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
        branch, ids = _build_external_position(env, seed=projection_seed)
        row = branch.decision_observation()
    except AgentError:
        return declarations
    counts.combat_batches += 1
    _measure_input_loss(obs, row, counts)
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
            choose(branch, row, _combat_seed(batch_seed, declarer))
            if len(actions) > 1
            else 0
        )
        offers = _projected_keys(row, refs)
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
    keys = [_key(action, tuple(action.focus)) for action in row.action_space.actions]
    joined = _unique_action_join(keys, plan.offers)
    counts.projected += 1
    counts.live_offers += len(keys)
    counts.rebuilt_offers += len(plan.offers)
    counts.matched_offers += len(joined)
    equivalent = joined.get(plan.slot)
    if equivalent is None:
        counts.live_only[f"{kind}: no unambiguous live offer"] += 1
        return live_slot
    counts.choices_agree += int(equivalent == live_slot)
    return equivalent


@dataclass
class ControlGame:
    deck_id: str
    seed: int
    seat: SeatId
    arm: str
    outcome: str
    decisions: Decisions
    opening: str

    def receipt(self) -> dict:
        return {
            "deck_id": self.deck_id,
            "seed": self.seed,
            "seat": self.seat,
            "arm": self.arm,
            "outcome": self.outcome,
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
) -> ControlGame:
    env = policy.env(seed & U64_MASK)
    obs, _ = env.reset(setup)
    opening = env.state_digest()
    live = policy.open_game()
    rebuilt = policy.open_game()
    opponent = heuristic_seat()
    rng = random.Random(seed & U64_MASK)
    counts = Decisions()
    batch: dict[int, Declaration] = {}
    batch_at = None
    batch_seed = 0
    deadline = perf_counter() + MAX_GAME_SECONDS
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
    )


def play_control(pairs: Sequence[ScheduledPair], policy: EvaluationSeat) -> dict:
    started = perf_counter()
    games: list[ControlGame] = []
    for pair in pairs:
        seed = pair.request.seed
        for seat in (0, 1):
            setup = policy.setup(pair.request, seat, control=True)
            live = _game(policy, setup, seed, seat, pair.deck_id, reconstruct=False)
            rebuilt = _game(policy, setup, seed, seat, pair.deck_id, reconstruct=True)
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
