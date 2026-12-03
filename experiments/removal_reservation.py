"""Does preserving a colored payment make the frozen TLA removal hold worthwhile?

The selector uses MTG-672's optimized extension. Payment probes change only the
tap status of public permanents on a detached position. They never play forward.
Each Etude match plays one four-leg deal against the same sampled checkpoint.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from contextlib import closing
from dataclasses import dataclass
from functools import cache
import gzip
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter, perf_counter_ns, thread_time_ns
from typing import Literal

from etude.eval.match import environment
from etude.eval.query import statsdb
from etude.eval.records import Benchmark, Code, Match, Seating
from etude.eval.result import Result, Row
from etude.jobs import EvalJob, ExperimentState, TrainingJob
from etude.report import Matches, Ranking, Report, Score
import numpy as np
from pydantic import BaseModel, TypeAdapter

from experiments.fdn_vs_fdn_tla import TEACHER_PLAYER
from manabot.env.env import Env
from manabot.eval.agents import resident_policies, scalar_players
from manabot.eval.evaluation import evaluate
from manabot.eval.pairing import admit_pairing, pairing_attempt
from manabot.eval.results import bootstrap_mean_interval
from manabot.eval.tla_trophy_deals import (
    Deal,
    filtered_pool_pairing,
    held_out_deal,
)
from manabot.infra.config import MatchConfig
from manabot.infra.identity import file_sha256
from manabot.recipes.tla_trophy_pools import corpus_input, playable
from manabot.sim.agent import GameChoice
from manabot.sim.heuristic import HEURISTIC_VERSION
import managym
from managym.decision import DecisionFrame
from managym.payment import preview_payment
from managym.recording import GameRecord
from managym.replay import walk

Arm = Literal["immediate", "hold", "reserve"]
ARMS: tuple[Arm, ...] = ("immediate", "hold", "reserve")
FIRST_DEAL = 160
DEALS = 160
ARENA = "removal-reservation"
CAST = managym.ActionEnum.PRIORITY_CAST_SPELL
ACTIVATE = managym.ActionEnum.PRIORITY_ACTIVATE_ABILITY
PASS = managym.ActionEnum.PRIORITY_PASS_PRIORITY
PRIORITY = managym.ActionSpaceEnum.PRIORITY


def selector(arm: Arm) -> managym.Heuristic:
    return managym._managym._heuristic_with_timing(
        64, "v4" if arm == "immediate" else "hold"
    )


def opportunities(obs: managym.Observation) -> dict[int, bool]:
    """Worthy opposing creature removals, and whether plain hold's window is open."""
    return {
        card: opened
        for card, opened, _ in managym._managym._heuristic_removal_opportunities(
            obs, "hold"
        )
    }


def casts(obs: managym.Observation, limit: int | None = None) -> dict[int, int]:
    return {
        action.focus[0]: i
        for i, action in enumerate(obs.action_space.actions[:limit])
        if action.action_type == CAST
        and action.spell_profile == 0
        and action.play_route is None
    }


def rank(
    obs: managym.Observation,
    indices: list[int],
    heuristic: managym.Heuristic,
    *,
    step: Literal["POSTCOMBAT_MAIN_STEP", "BEGINNING_UPKEEP"] | None = None,
) -> int:
    """Rank a subset with the frozen valuation, returning the original offer index."""
    view = json.loads(obs.toJSON())
    offers = view["action_space"]["actions"]
    view["action_space"]["actions"] = [offers[i] for i in indices]
    if step is not None:
        view["turn"]["step"] = step
        view["turn"]["phase"] = (
            "POSTCOMBAT_MAIN" if step == "POSTCOMBAT_MAIN_STEP" else "BEGINNING"
        )
        view["turn"]["active_player_id"] = obs.agent.id
    projected = managym.Observation.from_json(
        json.dumps(view), continuation_json=obs.continuation_json()
    )
    return indices[heuristic.select_action(projected)]


def source_change(
    env: managym.Env,
    sources: Sequence[int],
    *,
    tapped: bool,
    sacrificed: int | None = None,
) -> managym.Observation:
    branch = env.clone_env()
    edits = [
        managym.GameStateEdit.set_tapped(p, tapped) for p in sources if p != sacrificed
    ]
    if sacrificed is not None:
        edits.append(managym.GameStateEdit.move_permanent(sacrificed))
    return branch.edit_game_state(edits)


class Activation(BaseModel):
    tap_source: bool = False
    sacrifice_source: bool = False
    effects: list[dict[str, object] | str] = []


class PrintedCard(BaseModel):
    name: str
    activated_abilities: list[Activation]


@cache
def printed_cards() -> dict[str, PrintedCard]:
    return {
        c.name: c
        for c in TypeAdapter(list[PrintedCard]).validate_json(
            managym.card_definitions_json()
        )
    }


def activation(obs: managym.Observation, action: managym.Action) -> Activation | None:
    if action.action_type != ACTIVATE or action.ability_index is None:
        return None
    source = next((p for p in obs.agent_permanents if p.id == action.focus[0]), None)
    if source is None or source.face_down or source.abilities_lost:
        return None
    printed = printed_cards().get(source.characteristics.name)
    if printed is None or action.ability_index >= len(printed.activated_abilities):
        return None
    return printed.activated_abilities[action.ability_index]


def payment_sources(env: managym.Env, index: int) -> tuple[int, ...] | None:
    frame = DecisionFrame.from_json(env.semantic_decision_frame_json())
    preview = preview_payment(
        env,
        viewer=frame.actor,
        revision=frame.revision,
        fingerprint=frame.fingerprint,
        action_index=index,
    )
    if preview.state != "exact":
        return None
    return tuple(
        p.source.id.entity for p in preview.sources if p.source.kind == "object"
    )


def floated(obs: managym.Observation) -> bool:
    p = obs.agent
    return any(p.mana) or any(p.lesson_mana) or bool(p.pooled_mana_classes)


def threatened(obs: managym.Observation) -> bool:
    """Release for development if visible attackers could deal lethal unblocked."""
    return (
        sum(
            max(0, p.characteristics.power)
            * (1 + int(p.characteristics.keywords.double_strike))
            for p in obs.opponent_permanents
            if p.characteristics.card_types.is_creature
            and not p.characteristics.keywords.defender
            and (
                p.attacking or obs.turn.active_player_id == obs.agent.id or not p.tapped
            )
        )
        >= obs.agent.life
    )


@dataclass(frozen=True)
class Reservation:
    index: int
    card: int | None = None
    refused: tuple[int, ...] = ()


def reserve(
    env: managym.Env,
    obs: managym.Observation,
    hold: managym.Heuristic,
    immediate: managym.Heuristic,
    chosen: int,
) -> Reservation:
    if obs.action_space.action_space_type != PRIORITY or obs.stack_objects:
        return Reservation(chosen)
    actions = obs.action_space.actions[:64]
    if actions[chosen].action_type not in (CAST, ACTIVATE) or floated(obs):
        return Reservation(chosen)
    windows = opportunities(obs)
    selected = actions[chosen]
    if selected.action_type == CAST and windows.get(selected.focus[0]):
        return Reservation(chosen)
    offered = casts(obs, 64)
    pending = [
        offered[c] for c, opened in windows.items() if not opened and c in offered
    ]
    if (
        not pending
        or threatened(obs)
        or (
            obs.turn.active_player_id != obs.agent.id
            and obs.turn.step
            in (managym.StepEnum.ENDING_END, managym.StepEnum.ENDING_CLEANUP)
        )
    ):
        return Reservation(chosen)
    passed = next((i for i, a in enumerate(actions) if a.action_type == PASS), None)
    if passed is None:
        return Reservation(chosen)
    # Rank only the worthy removal copies, keeping the original tie order.
    # Second main lets immediate value a target even at an off-turn priority.
    top = (
        pending[0]
        if len(pending) == 1
        else rank(
            obs, sorted(pending) + [passed], immediate, step="POSTCOMBAT_MAIN_STEP"
        )
    )
    if top == passed:
        return Reservation(chosen)
    card = actions[top].focus[0]
    refused: list[int] = []
    remaining = list(range(len(actions)))
    while actions[chosen].action_type in (CAST, ACTIVATE):
        action = actions[chosen]
        sources = payment_sources(env, chosen)
        if sources is None:
            # Announcement-dependent costs have no fixed production witness yet.
            break
        ability = activation(obs, action)
        if ability and (ability.tap_source or ability.sacrifice_source):
            sources = tuple(dict.fromkeys((*sources, action.focus[0])))
        sacrificed = action.focus[0] if ability and ability.sacrifice_source else None
        if not sources or card in casts(
            source_change(env, sources, tapped=True, sacrificed=sacrificed)
        ):
            break
        # Immediate only accepts a spell at an empty-stack upkeep for face
        # lethal. Leave damage activations with their native target selector.
        if action.action_type == CAST and chosen == rank(
            obs, [chosen, passed], immediate, step="BEGINNING_UPKEEP"
        ):
            break
        if ability and "Damage" in json.dumps(ability.effects):
            break
        refused.append(chosen)
        remaining.remove(chosen)
        chosen = rank(obs, remaining, hold)
    return Reservation(chosen, card, tuple(refused))


@dataclass
class Seat:
    arm: Arm
    timings: list[int]
    cpu: list[int]
    events: list[Row]
    space: None = None

    def admit(self, match: MatchConfig) -> None:
        if match.decklists != "closed":
            raise ValueError("reservation comparison requires closed decklists")

    def open_game(self, seed: int) -> GameChoice:
        heuristic = selector(self.arm)
        immediate = selector("immediate")
        decision = 0
        game = len([e for e in self.events if e["kind"] == "start"])
        self.events.append({"kind": "start", "game": game})

        def choose(env: Env, obs: managym.Observation, rng: int) -> int:
            nonlocal decision
            start_cpu = thread_time_ns()
            start = perf_counter_ns()
            index = heuristic.select_action(obs)
            choice = (
                reserve(env._engine, obs, heuristic, immediate, index)
                if self.arm == "reserve"
                else Reservation(index)
            )
            self.timings.append(perf_counter_ns() - start)
            self.cpu.append(thread_time_ns() - start_cpu)
            if choice.card is not None:
                self.events.append(
                    {
                        "kind": "reserve",
                        "game": game,
                        "decision": decision,
                        "turn": obs.turn.turn_number,
                        "step": int(obs.turn.step),
                        "card": choice.card,
                        "original": index,
                        "original_kind": str(
                            obs.action_space.actions[index].action_type
                        ),
                        "original_source": obs.action_space.actions[index].focus[0],
                        "chosen": choice.index,
                        "refused": json.dumps(choice.refused),
                    }
                )
            decision += 1
            return choice.index

        return choose


def training_jobs() -> list[TrainingJob]:
    return []


def eval_jobs(state: ExperimentState) -> list[EvalJob]:
    from experiments.removal_reservation import play

    opponents = {
        arm: Code(
            name="heuristic",
            source=[Path(__file__)],
            config={
                "version": HEURISTIC_VERSION,
                "max_actions": 64,
                "reservation_arm": arm,
            },
        )
        for arm in ARMS
    }
    seatings = tuple(
        Seating(
            name=f"{arm} pair {i + 1}",
            tags=(arm,),
            players=(TEACHER_PLAYER, opponent),
            config=held_out_deal(i),
            games=1,
        )
        for i in range(FIRST_DEAL, FIRST_DEAL + DEALS)
        for arm, opponent in opponents.items()
    )
    return [
        EvalJob(
            play=play,
            tournament=Benchmark(
                name=ARENA,
                environment=environment(
                    ARENA,
                    files=[Path(__file__)],
                    config={
                        "selector_revision": "fa10a14087731f95c33461eb52d008405a8385ff",
                        "corpus": corpus_input().sha256,
                    },
                ),
                seatings=seatings,
            ),
            inputs=(corpus_input(),),
            workers=1,
            max_attempts=1,
        )
    ]


def play(match: Match[Deal]) -> Result:
    deal = Deal.model_validate(match.config)
    opponent = match.players[1]
    if (
        not isinstance(opponent, Code)
        or (arm := opponent.config["reservation_arm"]) not in ARMS
    ):
        raise ValueError("unknown reservation arm")
    spec = filtered_pool_pairing(
        deal, playable("held_out"), corpus_input().sha256, arena=ARENA
    )
    policies = resident_policies("mlx")
    pairing = admit_pairing(match, spec, read=policies.read)
    checkpoint, _ = scalar_players(match, policies=policies)
    request = pairing.request
    # Keep one common RNG cohort and distinguish the arm in every game receipt.
    registered = request.opponent.model_copy(
        update={
            "player_spec": {
                **request.opponent.player_spec,
                **opponent.config,
                "selector_revision": "fa10a14087731f95c33461eb52d008405a8385ff",
            },
            "source_sha256": file_sha256(Path(__file__)),
        }
    )
    request = request.model_copy(update={"opponent": registered})
    seat = Seat(arm, [], [], [])
    with pairing_attempt(pairing.retained) as (out, _):
        start = perf_counter()
        result = evaluate(
            request, out_dir=out, agents={"candidate": checkpoint, "opponent": seat}
        )
        elapsed = perf_counter() - start
        if result.complete_deals() != (deal.seed,):
            raise ValueError(f"incomplete replayed deal {deal.seed}: {result.error}")
        rows: list[Row] = []
        blobs: list[bytes] = []
        tactical: list[Row] = []
        records = {row.leg: row for row in result.rows}
        digests: dict[int, str] = {}
        for path in sorted({row.trace_path for row in result.rows}):
            for line in (out / path).read_bytes().splitlines():
                record = GameRecord.model_validate_json(line)
                leg = record.context["evaluation"]["leg"]
                if record.sha256 != (records[leg].model_extra or {})["trace_sha256"]:
                    raise ValueError("tactical record differs from the scored game")
                body = gzip.compress(line, mtime=0)
                blobs.append(body)
                digests[leg] = sha256(body).hexdigest()
                refusals = {
                    e["decision"]: e["card"]
                    for e in seat.events
                    if e["game"] == leg
                    and e["kind"] == "reserve"
                    and e["original"] != e["chosen"]
                }
                evaluated = {
                    e["decision"]
                    for e in seat.events
                    if e["game"] == leg and e["kind"] == "reserve"
                }
                tactical.extend(
                    {**event, "seat": 1, "arm": arm, "deal": deal.seed, "leg": leg}
                    for event in audit(
                        record, (leg + 1) % 2, refusals=refusals, evaluated=evaluated
                    )
                )
        for row in result.rows:
            assert row.score_a is not None
            rows.append(
                {
                    "seat": 1,
                    "arm": arm,
                    "deal": deal.seed,
                    "leg": row.leg,
                    "checkpoint_seed": str((row.model_extra or {})["player_a_seed"]),
                    "score": 1 - row.score_a,
                    "blob": digests[row.leg],
                    "replay": (row.model_extra or {})["trace_sha256"],
                }
            )
        latency_us, counts = np.unique(
            np.array(seat.timings) // 1000, return_counts=True
        )
        return Result(
            execution={"device": "mlx", "precision": "float32"},
            tables={
                "latency": [
                    {"seat": 1, "arm": arm, "us": int(t), "calls": int(n)}
                    for t, n in zip(latency_us, counts, strict=True)
                ],
                "games": rows,
                "tactics": tactical,
                "decisions": [
                    {**e, "seat": 1, "arm": arm, "deal": deal.seed} for e in seat.events
                ],
                "cost": [
                    {
                        "arm": arm,
                        "deal": deal.seed,
                        "seat": 1,
                        "arena_seconds": elapsed,
                        "selector_calls": len(seat.timings),
                        "selector_ns": sum(seat.timings),
                        "p99_ns": int(np.percentile(seat.timings, 99)),
                        "max_cpu_ns": max(seat.cpu),
                    }
                ],
            },
            blobs=blobs,
        )


def report() -> Report:
    return Report(
        score=Score(table="games", value="score", reference=0.5),
        evals=(
            Ranking(
                title="Heuristic game score by removal policy",
                by="arm",
                matches=Matches(tournament=ARENA),
            ),
        ),
    )


@dataclass
class HeldCopy:
    started: int
    turn: int
    payments: list[tuple[int, tuple[int, ...]]]


def audit(
    record: GameRecord,
    seat: int,
    *,
    refusals: Mapping[int, int] | None = None,
    evaluated: set[int] | None = None,
) -> list[Row]:
    """Replay actual cost choices and test a missed cast by restoring its sources."""
    replay = walk(record, capture_choices=True)
    for _ in replay.run():
        pass
    if replay.stop is None or replay.stop.status != "complete":
        raise ValueError(f"replay failed: {replay.stop}")
    game = replay.game
    env = managym.Env(
        seed=game.seed,
        skip_trivial=False,
        decision_memory=game.decision_memory,
        decision_memory_include_own=game.decision_memory_include_own,
    )
    obs, _ = env.reset(game.setup())
    choices = replay.choices()
    ordinal = 0
    prefix = sha256()
    own_decisions = 0
    reserved: set[int] = set()
    held: dict[int, HeldCopy] = {}
    events: list[Row] = []
    immediate = selector("immediate")
    hold = selector("hold")
    # Between announcing a spend and the next priority, keep only newly
    # tapped permanents that belong to its quoted production witness.
    spend = -1
    quoted: tuple[int, ...] = ()
    source_names: dict[int, str] = {}
    tapped: set[int] = set()
    for boundary in range(30000):
        actions = obs.action_space.actions
        actor = obs.agent.player_index
        choice = 0
        if len(actions) != 1:
            if ordinal >= len(choices) or choices[ordinal][0] != actor:
                raise ValueError("expanded replay disagrees with the recorded actor")
            choice = choices[ordinal][1]
            ordinal += 1
        active = obs.turn.active_player_id
        turn = obs.turn.turn_number
        if obs.action_space.action_space_type == PRIORITY:
            if spend >= 0:
                for copy in held.values():
                    if actual := tapped.intersection(quoted):
                        copy.payments.append((spend, tuple(sorted(actual))))
                if quoted:
                    events.append(
                        {
                            "kind": "payment",
                            "at": spend,
                            "planned": json.dumps(quoted),
                            "actual": json.dumps(sorted(tapped)),
                            "source_names": json.dumps(
                                [
                                    source_names[p]
                                    for p in sorted(tapped)
                                    if p in source_names
                                ]
                            ),
                        }
                    )
            spend, quoted, tapped = -1, (), set()
        if (
            len(actions) > 1
            and actor == seat
            and refusals is not None
            and (card := refusals.get(own_decisions)) is not None
        ):
            reserved.add(card)
            events.append(
                {
                    "kind": "refused_spend",
                    "at": boundary,
                    "card": card,
                    "decision": own_decisions,
                    "prefix": prefix.hexdigest(),
                    "turn": turn,
                    "step": int(obs.turn.step),
                }
            )
        if actor == seat and obs.action_space.action_space_type == PRIORITY:
            hand = {
                c.id: c.characteristics.name
                for c in obs.agent_cards
                if c.zone == managym.ZoneEnum.HAND
            }
            held = {
                c: h
                for c, h in held.items()
                if c in hand and not (turn > h.turn and active == obs.agent.id)
            }
            windows = opportunities(obs)
            if not obs.stack_objects:
                for c in held.keys() - windows.keys():
                    events.append({"kind": "target_expired", "at": boundary, "card": c})
                    del held[c]
            offered = casts(obs)
            act = actions[choice]
            base = immediate.select_action(obs)
            plain = hold.select_action(obs)
            preferred = actions[base]
            if preferred.action_type == CAST:
                c = preferred.focus[0]
                if (
                    c in offered
                    and windows.get(c) is False
                    and (act.action_type != CAST or act.focus[0] != c)
                    and plain != base
                    and not floated(obs)
                    and c not in held
                ):
                    held[c] = HeldCopy(boundary, turn, [])
                    events.append(
                        {
                            "kind": "deliberate_hold",
                            "turn": turn,
                            "step": int(obs.turn.step),
                            "immediate": base,
                            "hold": plain,
                            "at": boundary,
                            "card": c,
                            "name": hand[c],
                        }
                    )
            for c, opened in windows.items():
                if not opened:
                    continue
                if act.action_type == CAST and act.focus[0] == c:
                    events.append(
                        {
                            "kind": "cast",
                            "at": boundary,
                            "card": c,
                            "name": hand[c],
                            "turn": turn,
                            "step": int(obs.turn.step),
                        }
                    )
                if c not in held or c in offered:
                    continue
                still_tapped = {p.id for p in obs.agent_permanents if p.tapped}
                for paid_at, sources in held[c].payments:
                    restore = sorted(still_tapped.intersection(sources))
                    if not restore:
                        continue
                    repaired = source_change(env, restore, tapped=False)
                    if c in casts(repaired) and opportunities(repaired).get(c):
                        events.append(
                            {
                                "kind": "confirmed_miss",
                                "at": boundary,
                                "card": c,
                                "name": hand[c],
                                "held_at": held[c].started,
                                "spent_at": paid_at,
                                "sources": json.dumps(restore),
                                "turn": turn,
                                "step": int(obs.turn.step),
                            }
                        )
                        del held[c]
                        break
            if act.action_type in (CAST, ACTIVATE) and (
                held or evaluated and len(actions) > 1 and own_decisions in evaluated
            ):
                spend = boundary
                quoted = payment_sources(env, choice) or ()
                source_names = {
                    p.id: p.characteristics.name for p in obs.agent_permanents
                }
                events.append(
                    {
                        "kind": "spend",
                        "prefix": prefix.hexdigest(),
                        "decision": own_decisions,
                        "name": hand.get(
                            act.focus[0],
                            next(
                                (
                                    p.characteristics.name
                                    for p in obs.agent_permanents
                                    if p.id == act.focus[0]
                                ),
                                "",
                            ),
                        ),
                        "at": boundary,
                        "offer": choice,
                        "type": str(act.action_type),
                        "object": act.focus[0],
                        "turn": turn,
                        "step": int(obs.turn.step),
                    }
                )
        if reserved and actor == seat and actions[choice].action_type == CAST:
            reserved.discard(actions[choice].focus[0])
        if reserved:
            own_view = obs if actor == seat else env.observation_for_player(seat)
            own_hand = {
                c.id for c in own_view.agent_cards if c.zone == managym.ZoneEnum.HAND
            }
            ready_lands = sum(
                not p.tapped and p.characteristics.card_types.is_land
                for p in own_view.agent_permanents
            )
        if len(actions) != 1:
            prefix.update(bytes([actor]) + choice.to_bytes(4, "little"))
            own_decisions += int(actor == seat)
        old = (
            {p.id for p in obs.agent_permanents if not p.tapped}
            if quoted and actor == seat
            else set()
        )
        obs, _, done, truncated, _ = env.step(choice)
        if old or any(copy.payments for copy in held.values()):
            own = (
                obs.agent_permanents
                if obs.agent.player_index == seat
                else obs.opponent_permanents
            )
            down = {p.id for p in own if p.tapped}
            tapped.update(down.intersection(old))
            for copy in held.values():
                copy.payments = [
                    (at, surviving)
                    for at, sources in copy.payments
                    if (surviving := tuple(p for p in sources if p in down))
                ]
        if reserved:
            next_own_turn = (
                obs.turn.turn_number != turn
                and obs.turn.active_player_id == own_view.agent.id
            )
            for card in list(reserved):
                if done or next_own_turn or card not in own_hand:
                    events.append(
                        {
                            "kind": "unused_reservation",
                            "at": boundary,
                            "card": card,
                            "in_hand": card in own_hand,
                            "ready_lands": ready_lands,
                            "reason": "game_end"
                            if done
                            else "untap"
                            if next_own_turn
                            else "left_hand",
                        }
                    )
                    reserved.remove(card)
        if done or truncated:
            break
    if not done or ordinal != len(choices) or env.winner_index() != replay.stop.winner:
        raise ValueError("expanded payment replay did not reach the verified winner")
    return events


def paired_outcomes(store: Path) -> dict[str, object]:
    """Refuse partial coverage or unmatched checkpoint RNG before estimating deltas."""
    with closing(statsdb("removal_reservation", store)) as db:
        rows = db.execute("""
            SELECT arm, deal, leg, checkpoint_seed, score
            FROM games JOIN matches USING (run, match)
            WHERE newest = 1 ORDER BY arm, deal, leg
        """).fetchall()
    coordinates = [
        (held_out_deal(i).seed, leg)
        for i in range(FIRST_DEAL, FIRST_DEAL + DEALS)
        for leg in range(4)
    ]
    scores = {}
    paired_seeds = None
    for arm in ARMS:
        games = [r for r in rows if r[0] == arm]
        if [(r[1], r[2]) for r in games] != coordinates:
            raise ValueError(f"incomplete or duplicated confirmation deals for {arm}")
        seeds = [int(r[3]) for r in games]
        if paired_seeds is not None and seeds != paired_seeds:
            raise ValueError("checkpoint seeds differ across arms")
        paired_seeds = seeds
        scores[arm] = np.array([r[4] for r in games]).reshape(DEALS, 4)
    indices = np.random.default_rng(529).integers(DEALS, size=(10000, DEALS))
    return {
        "outcomes": {
            arm: {
                "wins": int((x == 1).sum()),
                "losses": int((x == 0).sum()),
                "draws": int((x == 0.5).sum()),
                "score": bootstrap_mean_interval(x.mean(axis=1), indices).model_dump(),
            }
            for arm, x in scores.items()
        },
        "paired": {
            f"{a} minus {b}": bootstrap_mean_interval(
                (scores[a] - scores[b]).mean(axis=1), indices
            ).model_dump()
            for a, b in (
                ("reserve", "hold"),
                ("reserve", "immediate"),
                ("hold", "immediate"),
            )
        },
    }
