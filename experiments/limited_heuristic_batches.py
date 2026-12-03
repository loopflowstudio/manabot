"""Paired Limited evaluation of local choices, combat planning and mana sequencing.

Each experimental rule overrides one decision of its own native-v4 player.
The two planners use a viewer-bound hypothesized branch. Their scores and
search limits are independent. Etude schedules one four-leg deck pair per match.
"""

from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass
from functools import cache
from hashlib import sha256
import json
import os
from pathlib import Path
import random
import re
from time import perf_counter_ns
from typing import Literal

from etude.checkpoints import CheckpointRecord
from etude.eval.records import (
    Benchmark,
    CheckpointPlayer,
    Code,
    Environment,
    Match,
    Seating,
    checkpoint_player,
)
from etude.eval.result import Result, Row
from etude.jobs import EvalJob, ExperimentState, TrainingJob
from etude.records import ArtifactRef
from etude.report import Matches, Ranking, Report, Score
import numpy as np

from experiments.fdn_vs_fdn_tla import Population, corpus_input, corpus_path
from manabot.env.match import Match as GameMatch
from manabot.env.observation import ObservationSpace, encode_policy_batch
from manabot.eval.agents import (
    checked_logits,
    checkpoint_sampler,
    prepare_batch,
    resident_policies,
)
from manabot.eval.tla_trophy_deals import Deal, pool_pairing, trophy_heuristic
from manabot.infra.identity import StrictModel
from manabot.pools import Pool
from manabot.recipes.tla_trophy_pools import read_playable_pools
from manabot.sim.heuristic import HEURISTIC_VERSION, heuristic_source_paths
import managym
from managym.decision import DecisionFrame
from managym.payment import preview_payment

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "experiments/limited_heuristic_batches.py"
CHECKPOINT_FILE = "out/policies/00000400-raw.safetensors"
CHECKPOINT = CheckpointRecord(
    experiment="l4_depth_stabilizers",
    run="w512l12-qk@40902",
    ordinal=3,
    at={"updates": 400},
    file=CHECKPOINT_FILE,
    artifact=ArtifactRef(
        uri=f"r2://manabot/jobs/l4_depth_stabilizers/w512l12-qk@40902/{CHECKPOINT_FILE}",
        sha256="8255181888e8613200d9dc9beb24c46c92d229060073056038eeee3dfe221ccf",
        size_bytes=228506002,
    ),
)
SEEDS: dict[Population, int] = {"tla": 67301, "fdn": 67302}
type Arm = Literal["native-v4", "local", "attack", "spend"]
ARMS: tuple[Arm, ...] = ("local", "attack", "spend")
CAST = managym.ActionEnum.PRIORITY_CAST_SPELL
ACTIVATE = managym.ActionEnum.PRIORITY_ACTIVATE_ABILITY
LAND = managym.ActionEnum.PRIORITY_PLAY_LAND
PASS = managym.ActionEnum.PRIORITY_PASS_PRIORITY
PRIORITY = managym.ActionSpaceEnum.PRIORITY
FIRST = managym.StepEnum.PRECOMBAT_MAIN_STEP
SECOND = managym.StepEnum.POSTCOMBAT_MAIN_STEP
CAP = 64


@dataclass(frozen=True)
class Choice:
    index: int
    reason: str = ""
    line: tuple[int, ...] = ()
    next_curve: int | None = None
    spend_first: int | None = None
    best_visible_curve: int | None = None
    curve_first: int | None = None


def hand(obs: managym.Observation) -> list[managym.Card]:
    return [c for c in obs.agent_cards if c.zone == managym.ZoneEnum.HAND]


def creatures(permanents: Sequence[managym.Permanent]) -> list[managym.Permanent]:
    return [p for p in permanents if p.characteristics.card_types.is_creature]


def land_colors(face: managym.ObservationCharacteristics) -> str:
    """Printed tap-for-mana clauses on lands, including intrinsic basic types."""
    colors = set()
    for clause in face.text_box.splitlines():
        if "{T}" in clause and "add " in clause.lower():
            output = clause.lower().split("add ", 1)[1].upper()
            colors.update(re.findall(r"\{([WUBRGC])\}", output))
            if "ANY COLOR" in output:
                colors.update("WUBRG")
    return "".join(sorted(colors))


def payable(face: managym.ObservationCharacteristics, sources: list[str]) -> bool:
    cost = face.mana_cost
    if cost.mana_value > len(sources):
        return False
    fixed = [color for color, n in zip("WUBRGC", cost.cost) for _ in range(n)]
    pips = fixed + ["WUBRGC"[a] + "WUBRGC"[b] for a, b in cost.hybrid]

    # Match colored pips to distinct sources. A dual land can supply one pip.
    assigned: dict[int, int] = {}

    def assign(i: int, visited: set[int]) -> bool:
        for j, supply in enumerate(sources):
            if j in visited or not any(color in supply for color in pips[i]):
                continue
            visited.add(j)
            if j not in assigned or assign(assigned[j], visited):
                assigned[j] = i
                return True
        return False

    return all(assign(i, set()) for i in range(len(pips)))


def land_followups(
    root: managym.Env, index: int, viewer: int
) -> set[tuple[int, tuple[int, ...], int | None]] | None:
    """Known casts and nonmana activations after the land and its entry triggers."""
    branch = root.clone_env()
    initial = branch.decision_observation()
    obs = branch.step(index)[0]
    for _ in range(16):
        if (
            obs.turn.turn_number != initial.turn.turn_number
            or obs.turn.step != initial.turn.step
        ):
            return set()
        view = branch.observation_for_player(viewer)
        if library_counts(view) != library_counts(initial):
            return None
        if (
            obs.agent.player_index == viewer
            and not obs.stack_objects
            and obs.action_space.action_space_type == PRIORITY
        ):
            return {
                (int(a.action_type), tuple(a.focus), a.ability_index)
                for a in obs.action_space.actions[:CAP]
                if a.action_type in (CAST, ACTIVATE) and not a.is_mana_ability
            }
        passed = offered(obs, PASS)
        if passed is None:
            return None
        obs = branch.step(passed)[0]
    return None


def local_choice(
    env: managym.Env, obs: managym.Observation, base: int, wide: bool
) -> Choice:
    actions = obs.action_space.actions[:CAP]
    if any(
        f.kind == 15
        and f.decision == 1
        and f.mode == 0
        and f.controller == obs.agent.player_index
        for f in obs.continuation
    ):
        cards = [c.characteristics for c in hand(obs)]
        sources = [land_colors(c) for c in cards if c.card_types.is_land]
        cheap = [
            c for c in cards if not c.card_types.is_land and c.mana_cost.mana_value <= 3
        ]
        if (
            2 <= len(sources) <= 5
            and cheap
            and not any(
                payable(c, sources + [""] * max(0, 3 - len(sources))) for c in cheap
            )
        ):
            return Choice(
                next(i for i, a in enumerate(actions) if a.mode_index == 1),
                "opening colors",
            )
    if (
        obs.action_space.action_space_type != PRIORITY
        or not obs.agent.is_active
        or obs.stack_objects
    ):
        return Choice(base)
    cards_by_id = {c.id: c.characteristics for c in hand(obs)}
    if actions[base].action_type == LAND:
        lands = [
            (i, cards_by_id[a.focus[0]])
            for i, a in enumerate(actions)
            if a.action_type == LAND and a.focus[0] in cards_by_id
        ]
        tapped = [
            (i, c)
            for i, c in lands
            if "enters tapped" in c.text_box.lower()
            and "unless" not in c.text_box.lower()
        ]
        untapped = [(i, c) for i, c in lands if "tapped" not in c.text_box.lower()]
        if tapped and untapped:
            if wide:
                root = public_branch(env, obs.agent.player_index)
                if root is not None:
                    # Preserve the native choice within equal land types. Compare
                    # one of each so the local rule stays a two-land decision.
                    ti = next((i for i, _ in tapped if i == base), tapped[0][0])
                    ui = next((i for i, _ in untapped if i == base), untapped[0][0])
                    delayed = land_followups(root, ti, obs.agent.player_index)
                    immediate = land_followups(root, ui, obs.agent.player_index)
                    if delayed is not None and immediate is not None:
                        if immediate - delayed:
                            return Choice(ui, "land enables play")
                        return Choice(ti, "idle tapland")
            available = [
                land_colors(p.characteristics)
                for p in obs.agent_permanents
                if not p.tapped and p.characteristics.card_types.is_land
            ]
            available.extend(
                col for col, n in zip("WUBRGC", obs.agent.mana) for _ in range(n)
            )
            for i, land in untapped:
                if any(
                    not c.card_types.is_land
                    and payable(c, available + [land_colors(land)])
                    and not payable(c, available)
                    for c in cards_by_id.values()
                ):
                    return Choice(i, "land enables spell")
            return Choice(
                next((i for i, _ in tapped if i == base), tapped[0][0]), "idle tapland"
            )
    if actions[base].action_type == CAST:
        bodies = [
            (i, cards_by_id[a.focus[0]])
            for i, a in enumerate(actions)
            if a.action_type == CAST
            and a.focus[0] in cards_by_id
            and cards_by_id[a.focus[0]].card_types.is_creature
        ]
        if len(bodies) >= 2 and base in dict(bodies):

            def blocks(body: managym.ObservationCharacteristics) -> int:
                return sum(
                    body.power >= c.toughness
                    and body.toughness > c.power
                    and not c.keywords.deathtouch
                    and (
                        not c.keywords.flying
                        or body.keywords.flying
                        or body.keywords.reach
                    )
                    and not p.cant_be_blocked_this_turn
                    and not c.keywords.menace
                    for p in creatures(obs.opponent_permanents)
                    for c in [p.characteristics]
                )

            ranks = [(blocks(c), i == base, i) for i, c in bodies]
            if max(ranks)[0] > min(ranks)[0]:
                return Choice(max(ranks)[2], "repeatable blocker")
    return Choice(base)


def public_branch(env: managym.Env, viewer: int) -> managym.Env | None:
    """Complete unknown opponent slots with basics and reshuffle unseen libraries."""
    known = env.known_decklist(viewer)
    if known.complete:
        branch = env.clone_env()
        branch.determinize(673, viewer)
        return branch

    def filled(counts: dict[str, int], size: int) -> dict[str, int]:
        if missing := size - sum(counts.values()):
            counts["Plains"] = counts.get("Plains", 0) + missing
        return counts

    deck = managym.Deck(
        filled(known.known_main, known.main_size),
        filled(known.known_sideboard, known.sideboard_size),
    )
    try:
        return env.hypothesize_decklist(known, deck, 673)
    except (managym.InfeasibleHypothesis, managym.SamplingExhausted):
        return None


def offered(obs: managym.Observation, kind: managym.ActionEnum) -> int | None:
    return next(
        (
            i
            for i, a in enumerate(obs.action_space.actions[:CAP])
            if a.action_type == kind
        ),
        None,
    )


def outcome(env: managym.Env, viewer: int) -> int:
    if not env.is_game_over() or env.winner_index() is None:
        return 0
    return 1 if env.winner_index() == viewer else -1


def pressure(
    attackers: Sequence[managym.Permanent],
    defenders: Sequence[managym.Permanent],
    *,
    defenders_untap: bool = False,
) -> int:
    """Optimistic return swing against available blockers, matching evasive lanes first."""
    blockers = [p for p in creatures(defenders) if defenders_untap or not p.tapped]
    damage = 0
    for p in sorted(
        creatures(attackers),
        key=lambda p: (p.characteristics.keywords.flying, p.characteristics.power),
        reverse=True,
    ):
        c = p.characteristics
        if c.keywords.defender or c.power <= 0:
            continue
        legal = [
            b
            for b in blockers
            if not c.keywords.flying
            or b.characteristics.keywords.flying
            or b.characteristics.keywords.reach
        ]
        need = 2 if c.keywords.menace else 1
        if len(legal) < need:
            damage += c.power
        else:
            for b in sorted(legal, key=lambda b: b.characteristics.power)[:need]:
                blockers.remove(b)
    return damage


def material(perms: Sequence[managym.Permanent]) -> int:
    return sum(
        p.characteristics.power + p.characteristics.toughness for p in creatures(perms)
    )


def library_counts(obs: managym.Observation) -> tuple[int, int]:
    return obs.agent.zone_counts[0], obs.opponent.zone_counts[0]


def combat_line(
    root: managym.Env, viewer: int, first: int, steps: int, attack_all: bool
) -> tuple[int, ...] | None:
    """Resolve a line through combat with native blocking and the known hand’s tricks."""
    branch = root.clone_env()
    start = branch.observation_for_player(viewer)
    selectors = [managym.Heuristic(CAP) for _ in range(2)]
    obs, _, _, _, _ = branch.step(first)
    for _ in range(steps):
        view = branch.observation_for_player(viewer)
        if library_counts(view) != library_counts(
            start
        ) or obs.action_space.action_space_type in (
            managym.ActionSpaceEnum.SCRY,
            managym.ActionSpaceEnum.LOOK_AND_SELECT,
        ):
            return None
        if (
            branch.is_game_over()
            or obs.turn.turn_number != start.turn.turn_number
            or obs.turn.step == SECOND
        ):
            break
        actor = obs.agent.player_index
        passed = offered(obs, PASS)
        if passed is not None and (actor != viewer or obs.turn.step == FIRST):
            index = passed
        else:
            index = selectors[actor].select_action(obs)
            if (
                attack_all
                and actor == viewer
                and obs.action_space.action_space_type
                == managym.ActionSpaceEnum.DECLARE_ATTACKER
            ):
                index = next(
                    (
                        i
                        for i, a in enumerate(obs.action_space.actions[:CAP])
                        if a.declared
                    ),
                    index,
                )
        obs, _, _, _, _ = branch.step(index)
    else:
        return None
    back = pressure(view.opponent_permanents, view.agent_permanents)
    survived = int(back < view.agent.life)
    # Prefer a shorter clock, but a lost body or lethal counterattack can erase damage.
    balance = material(view.agent_permanents) - material(view.opponent_permanents)
    damage = start.opponent.life - view.opponent.life
    # Compare the surviving attack to the return swing. The defender untaps
    # before our next attack. A clock beyond two attacks is outside this model.
    forward = pressure(
        view.agent_permanents, view.opponent_permanents, defenders_untap=True
    )

    def clock(life: int, power: int) -> int:
        return min(3, (max(1, life) + power - 1) // power) if power else 3

    race = clock(view.agent.life, back) - clock(view.opponent.life, forward)
    return (
        outcome(branch, viewer),
        survived,
        race,
        2 * damage + balance - back,
        damage,
    )


def attack_choice(
    root: managym.Env, obs: managym.Observation, base: int, wide: bool
) -> Choice:
    options = [
        i
        for i, a in enumerate(obs.action_space.actions[:CAP])
        if a.action_type in (CAST, ACTIVATE, PASS, managym.ActionEnum.DECLARE_ATTACKER)
        and not a.is_mana_ability
    ]
    order = list(
        dict.fromkeys(
            [
                base,
                *[
                    i
                    for i in options
                    if obs.action_space.actions[i].action_type == PASS
                ],
                *options,
            ]
        )
    )
    ranks = [
        (rank, -n, i)
        for n, i in enumerate(order[: 12 if wide else 4])
        for attack_all in (False, True)
        if (
            rank := combat_line(
                root, obs.agent.player_index, i, 96 if wide else 48, attack_all
            )
        )
        is not None
    ]
    return Choice(
        max(ranks)[2] if ranks else base,
        "attack declaration"
        if obs.action_space.action_space_type
        == managym.ActionSpaceEnum.DECLARE_ATTACKER
        else "precombat plan",
    )


@dataclass(frozen=True)
class Line:
    branch: managym.Env
    first: int
    chunks: tuple[int, ...]
    spell_mana: int
    # Equipping the same object repeatedly can burn arbitrary mana.
    equips: frozenset[tuple[int, int]]


def next_turn_curve(obs: managym.Observation) -> int:
    """Largest castable printed spell after untapping and one retained land drop."""
    sources = [
        land_colors(p.characteristics)
        for p in obs.agent_permanents
        if p.characteristics.card_types.is_land
    ]
    cards = [c.characteristics for c in hand(obs)]
    drops = [
        land_colors(c)
        for c in cards
        if c.card_types.is_land and "enters tapped" not in c.text_box.lower()
    ]
    options = [sources, *[sources + [drop] for drop in drops]]
    return max(
        (
            c.mana_cost.mana_value
            for c in cards
            if not c.card_types.is_land and any(payable(c, mana) for mana in options)
        ),
        default=0,
    )


def spending_choice(
    root: managym.Env, obs: managym.Observation, base: int, wide: bool
) -> Choice:
    viewer = obs.agent.player_index
    passed = offered(obs, PASS)
    assert passed is not None
    # A pass terminates every prefix. Leading with v4 resolves exact ties stably.
    queue = deque([Line(root, passed, (), 0, frozenset())])
    best_curve = next_turn_curve(obs)
    curve_first = passed
    best = Choice(passed, "mana line", next_curve=best_curve, spend_first=passed)
    best_rank = (0, 0, 0, ())
    spend_rank = (0, 0, ())
    spend_first = passed
    work = 0
    budget = 96 if wide else 20
    initial_library = library_counts(obs)
    while queue and work < budget:
        line = queue.popleft()
        here = line.branch.decision_observation()
        actions = here.action_space.actions[:CAP]
        frame: DecisionFrame | None = None
        order = list(range(len(actions)))
        if not line.chunks:
            order.remove(base)
            order.insert(0, base)
        for i in order:
            a = actions[i]
            if a.action_type not in (CAST, ACTIVATE) or a.is_mana_ability:
                continue
            if work >= budget:
                break
            work += 1
            price = 0
            if a.action_type == ACTIVATE:
                if frame is None:
                    frame = DecisionFrame.from_json(
                        line.branch.semantic_decision_frame_json()
                    )
                fee = preview_payment(
                    line.branch,
                    viewer=viewer,
                    revision=frame.revision,
                    fingerprint=frame.fingerprint,
                    action_index=i,
                )
                if fee.state != "exact" or fee.cost is None:
                    if i == base and not line.chunks:
                        return Choice(base, "activation cost unavailable")
                    continue
                price = sum(
                    int(p) if p.isdecimal() else 1
                    for p in re.findall(r"\{([^}]+)\}", fee.cost)
                )
            source = next(
                (p for p in here.agent_permanents if a.focus and p.id == a.focus[0]),
                None,
            )
            equip = (
                source is not None
                and a.action_type == ACTIVATE
                and "equip {" in source.characteristics.text_box.lower()
            )
            branch = line.branch.clone_env()
            step, _, _, truncated, _ = branch.step(i)
            selectors = [managym.Heuristic(CAP) for _ in range(2)]
            for _ in range(32):
                after = branch.observation_for_player(viewer)
                left_phase = (
                    step.turn.step != here.turn.step
                    or step.turn.turn_number != here.turn.turn_number
                )
                revealed = library_counts(
                    after
                ) != initial_library or step.action_space.action_space_type in (
                    managym.ActionSpaceEnum.SCRY,
                    managym.ActionSpaceEnum.LOOK_AND_SELECT,
                )
                ready = (
                    step.agent.player_index == viewer
                    and step.action_space.action_space_type == PRIORITY
                    and not step.stack_objects
                )
                if (
                    truncated
                    or branch.is_game_over()
                    or left_phase
                    or revealed
                    or ready
                ):
                    break
                n = offered(step, PASS)
                if n is None:
                    n = selectors[step.agent.player_index].select_action(step)
                step, _, _, truncated, _ = branch.step(n)
            else:
                continue
            if truncated or step.turn.turn_number != here.turn.turn_number:
                continue
            if a.action_type == CAST:
                # The public cast receipt includes X, cost reductions, alternative costs
                # and nonmana helpers. Hypothetical stack priority always passes.
                price = (
                    after.agent.turn_history.mana_spent_casting
                    - here.agent.turn_history.mana_spent_casting
                )
                if after.agent.spells_cast <= here.agent.spells_cast or price < 0:
                    continue
            equips = line.equips
            if equip and source is not None:
                carrier = next(
                    (
                        p.attached_to
                        for p in after.agent_permanents
                        if p.id == source.id
                    ),
                    None,
                )
                if (
                    carrier is None
                    or carrier == source.attached_to
                    or (source.id, carrier) in equips
                ):
                    continue
                equips = equips | {(source.id, carrier)}
            # Pay for a visible benefit. Merely moving an attachment back and forth,
            # tapping mana, or repeatedly pumping after combat earns no credit.
            own_delta = material(after.agent_permanents) - material(
                here.agent_permanents
            )
            opp_delta = material(here.opponent_permanents) - material(
                after.opponent_permanents
            )
            added = len(after.agent_permanents) > len(here.agent_permanents)
            tapped = sum(p.tapped for p in creatures(after.opponent_permanents)) > sum(
                p.tapped for p in creatures(here.opponent_permanents)
            )
            evasion = sum(
                p.cant_be_blocked_this_turn for p in after.agent_permanents
            ) > sum(p.cant_be_blocked_this_turn for p in here.agent_permanents)
            draw = after.agent.zone_counts[0] < here.agent.zone_counts[
                0
            ] and after.agent.zone_counts[1] > here.agent.zone_counts[1] - int(
                a.action_type == CAST
            )
            beneficial = (
                added
                or draw
                or opp_delta > 0
                or after.opponent.life < here.opponent.life
                or after.agent.life > here.agent.life
                or (
                    own_delta > 0
                    and (here.turn.step == FIRST or equip or a.action_type == CAST)
                )
                or ((tapped or evasion) and here.turn.step == FIRST)
            )
            decisive = outcome(branch, viewer)
            if not beneficial and decisive <= 0:
                continue
            first = i if not line.chunks else line.first
            chunks = (*line.chunks, price)
            spell_mana = line.spell_mana + (price if a.action_type == CAST else 0)
            spend = (sum(chunks), spell_mana, tuple(sorted(chunks, reverse=True)))
            if spend > spend_rank:
                spend_rank, spend_first = spend, first
            # A certain public combat kill and preventing otherwise unblocked lethal
            # precede mana expenditure. The underlying comparator is logged separately.
            if not decisive and here.turn.step == FIRST and after.turn.step == FIRST:
                unblocked = sum(
                    p.characteristics.power
                    for p in creatures(after.agent_permanents)
                    if p.cant_be_blocked_this_turn
                    and not p.tapped
                    and not p.is_summoning_sick
                    and not p.characteristics.keywords.defender
                )
                decisive = int(unblocked >= after.opponent.life)
            saved = (
                pressure(obs.opponent_permanents, obs.agent_permanents)
                >= obs.agent.life
                and pressure(after.opponent_permanents, after.agent_permanents)
                < after.agent.life
            )
            rank = (2 * decisive + int(saved), *spend)
            curve = None if revealed else next_turn_curve(after)
            if curve is not None and curve > best_curve:
                best_curve, curve_first = curve, first
            if rank > best_rank:
                best_rank = rank
                best = Choice(first, "mana line", chunks, curve)
            if (
                not (left_phase or revealed or branch.is_game_over())
                and ready
                and len(chunks) < (5 if wide else 3)
            ):
                queue.append(
                    Line(
                        branch,
                        first,
                        chunks,
                        spell_mana,
                        equips,
                    )
                )
    return Choice(
        best.index,
        best.reason,
        best.line,
        best.next_curve,
        spend_first,
        best_curve,
        curve_first,
    )


def select(
    arm: Arm, env: managym.Env, obs: managym.Observation, base: int, wide: bool
) -> Choice:
    if arm == "native-v4":
        return Choice(base)
    if arm == "local":
        return local_choice(env, obs, base, wide)
    if (
        arm == "attack"
        and obs.action_space.action_space_type
        == managym.ActionSpaceEnum.DECLARE_ATTACKER
    ):
        if len(obs.action_space.actions) < 2:
            return Choice(base)
        root = public_branch(env, obs.agent.player_index)
        return (
            attack_choice(root, obs, base, wide)
            if root is not None
            else Choice(base, "public hypothesis unavailable")
        )
    if (
        obs.action_space.action_space_type != PRIORITY
        or not obs.agent.is_active
        or obs.stack_objects
        or obs.turn.step not in (FIRST, SECOND)
    ):
        return Choice(base)
    if arm == "attack" and (
        obs.turn.step != FIRST
        or not any(
            not p.tapped and not p.is_summoning_sick
            for p in creatures(obs.agent_permanents)
        )
    ):
        return Choice(base)
    actions = obs.action_space.actions[:CAP]
    if (
        actions[base].action_type == LAND
        or not any(
            a.action_type in (CAST, ACTIVATE) and not a.is_mana_ability for a in actions
        )
        or offered(obs, PASS) is None
    ):
        return Choice(base)
    root = public_branch(env, obs.agent.player_index)
    if root is None:
        return Choice(base, "public hypothesis unavailable")
    if arm == "attack":
        return attack_choice(root, obs, base, wide)
    return spending_choice(root, obs, base, wide)


# Etude schedules complete deal blocks, so retries and resampling keep all four legs.
class Pair(StrictModel):
    population: Population
    first: str
    second: str
    seed: int
    arm: Arm
    wide: bool


@cache
def roster(population: Population) -> dict[str, Pool]:
    pools = read_playable_pools(
        corpus_path(population), corpus_input(population).sha256, "held_out"
    )
    return {p.id: p for p in sorted(pools, key=lambda p: p.id)}


def deal_pairs(population: Population) -> list[tuple[str, str]]:
    entries = list(roster(population))
    random.Random(SEEDS[population]).shuffle(entries)
    if len(entries) < 64:
        raise ValueError(f"{population} needs 64 distinct playable holdout entries")
    return list(zip(entries[:64:2], entries[1:64:2], strict=True))


def training_jobs() -> list[TrainingJob]:
    return []


def code(arm: Arm, wide: bool = True) -> Code:
    if arm == "native-v4":
        return trophy_heuristic(HEURISTIC_VERSION)
    return Code(
        name=arm if wide else f"{arm}-fast",
        source=[SOURCE, *heuristic_source_paths()],
        config={"reference": wide},
    )


def pinned_player() -> CheckpointPlayer:
    path = ROOT / ".runs/mtg673/checkpoint" / Path(CHECKPOINT_FILE).name
    ref = CHECKPOINT.ref.model_copy(
        update={
            "artifact": CHECKPOINT.artifact.model_copy(update={"uri": path.as_uri()})
        }
    )
    return checkpoint_player(ref)


def eval_jobs(state: ExperimentState) -> list[EvalJob]:
    from experiments.limited_heuristic_batches import play

    stage = os.environ.get("MANABOT_HEURISTIC_STAGE", "screen")
    if stage not in {"screen", "confirmation"}:
        raise ValueError("choose screen or confirmation")
    indices = range(8) if stage == "screen" else range(8, 32)
    jobs = []
    for population in SEEDS:
        pairs = deal_pairs(population)
        name = f"limited-batches-{population}-{stage}"
        env = Environment(
            name=name,
            files=sha256(SOURCE.read_bytes()).hexdigest(),
            config={
                "corpus": corpus_input(population).sha256,
                "control": HEURISTIC_VERSION,
            },
        )
        seatings = []
        opponents = [code("native-v4")]
        if population == "tla":
            opponents.append(pinned_player())
        for opponent in opponents:
            arms = (
                ("native-v4", *ARMS) if isinstance(opponent, CheckpointPlayer) else ARMS
            )
            for arm in arms:
                for wide in (
                    (True, False)
                    if stage == "confirmation" and arm != "native-v4"
                    else (True,)
                ):
                    player = code(arm, wide)
                    configs = [
                        Pair(
                            population=population,
                            first=pairs[i][0],
                            second=pairs[i][1],
                            seed=100 * SEEDS[population] + i,
                            arm=arm,
                            wide=wide,
                        )
                        for i in indices
                    ]
                    seatings.append(
                        Seating(
                            name=f"{player.name} vs {opponent.name}",
                            players=(player, opponent),
                            configs=configs,
                            games=4,
                            seeds="one",
                            tags=(
                                f"{population}-{'checkpoint' if isinstance(opponent, CheckpointPlayer) else 'v4'}",
                            ),
                        )
                    )
        jobs.append(
            EvalJob(
                play=play,
                tournament=Benchmark(
                    name=name, environment=env, seatings=tuple(seatings)
                ),
                workers=1,
                max_hours=24,
            )
        )
    return jobs


def report() -> Report:
    stage = os.environ.get("MANABOT_HEURISTIC_STAGE", "screen")
    return Report(
        clock="updates",
        score=Score(table="outcomes", value="score", reference=0.5, unit="games"),
        evals=tuple(
            Ranking(
                title=f"{pop.upper()} vs {opponent}",
                by="arm",
                matches=Matches(
                    tournament=f"limited-batches-{pop}-{stage}", tag=f"{pop}-{opponent}"
                ),
            )
            for pop in SEEDS
            for opponent in (("v4", "checkpoint") if pop == "tla" else ("v4",))
        ),
    )


def play(match: Match[Pair]) -> Result:
    pair = Pair.model_validate(match.config)
    pools = roster(pair.population)
    spec = pool_pairing(
        Deal(first=0, second=1, seed=pair.seed),
        pools[pair.first],
        pools[pair.second],
        corpus_input(pair.population).sha256,
        "limited-batches",
    )
    checkpoint = match.players[1]
    inputs = sampler = space = None
    if isinstance(checkpoint, CheckpointPlayer):
        policies = resident_policies("mlx")
        inputs = policies.read(checkpoint.checkpoint)
        # The checkpoint reads packed live rows. TLA's larger encoder budget
        # admits long continuation programs with the same learned readings.
        space = ObservationSpace(
            inputs.space.config.model_copy(update={"max_facts": 2048})
        )
        sampler = checkpoint_sampler(
            checkpoint, policies.forward(checkpoint.checkpoint, "float32")
        )
    outcomes: list[Row] = []
    diagnostics: list[Row] = []
    evidence: list[bytes] = []
    for leg in range(4):
        game = spec.matchup.match(leg)
        if inputs is not None:
            inputs.admit(game, allow_deck_repetition=True)
        setup = GameMatch(game).to_rust()
        seat = leg % 2
        keep_memory = (
            inputs is not None and inputs.space.config.max_decision_records > 0
        )
        include_own = (
            inputs is not None and inputs.space.config.decision_memory_include_own
        )

        def fresh() -> managym.Env:
            return managym.Env(
                seed=pair.seed,
                skip_trivial=False,
                decision_memory=keep_memory,
                decision_memory_include_own=include_own,
            )

        engine = fresh()
        selectors = [managym.Heuristic(CAP) for _ in range(2)]
        opponent_rng = random.Random((pair.seed << 2) + leg)
        actions: list[int] = []
        timings: list[int] = []
        control_times: list[int] = []
        checks: list[Row] = []
        error: str | None = None
        score: float | None = None
        start = perf_counter_ns()
        stop = start
        try:
            obs, _ = engine.reset(setup)
            for ordinal in range(10000):
                actor = obs.agent.player_index
                # Keep phase boundaries observable to the planning branch, including
                # a paid last spell when both players can only pass. Forced prompts
                # consume no policy sample and do not enter selector latency.
                if len(obs.action_space.actions) == 1:
                    index = 0
                elif actor != seat and sampler is not None and inputs is not None:
                    assert space is not None
                    encoded = encode_policy_batch(space, [obs])
                    prepared = prepare_batch(encoded, inputs.spec)
                    logits = checked_logits(sampler.forward(prepared), prepared)
                    index = sampler.sample(
                        logits[0], prepared.legal[0], opponent_rng.getrandbits(64)
                    )
                else:
                    tick = perf_counter_ns()
                    base = selectors[actor].select_action(obs)
                    base_time = perf_counter_ns() - tick
                    if actor == seat:
                        decision = select(pair.arm, engine, obs, base, pair.wide)
                        timings.append(perf_counter_ns() - tick)
                        control_times.append(base_time)
                        index = decision.index
                        if decision.reason:
                            checks.append(
                                {
                                    "ordinal": ordinal,
                                    "reason": decision.reason,
                                    "v4": base,
                                    "selected": index,
                                    "turn": obs.turn.turn_number,
                                    "step": int(obs.turn.step),
                                    "chunks": json.dumps(decision.line),
                                    "next_curve": decision.next_curve,
                                    "spend_first": decision.spend_first,
                                    "best_visible_curve": decision.best_visible_curve,
                                    "curve_first": decision.curve_first,
                                }
                            )
                    else:
                        index = base
                actions.append(index)
                obs, _, done, truncated, _ = engine.step(index)
                if truncated:
                    raise InvalidGame("native truncation")
                if done:
                    break
            else:
                raise InvalidGame("10,000 decisions")
            stop = perf_counter_ns()
            # Verify from the same seed and compare the cheaper and wider selectors on
            # the exact positions the scored arm encountered. Replay time is excluded.
            replay = fresh()
            shadow = managym.Heuristic(CAP)
            here, _ = replay.reset(setup)
            by_ordinal = {row["ordinal"]: dict(row) for row in checks}
            for ordinal, taken in enumerate(actions):
                if (
                    here.agent.player_index == seat
                    and len(here.action_space.actions) > 1
                ):
                    tick = perf_counter_ns()
                    base = shadow.select_action(here)
                    base_ns = perf_counter_ns() - tick
                    if row := by_ordinal.get(ordinal):
                        if row["v4"] != base:
                            raise InvalidGame("v4 disagreement on replay")
                        if pair.arm != "native-v4":
                            try:
                                tick = perf_counter_ns()
                                alternate = select(
                                    pair.arm, replay, here, base, not pair.wide
                                )
                                row.update(
                                    other_budget=alternate.index,
                                    other_budget_ns=base_ns + perf_counter_ns() - tick,
                                )
                                if (
                                    pair.arm in ("attack", "spend")
                                    and here.turn.step == FIRST
                                ):
                                    other = (
                                        "spend" if pair.arm == "attack" else "attack"
                                    )
                                    row["other_strategy"] = select(
                                        other, replay, here, base, pair.wide
                                    ).index
                            except (
                                managym.AgentError,
                                managym.ObservationCapacity,
                            ) as exc:
                                row["shadow_error"] = str(exc)
                here = replay.step(taken)[0]
            if (
                not replay.is_game_over()
                or engine.state_digest() != replay.state_digest()
                or engine.winner_index() != replay.winner_index()
            ):
                raise InvalidGame("terminal replay mismatch")
            checks = list(by_ordinal.values())
            winner = engine.winner_index()
            score = 0.5 if winner is None else float(winner == seat)
        except BaseException as exc:
            if (
                not isinstance(
                    exc, (InvalidGame, managym.AgentError, managym.ObservationCapacity)
                )
                and type(exc).__name__ != "PanicException"
            ):
                raise
            error = f"{type(exc).__name__}: {exc}"
            if stop == start:
                stop = perf_counter_ns()
        blob = json.dumps(
            {
                "pair": pair.model_dump(),
                "leg": leg,
                "opponent": checkpoint.name,
                "actions": actions,
                "decisions": checks,
                "selector_ns": timings,
                "v4_ns": control_times,
                "error": error,
            },
            separators=(",", ":"),
        ).encode()
        receipt = sha256(blob).hexdigest()
        evidence.append(blob)
        common = {
            "seat": 0,
            "deal": pair.seed,
            "leg": leg,
            "population": pair.population,
            "arm": match.players[0].name,
            "opponent": checkpoint.name,
            "blob": receipt,
        }
        outcomes.append(
            {
                **common,
                "native_seat": seat,
                "score": score,
                "invalid": int(error is not None),
                "seconds": (stop - start) / 1e9,
                "decisions": len(timings),
                "mean_us": float(np.mean(timings)) / 1000 if timings else None,
                "p99_us": float(np.percentile(timings, 99)) / 1000 if timings else None,
            }
        )
        diagnostics.extend({**common, **row} for row in checks)
    return Result(
        tables={"outcomes": outcomes, "decisions": diagnostics}, blobs=evidence
    )


class InvalidGame(RuntimeError):
    """A native leg truncated or its seed-and-actions replay diverged."""
