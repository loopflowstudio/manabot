"""Reproduce three directed positions described in the Limited heuristics report.

Uses the engine's scenario helpers and native-v4. The mana probe enumerates
known-hand vanilla creatures and a Clue on a Mountains-only board. Future drawn
cards never enter its list of playable spells. Use --timing to time that decision.
"""

import argparse
from collections.abc import Callable, Iterator
from statistics import median
from time import perf_counter_ns

from manabot.verify.text_observation import priority_root
import managym as m

type Line = tuple[tuple[int, str], ...]


def subject(obs: m.Observation, action: m.Action) -> str:
    visible = [*obs.agent_cards, *obs.agent_permanents]
    return next((c.characteristics.name for c in visible if c.id in action.focus), "")


def available(obs: m.Observation) -> int:
    return sum(
        not p.tapped
        for p in obs.agent_permanents
        if p.characteristics.card_types.is_land
    )


def lines(env: m.Env, original_hand: set[int]) -> Iterator[Line]:
    yield ()
    obs = env.decision_observation()
    for i, action in enumerate(obs.action_space.actions):
        name = subject(obs, action)
        cast = (
            action.action_type == m.ActionEnum.PRIORITY_CAST_SPELL
            and action.focus[0] in original_hand
        )
        crack = (
            action.action_type == m.ActionEnum.PRIORITY_ACTIVATE_ABILITY
            and name == "Clue Token"
        )
        if not (cast or crack):
            continue
        branch = env.clone_env()
        child = branch.step(i)[0]
        for _ in range(50):
            if (
                child.agent.player_index == obs.agent.player_index
                and not child.stack_objects
                and child.action_space.action_space_type == m.ActionSpaceEnum.PRIORITY
            ):
                break
            child = branch.step(m.Heuristic().select_action(child))[0]
        else:
            raise AssertionError("The fixture action did not resolve")
        cost = available(obs) - available(child)
        assert cost > 0
        for tail in lines(branch, original_hand):
            yield ((cost, name), *tail)


def rank(line: Line) -> tuple[int, int, list[int]]:
    costs = [cost for cost, _ in line]
    spell_mana = sum(cost for cost, name in line if name != "Clue Token")
    return sum(costs), spell_mana, sorted(costs, reverse=True)


def timing(label: str, select: Callable[[], object]) -> None:
    for _ in range(10):
        select()
    samples = []
    for _ in range(201):
        start = perf_counter_ns()
        select()
        samples.append((perf_counter_ns() - start) / 1000)
    print(f"{label} median {median(samples):.2f} µs, p95 {sorted(samples)[190]:.2f} µs")


def mana_probe(mountains: int, hand: tuple[str, ...], measure: bool) -> None:
    env = priority_root(hand, ("Mountain",) * mountains)
    seat = env.decision_observation().agent.player_index
    obs = env.edit_game_state([m.GameStateEdit.create_token("token.clue", seat)])
    known = {c.id for c in obs.agent_cards if c.zone == m.ZoneEnum.HAND}
    native = m.Heuristic(max_actions=64)
    best = max(lines(env, known), key=rank)
    expected = (
        ((3, "Gray Ogre"), (2, "Clue Token"))
        if mountains == 5
        else ((4, "Hill Giant"),)
    )
    assert sorted(best) == sorted(expected)
    print(
        f"{mountains} mana, {hand}: native {subject(obs, obs.action_space.actions[native.select_action(obs)])}, candidate {best}"
    )
    if measure:
        timing("native-v4", lambda: native.select_action(obs))
        timing("Python fixture enumeration", lambda: max(lines(env, known), key=rank))


def land_probe(spell: str, first: str) -> None:
    lands = ("Plains", "Azorius Guildgate")
    second = next(name for name in lands if name != first)
    env = priority_root((*lands, spell), ())
    obs = env.decision_observation()
    seat = obs.agent.player_index
    baseline = subject(obs, obs.action_space.actions[m.Heuristic().select_action(obs)])
    for land in (first, second):
        for _ in range(100):
            actions = obs.action_space.actions
            index = next(
                (
                    i
                    for i, a in enumerate(actions)
                    if a.action_type == m.ActionEnum.PRIORITY_PLAY_LAND
                    and subject(obs, a) == land
                ),
                None,
            )
            if obs.agent.player_index == seat and index is not None:
                obs = env.step(index)[0]
                break
            skip = next(
                (
                    i
                    for i, a in enumerate(actions)
                    if a.action_type == m.ActionEnum.PRIORITY_PASS_PRIORITY
                ),
                0,
            )
            obs = env.step(skip)[0]
        else:
            raise AssertionError(f"No legal land play for {land}")
        castable = any(
            a.action_type == m.ActionEnum.PRIORITY_CAST_SPELL
            and subject(obs, a) == spell
            for a in obs.action_space.actions
        )
        if spell == "Savannah Lions" or land == second:
            expect = (
                (first == "Plains")
                if spell == "Savannah Lions"
                else (first == "Azorius Guildgate")
            )
            assert castable == expect
            print(
                f"{spell}, native leads {baseline}, tested {first}: castable on friendly turn {1 if land == first else 2} = {castable}"
            )
            return


def attack_probe(opposing_life: int, enable_attack: bool) -> None:
    env = priority_root(
        ("Hill Giant",),
        ("Rogue's Passage", *("Mountain",) * 4, "Hill Giant"),
        opponent=("Highborn Vampire",),
    )
    seat = env.decision_observation().agent.player_index
    env.scenario_clear_hand(1 - seat)
    env.scenario_set_life(seat, 4)
    env.scenario_set_life(1 - seat, opposing_life)
    obs = env.scenario_refresh()
    selectors = [m.Heuristic(max_actions=64) for _ in range(2)]
    for step in range(150):
        actions = obs.action_space.actions
        index = selectors[obs.agent.player_index].select_action(obs)
        if step == 0:
            assert subject(obs, actions[index]) == "Hill Giant"
            if enable_attack:
                index = next(
                    i
                    for i, a in enumerate(actions)
                    if a.action_type == m.ActionEnum.PRIORITY_ACTIVATE_ABILITY
                )
        if (
            enable_attack
            and obs.turn.turn_number == 1
            and obs.agent.player_index == seat
        ):
            if obs.action_space.action_space_type == m.ActionSpaceEnum.CHOOSE_TARGET:
                index = next(
                    i for i, a in enumerate(actions) if subject(obs, a) == "Hill Giant"
                )
            elif (
                obs.action_space.action_space_type == m.ActionSpaceEnum.DECLARE_ATTACKER
            ):
                index = next(i for i, a in enumerate(actions) if a.declared)
        obs, _, done, truncated, _ = env.step(index)
        assert not truncated
        if done or obs.turn.turn_number > 2:
            expected = (
                (seat if opposing_life == 3 else 1 - seat) if enable_attack else None
            )
            assert env.winner_index() == expected
            print(
                f"Opponent at {opposing_life}, Passage attack {enable_attack}: winner through return turn {expected}"
            )
            return
    raise AssertionError("Fixture did not reach the return turn")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--timing", action="store_true")
    args = parser.parse_args()
    for spell in ("Glory Seeker", "Savannah Lions"):
        for first in ("Plains", "Azorius Guildgate"):
            land_probe(spell, first)
    for life in (3, 4):
        for attack in (False, True):
            attack_probe(life, attack)
    mana_probe(5, ("Gray Ogre", "Hill Giant"), args.timing)
    mana_probe(4, ("Gray Ogre", "Hill Giant"), False)
    mana_probe(4, ("Hill Giant", "Capital Guard", "Swab Goblin"), False)
