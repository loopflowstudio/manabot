"""MTG-296 QA: drive self-targeting activated abilities through the wheel's Env.

Run from .runs/qa with the debug wheel installed in .runs/venv:
    ../venv/bin/python -I source_targeting.py
"""

import json

import managym

A = managym.ActionEnum


def keep(obs):
    return next(
        i
        for i, a in enumerate(obs.action_space.actions)
        if (a.action_type == A.CHOOSE_MODE and a.mode_index == 0)
        or a.action_type == A.DECLINE_CHOICE
    )


def pass_index(obs):
    return next(
        i
        for i, a in enumerate(obs.action_space.actions)
        if a.action_type == A.PRIORITY_PASS_PRIORITY
    )


def first_main(env, deck, seed):
    setup = managym.GameSetup(
        [managym.PlayerConfig("a", deck), managym.PlayerConfig("b", deck)]
    )
    obs, _ = env.reset(setup)
    while obs.turn.turn_number == 0:
        obs = env.step(keep(obs))[0]
    for _ in range(30):
        if obs.turn.phase == managym.PhaseEnum.PRECOMBAT_MAIN:
            return obs.agent.player_index
        obs = env.step(pass_index(obs))[0]
    raise AssertionError("no main")


def permanents(env, seat):
    js = json.loads(env.observation_for_player(seat).toJSON())
    out = {}
    for side, key in (("own", "agent_permanents"), ("opp", "opponent_permanents")):
        for p in js[key]:
            out[p["id"]] = (side, p["card"]["name"], p)
    return out


def creatures(env, seat):
    return sorted(
        n for s, n, p in permanents(env, seat).values()
        if s == "own" and p["card"]["card_types"]["is_creature"]
    )


def run(card, hero_extra, villain_extra, picks, seed=23):
    """picks: per chooser ('hero'/'villain'), the label to prefer at ChooseTarget."""
    env = managym.Env(seed=seed)
    deck = {"Mountain": 20, card: 20, "Gray Ogre": 20}
    hero = first_main(env, deck, seed)
    env.scenario_clear_hand(hero)
    env.scenario_clear_hand(1 - hero)
    names = {env.scenario_force_battlefield(hero, card, ready=True): "SOURCE"}
    for n in hero_extra:
        names[env.scenario_force_battlefield(hero, n, ready=True)] = f"hero {n}"
    for n in villain_extra:
        names[env.scenario_force_battlefield(1 - hero, n, ready=True)] = f"villain {n}"
    obs = env.scenario_refresh()
    # scenario ids are card ids; map permanents by card id to their permanent ids
    label = {}
    for pid, (side, n, p) in permanents(env, hero).items():
        label[pid] = names.get(p["card"]["id"], f"{side} {n}")
    log = [f"### {card}: hero extra {hero_extra}, villain extra {villain_extra}"]
    log.append(f"before: hero creatures {creatures(env, hero)}; villain {creatures(env, 1 - hero)}")
    act = [
        i for i, a in enumerate(obs.action_space.actions)
        if a.action_type == A.PRIORITY_ACTIVATE_ABILITY
    ]
    log.append(f"priority offers {len(obs.action_space.actions)}; activations {len(act)}")
    if not act:
        return log, env, hero, label
    obs = env.step(act[0])[0]
    chosen = []
    for _ in range(6):
        if obs.action_space.action_space_type != managym.ActionSpaceEnum.CHOOSE_TARGET:
            break
        seat = obs.agent.player_index
        who = "hero" if seat == hero else "villain"
        offers = [
            (i, [label.get(f, f) for f in a.focus])
            for i, a in enumerate(obs.action_space.actions)
        ]
        pick = next((i for i, f in offers if any(x.startswith(picks[who]) for x in f)), None)
        log.append(f"{who} offered {[f for _, f in offers]} -> picks {offers[pick if pick is not None else 0][1]}")
        chosen.append(offers[pick if pick is not None else 0][1])
        obs = env.step(pick if pick is not None else 0)[0]
    if not chosen:
        log.append("no ChooseTarget shown (single legal target each: skipped as trivial)")
    js = json.loads(obs.toJSON())
    log.append(f"stack after targeting: {[s.get('description', s.get('kind')) for s in js['stack_objects']]}")
    for _ in range(4):
        js = json.loads(obs.toJSON())
        if not js["stack_objects"]:
            break
        obs = env.step(pass_index(obs))[0]
    log.append(f"after resolution: hero creatures {creatures(env, hero)}; villain {creatures(env, 1 - hero)}")
    return log, env, hero, label


SCENARIOS = [
    ("Diaochan, Artful Beauty", [], [], {"hero": "own Diaochan", "villain": "own Diaochan"}),
    ("Diaochan, Artful Beauty", ["Gray Ogre"], ["Gray Ogre"], {"hero": "own Gray Ogre", "villain": "own Diaochan"}),
    ("Diaochan, Artful Beauty", ["Gray Ogre"], ["Gray Ogre"], {"hero": "own Diaochan", "villain": "own Diaochan"}),
    ("Goblin Smuggler", [], [], {"hero": "own Goblin"}),
    ("Goblin Smuggler", ["Gray Ogre"], ["Gray Ogre"], {"hero": "own Gray Ogre"}),
]

if __name__ == "__main__":
    for card, he, ve, picks in SCENARIOS:
        log, env, hero, label = run(card, he, ve, picks)
        print("\n".join(log))
        if card == "Goblin Smuggler":
            unblockable = [
                label.get(pid, n) for pid, (s, n, p) in permanents(env, hero).items()
                if p["cant_be_blocked_this_turn"]
            ]
            print(f"can't be blocked this turn: {unblockable}")
        print()
