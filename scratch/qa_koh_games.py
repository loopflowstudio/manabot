"""Seeded Koh games through managym.Env.

The hero casts its creatures, exiles its own with Koh's enter trigger, pays
1 life once a turn to choose an exiled card, and attacks; the villain plays
randomly with Bolts and Ogres. Counts Koh-sourced stack objects by kind and
records every exception per game (PanicException is a BaseException)."""
import collections, random, sys, time
import managym
if "--encode" in sys.argv:
    from manabot.env.observation import ObservationSpace, encode_policy_batch
    from manabot.infra.config import ObservationConfig
    SPACE = ObservationSpace(ObservationConfig(max_facts=512, max_cards_per_player=128, max_permanents_per_player=96,
                                               max_actions=64, action_overflow="first-legal", max_focus_objects=2, max_events=32))

print(managym.__file__, flush=True)
LANDS = {"Appa, Loyal Sky Bison": "Plains", "Momo, Playful Pet": "Plains", "Zuko, Conflicted": "Mountain",
         "Fire Nation Engineer": "Swamp", "Wardens of the Cycle": "Forest"}
DECKS = {name.split(",")[0].split()[0].lower(): {"Swamp": 14, LANDS[name]: 10, "Koh, the Face Stealer": 12, name: 12}
         for name in LANDS}
DECKS["fire"]["Swamp"] = 24; del DECKS["fire"]["Swamp"]
DECKS["fire"] = {"Swamp": 24, "Koh, the Face Stealer": 12, "Fire Nation Engineer": 12}
DECKS["wardens"]["Forest"] = 12; DECKS["wardens"]["Swamp"] = 12
VILL = {"Mountain": 24, "Gray Ogre": 16}
deck, games, seed0 = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
import json
POOL = [p["human_build"] for p in json.load(open("../../experiments/data/mtg282/pools-v2/corpus.json"))["pools"]]
KOH_POOL = [d for d in POOL if "Koh, the Face Stealer" in d]
HERO = {k: v for k, v in DECKS.get(deck, {}).items() if v}
T = managym.ActionEnum


outcomes, stats, koh_kinds, errors = collections.Counter(), collections.Counter(), collections.Counter(), []
steps_total = 0
t0 = time.time()
for g in range(seed0, seed0 + games):
    rng = random.Random(g)
    if deck == "pool":
        HERO, VILL = rng.choice(KOH_POOL), rng.choice(POOL)
    env = managym.Env(seed=g)
    seen = set(); zuko_seen = set()
    try:
        obs, _ = env.reset([managym.PlayerConfig("hero", HERO, world=managym.WORLD_SETUP),
                            managym.PlayerConfig("vill", VILL, world=managym.WORLD_SETUP)])
        activated_turn = -1
        for step in range(4000):
            acts = obs.action_space.actions
            hero = env.current_agent_index() == 0
            idx = list(range(len(acts)))
            a = None
            if hero:
                kinds = [str(x.action_type) for x in acts]
                turn = obs.turn.turn_number
                act = [i for i in idx if kinds[i].endswith("PriorityActivateAbility")]
                if act and activated_turn != turn:
                    a = rng.choice(act); activated_turn = turn; stats["paid_life"] += 1
                if kinds and kinds[0].endswith("ChooseTarget") and str(obs.turn.step).endswith("EndingEnd"):
                    names = {p.id: (p.characteristics.name or "?") for p in obs.agent_permanents}
                    if not any(n.startswith("Fire Nation") for n in names.values()):
                        offered = sorted(names.get(f, "opp?") for x in acts for f in x.focus)
                        stats["koh_raid_target_choices"] += 1
                        stats["koh_raid_offers_koh"] += any(n.startswith("Koh") for n in offered)
                        if "-t" in sys.argv: print("raid targets", offered)
                if a is None and kinds and kinds[0].endswith("ChooseTarget"):
                    own = {p.id: (p.characteristics.name or "?") for p in obs.agent_permanents}
                    good = [i for i in idx if any(own.get(f, "Koh").split(",")[0] != "Koh" for f in acts[i].focus)]
                    if good and rng.random() < 0.8: a = rng.choice(good)
                    if "-v" in sys.argv: print("target", own, [list(x.focus) for x in acts], a)
                if a is None:
                    pref = [i for i in idx if kinds[i].endswith(("PlayLand", "CastSpell", "DeclareAttacker"))]
                    if pref and rng.random() < 0.9: a = rng.choice(pref)
            if "--labels" in sys.argv and str(obs.action_space.action_space_type).endswith("Modal") and stats["labels"] < 6 and env.current_agent_index() == 0:
                fr = json.loads(env.semantic_decision_frame_json())
                cont = [c.description for c in obs.continuation] if hasattr(obs.continuation[0] if obs.continuation else None, "description") else obs.continuation_json()[:400]
                print("MODAL", obs.turn.turn_number, str(obs.turn.step), [o["label"] for o in fr["offers"]], "| continuation:", cont)
                stats["labels"] += 1
            if a is None:
                non = [i for i in idx if not str(acts[i].action_type).endswith(("PassPriority", "ActivateAbility"))]
                calm = [i for i in idx if not str(acts[i].action_type).endswith("ActivateAbility")] or idx
                a = rng.choice(non if non and rng.random() < 0.7 else calm)
            if "-vv" in sys.argv and hero: print("   ", obs.turn.turn_number, str(obs.turn.step), [str(x.action_type).split(".")[-1] for x in acts], "->", a, [p.characteristics.name for p in obs.agent_permanents if p.characteristics.power is not None and "Koh" in (p.characteristics.name or "")][:1], [ (p.attacking) for p in obs.agent_permanents if "Koh" in (p.characteristics.name or "")])
            obs, r, term, trunc, info = env.step(a)
            steps_total += 1
            view = env.observation_for_player(0)
            kohs = {p.id for p in list(view.agent_permanents) + list(view.opponent_permanents)
                    if (p.characteristics.name or "").startswith("Koh")}
            for so in view.stack_objects:
                d = so.description or ""
                key = (so.stack_object_id, d)
                if "-v" in sys.argv and key not in seen: print("  stack", obs.turn.turn_number, so.source_permanent_id in kohs, d[:150])
                if so.source_permanent_id in kohs and key not in seen and "attacked this turn" in d:
                    tg = [t.permanent_id for t in so.targets]
                    stats["koh_raid_stacked"] += 1
                    if "-t" in sys.argv: print("raid", so.source_permanent_id, [(t, [a for a in dir(t) if not a.startswith("_")]) for t in so.targets][:1], tg)
                    stats["koh_raid_targets_self"] += so.source_permanent_id in tg
                    stats["koh_raid_targets_any"] += bool(tg)
                if so.source_permanent_id in kohs and key not in seen and "first main" not in d and "you loses 2 life" in d and "chosen mode" in d:
                    mode = d.split("chosen mode ")[1].split(":")[0]
                    k = (g, so.source_permanent_id, mode)
                    stats["koh_zuko_modes"] += 1
                    stats["koh_zuko_repeats"] += k in zuko_seen
                    zuko_seen.add(k)
                if "--replay" in sys.argv and so.source_permanent_id in kohs and key not in seen and "delayed ability" in d:
                    raw = env.snapshot().to_replay_json()
                    back = managym.GameSnapshot.from_replay_json(raw).restore()
                    same = back.state_digest() == env.state_digest()
                    probe_a, probe_b = env.clone_env(), back
                    for _ in range(40):
                        if probe_a.state_digest() != probe_b.state_digest(): same = False; break
                        n = len(probe_a.observation_for_player(probe_a.current_agent_index()).action_space.actions)
                        k = rng.randrange(max(n, 1))
                        _, _, t1, _, _ = probe_a.step(k); _, _, t2, _, _ = probe_b.step(k)
                        if t1 or t2: same = same and t1 == t2; break
                    stats["replays"] += 1; stats["replay_match"] += same
                if so.source_permanent_id in kohs and key not in seen:
                    koh_kinds[d.split(":")[0][:90]] += 1
                seen.add(key)
            if "--encode" in sys.argv and not (term or trunc):
                who = env.current_agent_index()
                try:
                    encode_policy_batch(SPACE, [env.observation_for_player(who)]); stats["encoded"] += 1
                except managym.ObservationCapacity:
                    stats["capacity"] += 1
            if term or trunc:
                outcomes["finished"] += 1; stats["turns"] += obs.turn.turn_number; stats["hero_won"] += int(info.get("winner_index") == 0); break
        else:
            outcomes["step_cap"] += 1
    except BaseException as e:
        outcomes[type(e).__name__] += 1
        errors.append((g, type(e).__name__, str(e).splitlines()[0][:200] if str(e) else ""))
print(f"{deck}: {games} games, {steps_total} steps in {time.time()-t0:.1f}s", dict(outcomes), dict(stats))
for g, k, m in errors[:8]:
    print("  ERR seed", g, k, m)
for t, n in koh_kinds.most_common(30):
    print(f"  {n:5d}  {t}")
