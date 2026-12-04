import sys
from collections import Counter
from pathlib import Path
import managym
from manabot.belief.deck_gameplay import JournalCursor
from manabot.belief.deck_gameplay import replay_closed_game

path = Path(sys.argv[1])
_, games = JournalCursor().read_new_games(path)
where = Counter(); names = Counter(); held = Counter()
first = True
for key, game, skip in games:
    for i, env, obs, a in replay_closed_game(game, skip_trivial=skip):
        act = obs.action_space.actions[a]
        if act.action_type != managym.ActionEnum.PRIORITY_CAST_SPELL:
            continue
        card = next((c for c in obs.agent_cards if c.id in act.focus), None)
        if card is None: continue
        ch = card.characteristics
        if first:
            print([x for x in dir(ch) if not x.startswith("_")]); first = False
        types = str(getattr(ch, "card_types", getattr(ch, "types", "")))
        if "nstant" not in types or "flash" in str(getattr(ch,"keywords","")).lower() and False:
            continue
        own = obs.turn.active_player_id == obs.turn.agent_player_id
        responding = bool(obs.stack_objects)
        step = str(obs.turn.step).split(".")[-1]
        where[("own turn" if own else "opp turn", step, "response" if responding else "empty stack")] += 1
        names[ch.name] += 1
print(sum(where.values()), "instant casts")
for k, v in where.most_common(): print(v, k)
print(names.most_common(15))
