"""decomp.py CKPT RUNJSON: norms of the additive parts of the attacker's token (main revision)."""
import json, random, sys, warnings
import numpy as np, torch
warnings.simplefilter("ignore")
import managym
from manabot.backends.torch.checkpoint import load_checkpoint
from manabot.backends.torch.policy import PolicyInference
from manabot.backends.torch._semantic_cards import SemanticCardEncoder
ckpt, runjson = sys.argv[1], sys.argv[2]
agent, space = load_checkpoint(ckpt); agent.eval()
regime = json.loads(json.load(open(runjson))["declaration"]["config_json"])["training"]["regime"]
decks = regime["deck_source"]["decks"]
rng = random.Random(3); rows = []
norm = lambda t: float(t.float().norm())
with PolicyInference(agent, cache_catalog=False) as scope:
    for g in range(5):
        a, b = rng.sample(decks, 2)
        env = managym.Env(seed=7000 + g, skip_trivial=True)
        raw, _ = env.reset([managym.PlayerConfig("a", a["decklist"]), managym.PlayerConfig("b", b["decklist"])])
        for step in range(3000):
            acts = raw.action_space.actions; types = [int(x.action_type) for x in acts]
            if len(acts) == 2 and types[0] == types[1] == 3:
                o = {k: v[None] for k, v in space.encode(raw).items()}
                obs = scope.prepare(o)
                f = int(o["action_focus"][0, 0, 0])
                with torch.no_grad():
                    s = agent
                    programs = s.semantic_cards.definitions(obs.programs)
                    definitions = s.name_candidates.public_definitions(programs)
                    cards, known = s.semantic_cards(obs, definitions)
                    pdefs = s.semantic_cards.lookup(definitions, obs.permanent_rows)
                    c = obs.agent_cards.shape[1]
                    k = f - (2 + 2 * c)  # index among agent permanents
                    numeric = s.perm_embedding(obs.permanents[:, 0].contiguous())[0, k]
                    definition = pdefs[0, 0, k]
                    parts = [s.player_embedding(obs.agent_player) + known[:, 0, None], s.player_embedding(obs.opponent_player) + known[:, 1, None],
                             s.card_embedding(obs.agent_cards) + cards[:, 0], s.card_embedding(obs.opponent_cards) + cards[:, 1],
                             s.perm_embedding(obs.permanents[:, 0].contiguous()) + pdefs[:, 0], s.perm_embedding(obs.permanents[:, 1].contiguous()) + pdefs[:, 1]]
                    base = torch.cat(parts, 1)
                    linked = s._join_permanent_links(obs, base)
                    tok = s.semantic_cards.token_embedding if s.semantic_cards.records else None
                    facts = s.facts(obs.facts, linked, tok, definitions)
                    eff = s.shared_effects(obs.effects, facts, tok, definitions)
                    rel_defs = SemanticCardEncoder.lookup(definitions, obs.relation_rows)
                    enc = s.continuation.encode_rows(obs, eff, rel_defs)
                    shared = enc.sum(1) / obs.relation_valid.sum(1, keepdim=True).clamp_min(1)
                    if s.recent_events is not None:
                        shared = s.recent_events(obs.events, eff, definitions) + shared
                    final = eff + shared.unsqueeze(1)
                    rows.append((norm(numeric), norm(definition), norm(base[0, f]), norm(linked[0, f] - base[0, f]), norm(facts[0, f] - linked[0, f]), norm(eff[0, f] - facts[0, f]), norm(shared[0]), norm(final[0, f])))
            raw, _, done, _, _ = env.step(rng.randrange(len(acts)))
            if done: break
r = np.array(rows)
print("ckpt", ckpt.split("/")[-1], "n", len(r))
for i, name in enumerate(("numeric permanent features (perm_embedding)", "card definition embedding", "numeric + definition", "permanent links delta", "facts delta", "shared effects delta", "shared context (added to every object)", "final token")):
    print(f"  {name:46s} norm mean={r[:, i].mean():7.3f} sd={r[:, i].std():.3f}")
