# Semantic content

Every current card is a JSON object in the set file of its first printing, under
[`managym/cards/data/`](../../managym/cards/data/) (`tla.json`, `stx.json`,
`lea.json`, …). At build time, `managym/cards/build.rs` validates every file and
compiles the catalog into a compact binary blob embedded in `managym-cards` and
decoded directly into the engine's own
[`CardDefinition`](../../managym/state/src/card.rs) rules types (`Ability`,
`Effect`, `TargetSpec`, `TriggerCondition`, …). That value is the card: the
engine runs it, the pool describes it and the policy reads it. There is no
second card vocabulary, mirror struct, or IR for current content. Each
definition carries its key (`<set>.<card>`) and the Scryfall id of that
printing; Oracle text, rulings and images are reachable from the id, while the
printed `text_box` stays in the definition so play works offline.

Cards and tokens share one `PrintedCharacteristics` (name, cost, types,
colors, keywords, abilities, text, power/toughness), flattened into each
top-level JSON object; a `CardDefinition` adds a card's key and required
Scryfall id. Tokens are not cards. Each is a `TokenDefinition` in
[`managym/cards/data/tokens.json`](../../managym/cards/data/tokens.json): a
`token.*` key, an optional Scryfall id and its `PrintedCharacteristics`. Effects
create a token by key (`{"effect": "CreateToken", "token": "token.spirit", "count": 1}`),
so two tokens may share a printed name. A token's Scryfall id is its first token
printing's, and is absent only for a token that was never printed.

New behavior is a new rules-type variant (for example an `Effect`) with a
directed card test in `managym/cards/tests/cards/<set>.rs`, never card-specific logic.
Edit a card in `managym/cards/data/<set>.json`, canonicalize formatting with
`MANAGYM_CARDS_FORMAT=write cargo test -p managym-cards --test catalog`, and
rebuild the extension. `current/setups.json` is ordinary deck/sideboard data
naming cards by key.

**Support is definition.** The world supports a card for deck entry when its set
file defines it as a front-face card (`kind == "card"`, `fixture == False`).
Back faces, meld results, tokens, emblems, rules fixtures and unknown cards
are rejected. Known rules bugs are tracked as Tasks without revoking
playability; playable does not mean bug-free. Rules tests are ordinary tests;
they never gate support. See the [TLA notes](https://github.com/loopflowstudio/manabot/blob/cac6fa27d/docs/rules/tla/README.md) for
the open TLA work.

## The catalog and identity

A world has one card list. The catalog registers every set-file card (with each
double-faced card's back face right after its front), every token and emblem
definition, and the rules fixtures in `managym/src/cards/fixtures.rs` (such as
Crossroads of Destiny) in name order. Meld results are registered at the end.
Every match uses the catalog. Its `content_digest` is the world identity's card
digest. Authored setups are decklists over it
([`cards/setups.rs`](../../managym/src/cards/setups.rs)), named by preset or
by the `pack_key` frozen evidence records; they are not packs.
Each catalog row pairs an `ObjectDefinition` with its recorded `DefinitionKind`
(`Card`, `BackFace`, `MeldResult`, `Token`, `Emblem`) and `fixture` flag.
Non-card rows (tokens, emblems, back faces, meld results) and rules fixtures
have native IDs and learning rows so they can be observed, but are never
eligible for deck entry.
`managym.content_pool("world")` exposes the world pool's native IDs, keys,
`kind`, `fixture` flag and eligibility without starting a game.
`managym.set_cards(["tla", "lea"])` selects cards with a printing in the chosen
sets, including reprints.

## Learning catalog

Current execution uses world **w17** and `current/learning_schema.json` (schema
**10**). `managym.catalog_tokens()` walks every catalog definition
with a `serde` serializer ([`cards/tokens.rs`](../../managym/src/cards/tokens.rs)):
struct and variant boundaries, field names, `Effect::…` variants, integers,
booleans and printed categories become tokens, so a new rules variant reaches
the policy without a vocabulary edit. Each definition has a characteristics span
and one program span per ability or spell; a created token is a reference to its
definition row. `key`, `scryfall_id`, `name` and `text_box` are never tokens.

`BoundSemanticPack` binds that catalog to a live manifest: the digests must match
and each manifest ID joins the catalog row of the same definition key, so rows
never depend on `CardDefId` allocation. A row without a key joins by its
registry name. Two tokens can share a name with each other or with a card.

```python
raw = managym.catalog_tokens()
raw["keys"][row]            # "token.spirit", "tla.aang_s_iceberg", or None
raw["registry_names"][row]  # "Spirit": the printed name, possibly shared
```

`manabot.policy.catalog.bind_policy_catalog` binds the world pool's catalog
and builds the policy's card-token tables from it. The schema file's object
roles and identity modes are retained only because checkpoints record its
digest (`learning_schema_sha256`).

```bash
uv run --extra dev pytest -q \
  tests/semantic/test_current_content.py \
  tests/semantic/test_learning_catalog.py \
  tests/semantic/test_learning_catalog_env.py \
  tests/model/test_policy_catalog.py
```

## Earlier worlds

Earlier worlds' sources, IR, learning schemas, coverage evidence and the Python
compiler that produced them (`v1/`, `w7/`–`w11/`) are not in the tree; they run
and read from the git revision that recorded them (see
[WORLDS.md](../../WORLDS.md#running-an-older-world)). Earlier documentation of
each pack's rollout is at
`c5d406e3d2a701525c15c8500a30f7da7896cc40:content/semantic/README.md`.
