# MTG-698: Explicit card stats, types, evergreen keywords and sideboard disclosure on Scene `ObjectNode`

**Parent branch:** `jack/mtg-609-replace-unjoined-ordinal-matching-in-v11-policy` (PR #711, base commit `50dd3c8fa9`).
**Wave goal:** `.lf/wave/ml-research/GOAL.md` — advance observation architectures so policies learn faster, generalize across unseen cards, and gain verified playing strength at declared cost.

## User-visible outcome

Scene policies read explicit card frame stats (`mana_value`, all-zone `power`/`toughness`), card-type flags, `is_legendary`, all 14 v11 evergreen keyword flags, and `+1/+1` counters directly on every visible `ObjectNode` across all zones — with **zero extra attention tokens** and **no card-id inputs** (read from rules characteristics, so every supported printing gets them) — instead of forcing the GRU program encoder to parse static stats from token streams. In matches with outside-game access (`Effect::Learn` / `ObjectSelector::OutsideGame`), Scene also projects the viewer's disclosed remaining sideboard inventory across all decisions (so policies see available Lessons before casting Pop Quiz, decrementing on retrieval) and any publicly revealed outside-game cards, while keeping controlled-player and closed opponent sideboards hidden.

A paired TLA experiment measures whether these explicit `ObjectNode` columns improve held-out playing strength and wall-time efficiency against matched v1 Scene (`50dd3c8fa9`) and retained v11 controls on 64 held-out TLA deals (256 crossed games per seed pair).

## Source of truth

- **Schema & column contract:** `managym/src/scene/nodes.rs` (`ObjectNode` via `columns!`, exposed via `_Scene.columns()` -> `manabot/scene/input.py::program_vocabulary()` -> `ScenePolicy.columns` `ProjectionLayer` and `SceneVocabulary` in `manabot/scene/checkpoint.py`).
- **Characteristics authorities (reused, never duplicated):**
  - Battlefield permanents: layered `Characteristics` view from `game.characteristics_many(...)`, `game.object_mana_value(perm.object)`, and `perm.counter_count(CounterKind::PlusOnePlusOne)`.
  - Stack spells: `game.object_mana_value(s.object)` (or `card.mana_value_with_x(s.x)` for pending copies), `game.object_pt(s.object)`, `card.types`, `card.is_legendary()`, and `card.keywords | game.spell_keywords(s.object, s.controller)`.
  - Announced spells (`choices.rs::announce`): chosen `face: &PrintedCharacteristics` with `cast.x` (`mana_cost.mana_value_at(cast.x)`, `power`, `toughness`, `types`, `supertypes`, `keywords`).
  - Pending copies: the actual copy face, not the original card's printing.
  - Disclosed live objects anywhere (`objects.rs`, `OrderLibrary`, a known library position from a remembered rank, an outside-game copy): the current appearance — `game.object_mana_value(object)`, `game.object_pt(object)` (CR 604.3 CDAs in all zones), `record.types`, `record.is_legendary()`, `record.keywords`, `game.state.object_counters`. A remembered rank that still identifies the object reads that object, never the printing (review: Suki, Kyoshi Warrior is 2 with two creatures, and the printing has no literal power; Suki is in 12 corrected-panel decks and no training main deck).
  - Known multisets with no bound appearance (`known_hand` counts, `pool`, stacked sideboard inventory): compute board-dependent characteristics from the printing and its owner through the engine's owner-relative reader `flow/statics.rs::printed_power` (`off_battlefield_layer_value`); add the toughness/mana-value twin beside it rather than a Scene copy.
  - Departed-target `reference_node`: only what its `ObjectLkiLog` record supports.
  - Face-down permanents: the layered view only — a concealed manifest with a public `+1/+1` counter is 3/3, `is_creature = 1`, no keywords, and the scene is identical when the underlying printing is swapped.
  - The presence of a catalog definition never by itself establishes which characteristics the viewer can read, and no hidden physical copy is ever selected to fill in missing information.
  - Concealed nodes (`definition: None`, not face-down permanents): all stats, types, keywords, and counters are `0`.
- **Evergreen keyword set:** read the 14 flags through `KeywordData::flags()` (`managym/src/agent/observation.rs:437`, order `Keyword::ALL[..KEYWORD_COUNT]`) and derive the Scene column names from that order with a unit assertion, so Scene and v11 cannot drift.
- **Outside-game capability:** IR-derived `accesses_outside_game(CardDefId)` in `managym/src/cards/content_pack.rs` (cached `OnceLock<Vec<bool>>` over `definition_tokens_unchecked`, checking `TokenKind::Variant` for `Effect::Learn` or `ObjectSelector::OutsideGame`, never `text_box` strings or card names).
- **Sideboard visibility:** `game.decklist_known(seat, self.viewer)` (`managym/src/flow/search.rs:341`) and `game.revealed_outside_game()` (`managym/src/flow/decision.rs:4231`). The remaining-outside-game traversal (sideboard card ids → appearances with `zone_of(..).is_none()`) already exists twice in `agent/observation.rs` (~1551, ~1734); extract it once in the engine and use it from both v11 observation and Scene, keeping each consumer's output rules and v11's wire shape. Disclosure decides what the viewer knows; native actions decide which individual objects need an offer edge; Scene aggregates the remaining identical copies by owner and printing.

## Design decisions (made for review)

1. **Card-type flags cover all 9 CR `CardType` variants plus `is_legendary` (no set-specific subtypes).**
   - Append to `ObjectNode` (`managym/src/scene/nodes.rs`): `mana_value: COUNT`, `plus_one_counters: COUNT`, `outside: FLAG`, `is_creature: FLAG`, `is_instant: FLAG`, `is_sorcery: FLAG`, `is_planeswalker: FLAG`, `is_land: FLAG`, `is_enchantment: FLAG`, `is_artifact: FLAG`, `is_kindred: FLAG`, `is_battle: FLAG`, `is_legendary: FLAG`, plus the 14 evergreen `FLAG`s (`flying` .. `indestructible`). Total: 47 `ObjectNode` columns (55 projection inputs vs. 28 in v1; +1,728 params at `w64`, 0 extra attention tokens).
   - *Passed over:* matching only v11's 6 permanent types (omits Instant/Sorcery distinction in hand/stack/graveyard) or adding set-specific subtypes like `is_ally`/`is_lesson` (breaks set-agnostic ontology; subtypes remain in printed tokens).
   - *Scale:* `mana_value` and `plus_one_counters` use Scene's native `COUNT` (`ValueKind::Count { scale: 1 }` -> `Reading.LOG`), matching `damage`, `x`, and `exhausted_abilities` in `nodes.rs` without changing `PackedScenes`'s `i32` table layout.
2. **Keep `EffectiveCharacteristics` and counter programs on battlefield permanents.**
   - Battlefield `ObjectNode` columns read effective `view.types`, `view.keywords`, `view.is_legendary`, and `perm.counter_count(CounterKind::PlusOnePlusOne)`. Keeping the existing `EffectiveCharacteristics` and counter runtime programs preserves non-evergreen keywords (`Changeling`, `SplitSecond`, `Daybound`, `Nightbound`), non-`+1/+1` counters (loyalty, stun, bait, fire), and existing tests (`test_scene_board_facts.py`, `managym/src/scene/tests.rs`).
   - *Passed over:* stripping evergreen keywords and `+1/+1` counters out of runtime programs now (small program count — median 12 interned programs/scene — and risks breaking tests checking `effective_characteristics`).
3. **Sideboard uses `zone = 0` + `outside: FLAG`, keeping `ZONE` category size = 8 (`POOL_ZONE`).**
   - Matches CR 400.11 ("outside the game is not a game zone") and v11's `card::OUTSIDE` (`tests/semantic/test_learn_contract.py:337-338`), distinguishes sideboard cards (`zone = 0, outside = 1`) from departed-target references (`zone = 0, outside = 0`), preserves `test_scene_learn.py:118` (`zone == 0`), and keeps `ZONE`'s one-hot width identical to v1 Scene for clean v1 checkpoint projection.
   - *Passed over:* adding `SIDEBOARD_ZONE = 9` (changes `ZONE` one-hot width and breaks `zone == 0` assertions and `POOL_ZONE` helpers).
4. **Sideboard inventory emission is gated by IR-driven `accesses_outside_game(CardDefId)` on viewer-disclosed decks and visible objects (plus unconditional `revealed_outside_game()`).**
   - **Probe evidence (`tla-frontier-c5fba4-w64.json`, `ScenePolicy(64, 4, depth=2)` on CPU, 16-decision chunk):** All 134 TLA frontier decks carry 12–19 leftover draft-pool sideboard cards (median 15 distinct printings/seat), while zero TLA cards have `Effect::Learn` or `ObjectSelector::OutsideGame`. Adding +15 sideboard nodes (viewer only) increased CPU prep+fwd+bwd from 64.84 ms to 82.25 ms (**+26.9%**); adding +30 sideboard nodes (both seats open) increased it to 116.31 ms (**+79.4%**).
   - The review accepted this gate for the interaction but not as free: concealed-printing equality (target 2) and native projection cost must be shown in Pass 1.
   - Rule: emit individual `ObjectNode`s (`zone = 0, outside = 1`) in `self.cards` for any outside-game `ObjectId` currently active in `revealed_outside_game()` or in viewer's `Decision::Learn` / `Decision::SelectCards { OutsideGame }` candidates/selected. For remaining outside-game cards (`zone_of.is_none()` and not in `self.cards`), emit stacked `ObjectNode`s (`count = N`) per distinct `CardDefId` for each `seat` where `game.decklist_known(seat, self.viewer)` is true AND either `seat`'s disclosed deck or any visible object in the game has `accesses_outside_game == true`.
   - Zero card names, no card-id inputs, viewer-safe (never inspects an undisclosed deck), 0 extra nodes on TLA, full sideboard visibility at priority/mulligan/Learn for Pop Quiz and Wish (`Extrapolate the Impossible`).
   - *Passed over:* unconditional sideboard emission (costs +27–79% wall time on TLA for cards that can never enter play) or Learn-decision-only emission (fails to show sideboard Lessons at priority before casting Pop Quiz).
5. **Controlled-player Learn fixture (`test_bloodbending_learn_can_read_the_hand_but_neither_sideboard`):**
   - Under CR 100.4 / 723.5b, when `caster` (`self.viewer`) controls `controlled`'s turn and `controlled` resolves Pop Quiz, `caster` still knows `caster`'s own sideboard (already exposed in `Observation.agent_sideboard` in the same fixture: probe showed `agent_sideboard: ["It'll Quench Ya!"]`, `opp.remaining_sideboard_counts: None`), cannot see `controlled`'s sideboard (`hidden`), and cannot offer cards from either sideboard for `controlled`'s Learn.
   - Update `test_scene_learn.py:211` to assert: (a) `hidden` never appears anywhere in `scene.nodes` and both `hidden` values produce identical `SceneInput` tensors, (b) `"It'll Quench Ya!"` appears only as a viewer-owned outside-game node (`zone == 0, outside == 1, viewer_owns == 1`) with no offer edge, and (c) Learn offers remain strictly `[LearnDiscard(Gray Ogre), LearnDiscard(Island), Decline]`.
   - *Passed over:* hiding `viewer`'s own sideboard solely during opponent-owned `Decision::Learn` (breaks viewer state monotonicity between priority and Learn).
6. **Paired TLA comparison: fresh matched v1 Scene controls at base `50dd3c8fa9` + pinned retained v11 u400 controls, on a frozen deck-disjoint held-out panel, with an evaluator-local v1 input reader.**
   - **Fresh v1 controls:** retained `tla_scene_parity` v1 runs (`50903`/`50904`) predate R14 batched scoring (`92d870649`, 24–27% CPU speedup), so 2 fresh v1 seeds at `50dd3c8fa9` train beside 2 v2 seeds at `HEAD` (~$5.10 training + ~$1.50 eval). Resizing the projection changes later random initialization even with the same seed, so report each seed pair individually.
   - **Panel (corrected by concept review):** the `held_out` split label does not make a deck new to the frontier roster. Eleven of the 128 decks in `held_out_deal(0..64)` equal a `frontier.corpus().decks` entry by native `Deck.identity` (e.g. held-out pool 11 = training entry 19, identity `6f163287d49a…`), affecting deals 5, 6, 8, 15, 26, 27, 30, 35, 38, 49. Rule: build each seat's deck with the scorer's own constructor, skip a whole pair if either `Deck.identity` is in the training roster, keep original deal index, RNG seed and four crossed games, take the first 64 qualifying pairs in corpus order. Result: indices 0–73 minus those ten — 64 deals, 128 decks, 0 training matches, 30 main-deck card names absent from training main decks. Freeze this list in the experiment file and assert it. Claims stay "new decks with some new cards"; a win rate cannot establish 100% unseen-card generalization. *(Recommended direction taken headless; alternative — replacing overlapping deals with later indices at the same positions — passed over because it re-orders seeds; mark for ship-review.)*
   - **v1 reader (corrected by concept review):** column truncation plus zeroed off-battlefield P/T does **not** reproduce v1. Probe: an extra viewer-owned outside-game node with the old 20 columns left offers and joins unchanged but moved logits by 1.4e-5 and value by 6.0e-4, because the node enters attention and the count-weighted critic. So the reader must rebuild v1's *graph* (v1 node membership — no outside-game nodes, v1 column set and values), not slice v2's. Scope it to the TLA scoring job only (`# compatibility: remove in 0.4.0 (scene-v1-layout)`), and fail the match if any sideboard or new node would change v1 graph membership (a catalog scan found no Learn/OutsideGame printing in the training roster or the corrected panel). `read_scene_checkpoint` and Academy keep refusing earlier private Scene checkpoints with the writer-revision diagnostic (AGENTS.md contract). *(Recommended direction taken headless; general cross-version serving passed over: it would change the declared contract and need faithful v1 reconstruction at Learn across all serving entry points. Mark for ship-review.)*
   - **Timing:** the kickoff CPU probe started at preparation. Time the same TLA decisions from native projection through backward: packed bytes (+108 per object occurrence), retained rows, node/offer counts, warm time per phase; a sideboard-capable workload separately. Predeclare the equal-time checkpoint rule, report unused time, invalid games and replay failures, and resample whole deals jointly across seeds.

## Affected surfaces and consumers

- **Rust engine (`managym`):**
  - `managym/src/scene/nodes.rs` — expand `ObjectNode` with the 27 columns; name keyword columns from `KeywordData::flags` order.
  - `managym/src/cards/content_pack.rs` — add cached `accesses_outside_game(CardDefId) -> bool` over `definition_tokens_unchecked`.
  - `managym/src/scene/mod.rs` — populate new `ObjectNode` fields for battlefield permanents, stack spells, `zone_card`, and `reference_node`; expose helper for live-object `ObjectNode` construction.
  - `managym/src/scene/objects.rs` — populate live-object stats (`object_mana_value`, `object_pt`, `object_counters`) for visible off-battlefield cards; populate printed stats on `known_hand`, `known_library`, and `pool`; emit active/revealed outside-game cards in `self.cards` and stacked viewer-disclosed sideboard inventory when `accesses_outside_game`.
  - `managym/src/scene/choices.rs` — populate announced-spell `ObjectNode` stats/types/keywords from `face` + `cast.x`; point `Action::LearnTakeLesson` to `view.card(*object)?` instead of allocating a zero-stat duplicate node; populate live stats on `OrderLibrary` fallback cards.
  - `managym/src/scene/tests.rs` — Rust unit tests for all-zone stats, face-down concealment, keyword-order lock, and sideboard IR detection.
- **Python Scene layer (`manabot`):**
  - An evaluator-local v1 input reader used only by the TLA scoring job (`# compatibility: remove in 0.4.0 (scene-v1-layout)`): rebuilds v1 node membership and the 20 v1 `ObjectNode` columns from the current projection, refuses any decision whose v1 graph membership would differ. `read_scene_checkpoint`, `SceneSpec` and Academy keep refusing earlier private Scene checkpoints with the writer-revision diagnostic.
- **Engine sharing:** one remaining-outside-game traversal used by `agent/observation.rs` and Scene; one owner-relative printed P/T/mana-value reader in `flow/statics.rs` used by Scene's known-multiset nodes.
- **Unchanged consumers that must keep working:**
  - `manabot/infra/provenance.py` (`_Scene.columns()` fingerprints automatically), Academy Scene serving (`managym/policy.py`, `manabot/sim/policy_provider.py`), v11 encoding and checkpoints (untouched), `scripts/public_api.py check` (patch-clean; Scene stays private), `tests/test_package_boundaries.py`.
- **Shipped documentation (updated in `write-docs`):**
  - `docs/engine.md` (`## Experimental Scene graph` and Manifest Dread in Scene)
  - `managym/README.md` (Learn and outside-game disclosure in Scene)
  - `manabot/README.md` (private Torch Scene family summary)
- **Experiment & report:**
  - `experiments/tla_scene_object_stats.py` and `experiments/reports/tla-scene-object-stats.md`.

## Absent and error states

- **Concealed objects (`definition: None` — opponent closed hand, face-down exile not visible to viewer, unknown reference):** `power`, `toughness`, `mana_value`, `plus_one_counters`, `outside`, all 9 `CardType` flags, `is_legendary`, and all 14 evergreen keyword flags MUST be `0`.
- **Concealed face-down permanent on battlefield:** `definition: None`, `face_down = 1`, layered `power`/`toughness` (2/2, or 3/3 with a public `+1/+1` counter), `mana_value = 0`, `is_creature = 1`, all other card types `0`, `is_legendary = 0`, all 14 evergreen keywords `0` (reads layered `view`, never the underlying printing; scenes identical when the printing is swapped).
- **Non-creature cards:** `power`/`toughness` follow the characteristic, not the type — a Vehicle such as Fire Nation Warship is an artifact with a 4/4 frame and reach in hand; cards with no P/T read `0`; lands have `mana_value = 0`.
- **Empty sideboard or non-Learn match (TLA):** 0 outside-game nodes emitted; `zone = 0, outside = 1` never appears.
- **Closed opponent sideboard / controlled-player Learn:** `decklist_known(opponent, viewer)` is false -> 0 opponent sideboard nodes emitted; only `revealed_outside_game()` cards (if any) are visible to the opponent.
- **Earlier / malformed Scene checkpoints:** `read_scene_checkpoint` continues raising `UnsupportedPolicy` naming the writer's revision for anything but the current layout. Only the TLA scoring job's local v1 reader accepts the exact v1 layout, and it fails a match whose v1 graph membership would change.
- **Unadmitted runtime word / missing offered sideboard object:** `SceneReadError` (existing unreadable-game recovery path handles it cleanly without crashing collection).

## Operational boundary

- **Zero extra attention tokens on TLA:** median live node count per TLA decision stays identical to v1 (~51 open, ~32 closed); 0 sideboard nodes emitted when no outside-game card is present.
- **Host preparation & forward/backward overhead:** adding 27 integer columns to `ObjectNode` (`28 -> 55` inputs to one `ProjectionLayer`) must stay within noise (target `< 5%` change on CPU 16-row chunk prep+fwd+bwd, and L4 active training time within `1.05×` of matched batched v1 Scene on the same seeds/provider).
- **Train-mode CUDA BF16 parity:** collection vs. learner forwards in train mode agree before and after one fused Adam step within `atol = 0.002` in BF16 (and `<= 1e-5` on CPU FP32).
- **Compute budget:** paid cap **USD 15** for `experiments/tla_scene_object_stats.py` (within the USD 25 autonomous cap): ~$0.10 smoke + ~$5.00 four 400-update L4 runs (2 seeds v2 + 2 seeds matched v1) + ~$2.00 evaluation / safety margin; all rentals verified absent after completion.

## Security and privacy

No authentication, credentials, external telemetry, untrusted network parsing, or deployment changes. The relevant invariant is **MTG hidden-information viewer safety**: concealed hands, face-down permanents, face-down exile, closed opponent libraries, and closed/controlled-player sideboards must never leak stats, types, keywords, or card definitions into `Scene` or `SceneInput` (verified by paired hidden-printing equality tests in Rust and Python). `lf security-review` is not required.

## Exclusions

- Set-specific subtypes as fixed `ObjectNode` columns (`is_ally`, `is_lesson`) and non-evergreen keywords as fixed columns (stay in printed tokens / `EffectiveCharacteristics`).
- Scene `w160l8` scaling and transformer program encoder comparison (MTG-699).
- Scene L4 CUDA kernel / preparation throughput optimization (MTG-697).
- MLX Scene backend, decision history/memory, belief models, and publishing `policy_input` on `ObservationConfig`.

## What goes

- Ad-hoc zero-stat `ObjectNode` allocation inside `managym/src/scene/choices.rs::learn` (replaced by `view.card(*object)?` over the sideboard nodes registered in `objects.rs`).
- Earlier MTG-609 plan text in `scratch/plan.md` (history preserved in git on the parent branch).
- The evaluator-local v1 reader is tagged `# compatibility: remove in 0.4.0 (scene-v1-layout)` for deletion once v1 Scene checkpoints are retired.

## Review targets

The next concept review must find each of these true (from `scratch/concept-review.html`, pre-implementation review of `6c5bc6cbb`):

1. **One visible card means the same thing across decisions.** Suki, Kyoshi Warrior with two creatures reads power 2 in the scry, at the next priority stop through her remembered rank, when announced, and on the stack. Fire Nation Warship reads artifact, 4/4, reach in hand. A face-down creature with a public `+1/+1` counter reads 3/3 and the scene is identical when its printing is swapped. Scene keyword columns derive from `KeywordData::flags` order. No Scene-local re-derivation of a characteristic the engine already computes.
2. **Inventory is the engine's, and offers bind to it.** One shared remaining-outside-game traversal feeds v11 observation (wire shape unchanged) and Scene. Pop Quiz: inventory visible at priority, the Learn offer names the same occurrence in the graph, retrieval removes one copy (a second copy remains) and adds it to hand. Secret of Bloodbending on closed lists: controller sees own inventory, controlled player's sideboard absent and no retrieval offer. Extrapolate the Impossible: first selection private; after the second, the opponent sees both and chooses, through to the resulting hand. A hidden Pop Quiz swapped for another printing under a manifest leaves the graph, inventory size included, identical. Native projection cost on a sideboard-capable workload is measured.
3. **v1 parity is scoped to what it can reproduce.** The TLA scoring job's v1 reader matches the writing revision `50dd3c8fa9` on identical states in scalar and vector play: rows, counts, joins, offer slots, logits, values. It fails a match when a sideboard or new node would change v1 graph membership. The ordinary loader and Academy still refuse earlier Scene checkpoints with the writer-revision diagnostic.
4. **The panel is deck-disjoint.** The experiment freezes deal indices 0–73 minus {5, 6, 8, 15, 26, 27, 30, 35, 38, 49}, asserts 0 `Deck.identity` matches against `frontier.corpus().decks`, and its prediction text claims new decks with some new cards, not 100% unseen-card generalization.

## Deferred findings

None. All four review findings are `Fix here` and scheduled below.

## Passes

### Pass 1: Native `ObjectNode` columns, shared inventory, viewer safety (targets 1–2)

- Add the 27 columns to `managym/src/scene/nodes.rs` (keywords named from `KeywordData::flags` order with a unit assertion).
- Fill every `ObjectNode` site from the authorities in *Source of truth*: layered view for permanents (face-down included), selected face + caster for announced spells, copy face for pending copies, current appearance for disclosed live objects including remembered library ranks and outside-game copies, owner-relative printed reader (`printed_power` plus a toughness/mana-value twin in `flow/statics.rs`) for known multisets, LKI only for departed references, zeros for concealed backs.
- Extract the remaining-outside-game traversal from `agent/observation.rs` (~1551, ~1734) and use it in Scene; add IR-driven `accesses_outside_game(CardDefId)` gate on viewer-known printings; point `LearnTakeLesson` at the inventory node; aggregate remaining identical copies by owner and printing.
- Directed tests for every case in target 1 and target 2, plus stacked vs. expanded logits/value/gradients, and 0 outside-game nodes on TLA decks. Time native projection through backward on TLA decisions and on a sideboard-capable workload (packed bytes, nodes, offers, warm time per phase).

### Pass 2: Evaluator-local v1 reader and local parity (target 3)

- Build the v1 reader inside the TLA scoring path only; verify against `50dd3c8fa9` outputs on identical states (scalar and vector): rows, counts, joins, offer slots, logits, values; a membership-change fixture fails the match.
- Verify v2 checkpoint save/reopen/word-rebind, scalar/mixed-vector parity, Academy serving of v2, CPU fused-Adam collection vs. learner parity, `scripts/public_api.py check`, `tests/test_package_boundaries.py`; the ordinary loader still refuses v1.

### Pass 3: Paired TLA L4 training and deck-disjoint evaluation (target 4)

- Add `experiments/tla_scene_object_stats.py` with the frozen panel and its assertion; commit the report's opening paragraph before scoring (question, numeric prediction, refuting result, USD 15 cap, equal-time checkpoint rule).
- 10-update L4 CUDA BF16 smoke (train-mode fused-Adam parity `atol=0.002`, u10 Command replay).
- 2 seeds × 400 updates for `scene-v2-medium` (`HEAD`, seeds `60903, 60904`) and `scene-v1-medium` (`50dd3c8fa9`, same seeds); pinned retained `v11-medium@40903,40904` u400 and `native-v4`.
- Score on the frozen 64-deal panel (256 crossed games per seed pair) with Command replay: v2 vs. v1 (primary), each vs. v11 u400, each vs. `native-v4`, equal-time checkpoints if active times differ, v2 u400 vs. own u50 (16 deals).
- Report per-seed results, whole-deal joint bootstrap CIs, active seconds and unused time, per-phase timings, invalid games and replay failures, checkpoint SHA-256s, verified rental deletion, settled spend.

## Acceptance check and demo

**Local end-to-end demo (Passes 1–2):**
```bash
uv run --no-sync python -m pytest -q \
  tests/model/test_scene_board_facts.py \
  tests/model/test_scene_learn.py \
  tests/model/test_scene_multiplicity.py \
  tests/model/test_scene_faces.py \
  tests/model/test_scene_checkpoint.py \
  tests/training/test_scene_self_play.py \
  tests/test_package_boundaries.py \
&& uv run --no-sync python scripts/public_api.py check \
&& cargo test --manifest-path managym/Cargo.toml --lib scene::
```
Expected result: all tests pass; `_Scene.columns()` exposes the 47 `ObjectNode` columns (`mana_value`, all-zone `power`/`toughness`, `plus_one_counters`, `outside`, 9 card types, `is_legendary`, 14 evergreen keywords); Pop Quiz shows viewer's sideboard Lessons at priority before casting and decrements after retrieval while Bloodbending keeps the controlled player's sideboard hidden; the TLA scoring job's v1 reader scores identically to base `50dd3c8fa9` while the ordinary loader still refuses v1; `public API matches tests/public_api.json`.

**Experiment acceptance check (Pass 3):**
```bash
uv run etude report experiments/tla_scene_object_stats.py --source r2://manabot/jobs
```
Expected result: both 400-update v2 Scene and matched v1 Scene seeds complete with zero unreadable-game aborts, all scheduled games on the frozen deck-disjoint 64-deal panel (256 games/seed pair) pass Command replay, and `experiments/reports/tla-scene-object-stats.md` reports paired held-out scores with whole-deal 95% CIs, active L4 wall-time ratios, per-row phase timings, and settled spend within the USD 15 cap.

## Done when

1. Every visible `ObjectNode` across battlefield, stack, announced spells, hand, graveyard, exile, known library, pool, and sideboard exposes accurate `mana_value`, all-zone `power`/`toughness`, all 9 CR card types, `is_legendary`, all 14 v11 evergreen keywords (verified against `Keyword::ALL[..KEYWORD_COUNT]`), and `plus_one_counters`, read from the same authority the rules use for that appearance — with zero extra attention tokens and no card-id inputs.
2. Concealed objects (closed hand backs, hidden exile, concealed face-down permanents, closed/controlled-player sideboards) leak zero stats, types, keywords, or definitions; paired hidden-printing inputs are identical.
3. Viewer-disclosed sideboard inventory is projected at priority and Learn for outside-game-capable decks (`Pop Quiz`, `Extrapolate the Impossible`), decrements on retrieval, adds zero nodes on TLA decks, and preserves controlled-player Learn isolation.
4. Stacked nodes match their unstacked expansions in logits, value, and gradients; the TLA scoring job's v1 reader reproduces `50dd3c8fa9` outputs exactly while the ordinary loader still refuses earlier Scene checkpoints; `scripts/public_api.py check` and package boundaries pass.
5. Paired 400-update L4 training and Command-replayed evaluation on the frozen deck-disjoint 64-deal panel against matched v1 Scene (`50dd3c8fa9`), retained v11 u400, and `native-v4` are completed and recorded in `experiments/reports/tla-scene-object-stats.md` within the USD 15 cap, with all rentals verified absent.
