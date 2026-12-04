# MTG-698: Explicit card stats, types, evergreen keywords and sideboard disclosure on Scene `ObjectNode`

**Parent branch:** `jack/mtg-609-replace-unjoined-ordinal-matching-in-v11-policy` (PR #711, base commit `50dd3c8fa9`).
**Wave goal:** `.lf/wave/ml-research/GOAL.md` — advance observation architectures so policies learn faster, generalize across unseen cards, and gain verified playing strength at declared cost.

## User-visible outcome

Scene policies read explicit card frame stats (`mana_value`, all-zone `power`/`toughness`), card-type flags, `is_legendary`, all 14 v11 evergreen keyword flags, and `+1/+1` counters directly on every visible `ObjectNode` across all zones — with **zero extra attention tokens** and **100% unseen-card generalization** (read from rules characteristics, never card IDs) — instead of forcing the GRU program encoder to parse static stats from token streams. In matches with outside-game access (`Effect::Learn` / `ObjectSelector::OutsideGame`), Scene also projects the viewer's disclosed remaining sideboard inventory across all decisions (so policies see available Lessons before casting Pop Quiz, decrementing on retrieval) and any publicly revealed outside-game cards, while keeping controlled-player and closed opponent sideboards hidden.

A paired TLA experiment measures whether these explicit `ObjectNode` columns improve held-out playing strength and wall-time efficiency against matched v1 Scene (`50dd3c8fa9`) and retained v11 controls on 64 held-out TLA deals (256 crossed games per seed pair).

## Source of truth

- **Schema & column contract:** `managym/src/scene/nodes.rs` (`ObjectNode` via `columns!`, exposed via `_Scene.columns()` -> `manabot/scene/input.py::program_vocabulary()` -> `ScenePolicy.columns` `ProjectionLayer` and `SceneVocabulary` in `manabot/scene/checkpoint.py`).
- **Characteristics authorities (reused, never duplicated):**
  - Battlefield permanents: layered `Characteristics` view from `game.characteristics_many(...)`, `game.object_mana_value(perm.object)`, and `perm.counter_count(CounterKind::PlusOnePlusOne)`.
  - Stack spells: `game.object_mana_value(s.object)` (or `card.mana_value_with_x(s.x)` for pending copies), `game.object_pt(s.object)`, `card.types`, `card.is_legendary()`, and `card.keywords | game.spell_keywords(s.object, s.controller)`.
  - Announced spells (`choices.rs::announce`): chosen `face: &PrintedCharacteristics` with `cast.x` (`mana_cost.mana_value_at(cast.x)`, `power`, `toughness`, `types`, `supertypes`, `keywords`).
  - Live off-battlefield cards (`objects.rs`, `OrderLibrary`): `game.object_mana_value(object)`, `game.object_pt(object)` (CR 604.3 CDAs in all zones), `record.types`, `record.is_legendary()`, `record.keywords`, and `game.state.object_counters`.
  - Definition-only nodes (`known_hand`, `known_library`, `pool`, stacked sideboard, departed-target `reference_node`): `default_content_pack().definition(def_id).printed`.
  - Concealed nodes (`definition: None`): all stats, types, keywords, and counters are `0`.
- **Evergreen keyword set:** `Keyword::ALL[..KEYWORD_COUNT]` (`managym/state/src/card.rs`, `managym/src/agent/observation.rs:425`), exact 14 keywords: `flying`, `reach`, `haste`, `flash`, `vigilance`, `trample`, `first_strike`, `double_strike`, `deathtouch`, `lifelink`, `defender`, `menace`, `hexproof`, `indestructible`. Lock with a Rust compile-time/unit assertion against `Keyword::ALL[..KEYWORD_COUNT]`.
- **Outside-game capability:** IR-derived `accesses_outside_game(CardDefId)` in `managym/src/cards/content_pack.rs` (cached `OnceLock<Vec<bool>>` over `definition_tokens_unchecked`, checking `TokenKind::Variant` for `Effect::Learn` or `ObjectSelector::OutsideGame`, never `text_box` strings or card names).
- **Sideboard visibility:** `game.decklist_known(seat, self.viewer)` (`managym/src/flow/search.rs:341`), `game.state.players[seat.0].sideboard` filtered by `zone_of(object).is_none()`, and `game.revealed_outside_game()` (`managym/src/flow/decision.rs:4231`).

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
   - Rule: emit individual `ObjectNode`s (`zone = 0, outside = 1`) in `self.cards` for any outside-game `ObjectId` currently active in `revealed_outside_game()` or in viewer's `Decision::Learn` / `Decision::SelectCards { OutsideGame }` candidates/selected. For remaining outside-game cards (`zone_of.is_none()` and not in `self.cards`), emit stacked `ObjectNode`s (`count = N`) per distinct `CardDefId` for each `seat` where `game.decklist_known(seat, self.viewer)` is true AND either `seat`'s disclosed deck or any visible object in the game has `accesses_outside_game == true`.
   - Zero card names, 100% unseen-card generalization, 100% viewer-safe (never inspects an undisclosed deck), 0 extra nodes on TLA, full sideboard visibility at priority/mulligan/Learn for Pop Quiz and Wish (`Extrapolate the Impossible`).
   - *Passed over:* unconditional sideboard emission (costs +27–79% wall time on TLA for cards that can never enter play) or Learn-decision-only emission (fails to show sideboard Lessons at priority before casting Pop Quiz).
5. **Controlled-player Learn fixture (`test_bloodbending_learn_can_read_the_hand_but_neither_sideboard`):**
   - Under CR 100.4 / 723.5b, when `caster` (`self.viewer`) controls `controlled`'s turn and `controlled` resolves Pop Quiz, `caster` still knows `caster`'s own sideboard (already exposed in `Observation.agent_sideboard` in the same fixture: probe showed `agent_sideboard: ["It'll Quench Ya!"]`, `opp.remaining_sideboard_counts: None`), cannot see `controlled`'s sideboard (`hidden`), and cannot offer cards from either sideboard for `controlled`'s Learn.
   - Update `test_scene_learn.py:211` to assert: (a) `hidden` never appears anywhere in `scene.nodes` and both `hidden` values produce identical `SceneInput` tensors, (b) `"It'll Quench Ya!"` appears only as a viewer-owned outside-game node (`zone == 0, outside == 1, viewer_owns == 1`) with no offer edge, and (c) Learn offers remain strictly `[LearnDiscard(Gray Ogre), LearnDiscard(Island), Decline]`.
   - *Passed over:* hiding `viewer`'s own sideboard solely during opponent-owned `Decision::Learn` (breaks viewer state monotonicity between priority and Learn).
6. **Paired TLA comparison: fresh matched v1 Scene controls at base `50dd3c8fa9` + pinned retained v11 u400 controls, evaluated on 64 held-out `pools-v2` deals via a temporary v1-layout read adapter.**
   - **De-risk finding 1:** Retained `tla_scene_parity` v1 Scene runs (`50903`/`50904`) trained at `0ebc997d0337` *before* R14 batched Scene scoring (`92d870649`, 24–27% CPU speedup); comparing v2 Scene active seconds against pre-R14 v1 active seconds would confound MTG-698 with R14 batching. Training 2 fresh v1 Scene seeds at stack base `50dd3c8fa9` (which already includes R14 batched scoring) beside 2 fresh v2 Scene seeds at `HEAD` gives an unconfounded wall-time and strength comparison (~$2.50 per 2-seed arm, ~$5.10 training total + ~$1.50 eval, well inside the USD 25 cap).
   - **De-risk finding 2:** `tla_frontier`'s 134 decks have 0 overlap with `pools-v2`'s 873 `held_out` pools (`cached` locally at `~/.cache/manabot/sha256/fcf307...`), and `self_play` saves `UniformDecks` checkpoints with `world_digest` binding, so all arms (v2 Scene, v1 Scene, retained v11 u400, `native-v4`) play directly on `tla_trophy_deals.held_out_deal(0..64)` (64 held-out closed-decklist deals = 256 crossed games per seed pair).
   - **De-risk finding 3:** `manabot/scene/checkpoint.py:114` rejects any checkpoint whose `writer_catalog.columns != current.columns`, and simply slicing v2's first 20 `ObjectNode` columns would feed non-zero off-battlefield `power`/`toughness` to v1 weights (distributional shift!). Adding a narrow read-only compatibility adapter (`# compatibility: remove in 0.4.0 (scene-v1-layout)`) that recognizes the exact 20-column v1 `ObjectNode` schema, sizes `ProjectionLayer` from the checkpoint's saved columns, and zeroes off-battlefield `power`/`toughness` during `prepare_nodes` reproduces v1 Scene logits/values bit-for-bit so v2 and v1 play head-to-head in the same evaluation worker.
   - *Passed over:* reusing pre-R14 v1 timings (confounded), or adding a runtime v1/v2 training toggle in Rust (unnecessary dual path).

## Affected surfaces and consumers

- **Rust engine (`managym`):**
  - `managym/src/scene/nodes.rs` — expand `ObjectNode` with the 27 columns; add `with_characteristics` / `with_printed` / `with_definition` helpers; lock evergreen keyword order against `Keyword::ALL[..KEYWORD_COUNT]`.
  - `managym/src/cards/content_pack.rs` — add cached `accesses_outside_game(CardDefId) -> bool` over `definition_tokens_unchecked`.
  - `managym/src/scene/mod.rs` — populate new `ObjectNode` fields for battlefield permanents, stack spells, `zone_card`, and `reference_node`; expose helper for live-object `ObjectNode` construction.
  - `managym/src/scene/objects.rs` — populate live-object stats (`object_mana_value`, `object_pt`, `object_counters`) for visible off-battlefield cards; populate printed stats on `known_hand`, `known_library`, and `pool`; emit active/revealed outside-game cards in `self.cards` and stacked viewer-disclosed sideboard inventory when `accesses_outside_game`.
  - `managym/src/scene/choices.rs` — populate announced-spell `ObjectNode` stats/types/keywords from `face` + `cast.x`; point `Action::LearnTakeLesson` to `view.card(*object)?` instead of allocating a zero-stat duplicate node; populate live stats on `OrderLibrary` fallback cards.
  - `managym/src/scene/tests.rs` — Rust unit tests for all-zone stats, face-down concealment, keyword-order lock, and sideboard IR detection.
- **Python Scene layer (`manabot`):**
  - `manabot/scene/input.py` — support saved-column `Vocabulary` projection + `zero_off_battlefield_pt` flag for the v1 compatibility adapter (`# compatibility: remove in 0.4.0 (scene-v1-layout)`).
  - `manabot/scene/checkpoint.py`, `manabot/scene/evaluation.py`, `manabot/eval/agents.py`, `manabot/backends/torch/checkpoint.py`, `manabot/backends/torch/scene_policy.py` — thread checkpoint `Vocabulary` into `ScenePolicy` and `SceneSpec` so v1 Scene checkpoints load and evaluate cleanly alongside v2 Scene checkpoints while rejecting unknown/pre-v1 layouts.
- **Unchanged consumers that must keep working:**
  - `manabot/infra/provenance.py` (`_Scene.columns()` fingerprints automatically), Academy Scene serving (`managym/policy.py`, `manabot/sim/policy_provider.py`), v11 encoding and checkpoints (untouched), `scripts/public_api.py check` (patch-clean; Scene stays private), `tests/test_package_boundaries.py`.
- **Experiment & report:**
  - `experiments/tla_scene_object_stats.py` and `experiments/reports/tla-scene-object-stats.md`.

## Absent and error states

- **Concealed objects (`definition: None` — opponent closed hand, face-down exile not visible to viewer, unknown reference):** `power`, `toughness`, `mana_value`, `plus_one_counters`, `outside`, all 9 `CardType` flags, `is_legendary`, and all 14 evergreen keyword flags MUST be `0`.
- **Concealed face-down permanent on battlefield:** `definition: None`, `face_down = 1`, `power = 2`, `toughness = 2`, `mana_value = 0`, `is_creature = 1`, all other card types `0`, `is_legendary = 0`, all 14 evergreen keywords `0` (reads layered `view`, never the underlying printing).
- **Non-creature cards (Instant, Sorcery, Land, Artifact, Enchantment, Planeswalker, Battle):** `power = 0`, `toughness = 0`; lands have `mana_value = 0`.
- **Empty sideboard or non-Learn match (TLA):** 0 outside-game nodes emitted; `zone = 0, outside = 1` never appears.
- **Closed opponent sideboard / controlled-player Learn:** `decklist_known(opponent, viewer)` is false -> 0 opponent sideboard nodes emitted; only `revealed_outside_game()` cards (if any) are visible to the opponent.
- **Malformed / pre-v1 Scene checkpoints:** `read_scene_checkpoint` continues raising `UnsupportedPolicy` naming the writer's revision; only the exact current v2 column layout or the exact 20-column v1 `ObjectNode` layout is accepted.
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
- Temporary v1-layout checkpoint compatibility adapter is tagged `# compatibility: remove in 0.4.0 (scene-v1-layout)` for deletion once v1 Scene checkpoints are retired.

## Passes

### Pass 1: Native `ObjectNode` columns and viewer-disclosed sideboard projection

*Proves the representation, viewer safety, and zero-TLA-overhead claims first.*

- Add the 27 explicit columns (`mana_value`, `plus_one_counters`, `outside`, 9 `CardType` flags, `is_legendary`, 14 evergreen keywords) and `with_characteristics` / `with_printed` / `with_definition` helpers to `managym/src/scene/nodes.rs`; assert exact alignment with `Keyword::ALL[..KEYWORD_COUNT]`.
- Populate all `ObjectNode` sites (`mod.rs`, `objects.rs`, `choices.rs`, `replacements.rs`) using the authorities above (effective battlefield view, stack spells with `spell_keywords`, announced spell faces, live off-battlefield `object_pt` CDAs + `object_counters`, printed definitions for pool/known-hand/known-library/reference, all zeros for concealed backs).
- Add cached IR-driven `accesses_outside_game(CardDefId)` in `managym/src/cards/content_pack.rs` and project viewer-disclosed sideboard inventory in `objects.rs` + `choices.rs` (`Learn`, `SelectCards { OutsideGame }`, `OpponentSplitsRevealed`, `revealed_outside_game()`, stacking unbound copies, decrementing after retrieval).
- Add/update Rust and Python directed tests covering: all-zone stats/types/keywords (hand, graveyard, exile, stack, battlefield, library, pool, announced Omen/Adventure/modal faces, `*/*` CDAs, `+1/+1` counters, animated/earthbent effective stats, face-down manifest viewer-safety equality, stacking logit/value/gradient equivalence, unseen-card generalization without card IDs, Pop Quiz sideboard visible at priority before casting + decremented after retrieval, controlled-player Bloodbending Learn fixture, and `Extrapolate the Impossible` outside-game selection/reveal). Verify 0 sideboard nodes on TLA decks.

### Pass 2: v1 Scene checkpoint compatibility adapter, parity, and local CPU benchmark

*Proves v1 and v2 Scene checkpoints play cleanly in one evaluation worker with zero v1 drift and negligible CPU cost.*

- Add the narrow `# compatibility: remove in 0.4.0 (scene-v1-layout)` adapter across `manabot/scene/checkpoint.py`, `manabot/scene/input.py`, `manabot/scene/evaluation.py`, `manabot/eval/agents.py`, `manabot/backends/torch/checkpoint.py`, and `manabot/backends/torch/scene_policy.py` (exact 20-column v1 `ObjectNode` schema -> saved-width `ProjectionLayer` + zeroed off-battlefield P/T in `prepare_nodes`; pre-v1 and unknown layouts still raise `UnsupportedPolicy`).
- Verify:
  1. Bit-for-bit logit/value parity of a v1-layout Scene checkpoint against base `50dd3c8fa9` outputs on real TLA decisions.
  2. v2 Scene checkpoint save/reopen/word-rebind, scalar/mixed-vector parity, Academy serving, and CPU fused-Adam collection vs. learner parity.
  3. Local CPU 16-row TLA chunk benchmark comparing v2 vs. v1 preparation + forward/backward time and node counts.
  4. `uv run python scripts/public_api.py check` and `tests/test_package_boundaries.py`.

### Pass 3: Paired TLA L4 training and 64-held-out-deal evaluation

*Proves held-out strength and wall-time impact at declared cost.*

- Add `experiments/tla_scene_object_stats.py` and commit the pre-scoring opening paragraph of `experiments/reports/tla-scene-object-stats.md` (question, numeric prediction, refuting result, USD 15 paid cap).
- Run the 10-update L4 CUDA BF16 smoke (`scene-v2-smoke`, train-mode fused-Adam parity `atol=0.002`, u10 Command replay).
- Run 2 seeds × 400 updates on single-run L4s for `scene-v2-medium` (`HEAD`, seeds `60903, 60904`) and matched `scene-v1-medium` (`50dd3c8fa9`, seeds `60903, 60904`), reusing pinned retained `v11-medium@40903,40904` u400 controls (`tla_scene_parity.py::CONTROLS`) and `native-v4`.
- Score all arms on **64 held-out TLA trophy deals** (`tla_trophy_deals.held_out_deal(0..64)`, 256 crossed games per seed pair) with full Command replay:
  - `scene-v2 u400` vs. `scene-v1 u400` (primary paired strength readout, 512 total games across 2 seeds),
  - `scene-v2 u400` vs. `v11 u400` and `scene-v1 u400` vs. `v11 u400` (512 games each),
  - `scene-v2 u400` and `scene-v1 u400` vs. `native-v4` (512 games each),
  - equal-time matched checkpoints if v1/v2 active times differ, plus `scene-v2 u400` vs. own `u50` (16 deals).
- Record active seconds, warm per-row phase timings, whole-deal 95% bootstrap CIs, game-error/overflow counts, checkpoint SHA-256s, verified rental deletion, and settled spend in `experiments/reports/tla-scene-object-stats.md`.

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
Expected result: all tests pass; `_Scene.columns()` exposes the 47 `ObjectNode` columns (`mana_value`, all-zone `power`/`toughness`, `plus_one_counters`, `outside`, 9 card types, `is_legendary`, 14 evergreen keywords); Pop Quiz shows viewer's sideboard Lessons at priority before casting and decrements after retrieval while Bloodbending keeps the controlled player's sideboard hidden; a v1 Scene checkpoint loads and scores identically to base `50dd3c8fa9`; `public API matches tests/public_api.json`.

**Experiment acceptance check (Pass 3):**
```bash
uv run etude report experiments/tla_scene_object_stats.py --source r2://manabot/jobs
```
Expected result: both 400-update v2 Scene and matched v1 Scene seeds complete with zero unreadable-game aborts, all scheduled 64-held-out-deal crossed games (256 games/seed pair) pass Command replay, and `experiments/reports/tla-scene-object-stats.md` reports paired held-out scores with whole-deal 95% CIs, active L4 wall-time ratios, per-row phase timings, and settled spend within the USD 15 cap.

## Done when

1. Every visible `ObjectNode` across battlefield, stack, announced spells, hand, graveyard, exile, known library, pool, and sideboard exposes accurate `mana_value`, all-zone `power`/`toughness`, all 9 CR card types, `is_legendary`, all 14 v11 evergreen keywords (verified against `Keyword::ALL[..KEYWORD_COUNT]`), and `plus_one_counters` — with zero extra attention tokens and 100% unseen-card generalization.
2. Concealed objects (closed hand backs, hidden exile, concealed face-down permanents, closed/controlled-player sideboards) leak zero stats, types, keywords, or definitions; paired hidden-printing inputs are identical.
3. Viewer-disclosed sideboard inventory is projected at priority and Learn for outside-game-capable decks (`Pop Quiz`, `Extrapolate the Impossible`), decrements on retrieval, adds zero nodes on TLA decks, and preserves controlled-player Learn isolation.
4. Stacked nodes match their unstacked expansions in logits, value, and gradients; v1 Scene checkpoints reopen with exact v1 input parity for head-to-head play while malformed/pre-v1 layouts are refused; `scripts/public_api.py check` and package boundaries pass.
5. Paired 400-update L4 training and 64-held-out-deal Command-replayed evaluation against matched v1 Scene (`50dd3c8fa9`), retained v11 u400, and `native-v4` are completed and recorded in `experiments/reports/tla-scene-object-stats.md` within the USD 15 cap, with all rentals verified absent.
