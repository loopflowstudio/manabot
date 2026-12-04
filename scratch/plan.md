# MTG-698: Explicit card stats, types, evergreen keywords and sideboard disclosure on Scene `ObjectNode`

**Parent branch:** `jack/mtg-609-replace-unjoined-ordinal-matching-in-v11-policy` (PR #711, base commit `50dd3c8fa9`).
**Wave goal:** `.lf/wave/ml-research/GOAL.md` — advance observation architectures so policies learn faster, generalize across unseen cards, and gain verified playing strength at declared cost.

## User-visible outcome

Scene policies read explicit card frame stats (`mana_value`, all-zone `power`/`toughness`), card-type flags, `is_legendary`, all 14 v11 evergreen keyword flags, and `+1/+1` counters directly on every visible `ObjectNode` across all zones — with **zero extra attention tokens** and **no card-id inputs** (read from rules characteristics, so every supported printing gets them) — instead of forcing the GRU program encoder to parse static stats from token streams. In matches with outside-game access (`Effect::Learn` / `ObjectSelector::OutsideGame`), Scene also projects the viewer's disclosed remaining sideboard inventory across all decisions (so policies see available Lessons before casting Pop Quiz, decrementing on retrieval) and any publicly revealed outside-game cards, while keeping controlled-player and closed opponent sideboards hidden.

A paired TLA experiment measures whether these explicit `ObjectNode` columns improve held-out playing strength and wall-time efficiency against matched v1 Scene (`50dd3c8fa9`) and retained v11 controls on 64 held-out TLA deals (256 crossed games per seed pair).

**Direction (Jack Heart, 2026-12-04 steers on PR #742):** "do not hastily abandon explicit card frames from one w64l2 u400 TLA readout, and do not force a +5% overhead default on v1 either." The card-frame columns go behind a private `SceneConfig.card_frames: bool = False` (False = v1 layout with no extra Rust/Python column work; True = the 47-column layout). Sideboard disclosure stays on in both layouts as a rules-completeness fix. Both v1 and v2 checkpoints stay loadable so later GRU/Transformer/w160l8+ experiments A/B `card_frames` in one config line. At USD 0, using the stored R2 checkpoints for seeds 60903/60904, score (a) TLA held-out at u200 (v2 vs v1, each vs `native-v4`, 64 deals) and (b) zero-shot FDN held-out (`experiments/data/mtg540/pools-v1/corpus.json`, 50–64 deals) at u200 and u400 (v2 vs v1, each vs `native-v4`). Record both beside the u400 TLA readout in `experiments/reports/tla-scene-object-stats.md`, then return PR #742 to ship-review.

## Source of truth

- **Schema & column contract:** `managym/src/scene/nodes.rs` (`ObjectNode` via `columns!`, exposed via `_Scene.columns()` -> `manabot/scene/input.py::program_vocabulary()` -> `ScenePolicy.columns` `ProjectionLayer` and `SceneVocabulary` in `manabot/scene/checkpoint.py`).
- **Characteristics authorities (reused, never duplicated):**
  - Battlefield permanents: layered `Characteristics` view from `game.characteristics_many(...)`, `game.object_mana_value(perm.object)`, and `perm.counter_count(CounterKind::PlusOnePlusOne)`.
  - Stack spells: `game.object_mana_value(s.object)` (or `card.mana_value_with_x(s.x)` for pending copies), `game.object_pt(s.object)`, `card.types`, `card.is_legendary()`, and `card.keywords | game.spell_keywords(s.object, s.controller)`.
  - Announced spells (`choices.rs::announce`): chosen `face: &PrintedCharacteristics` for `power`, `toughness`, `types`, `supertypes`, `keywords`; mana value from one profile-aware `CastChoices` read shared with native cast prohibitions (CR 712.8e/702.146: a transforming back face uses the front's mana cost; modal back face and inset use the chosen cost; X applied). The face's own printed cost is wrong for disturb (review: Drogskol Armaments reads 0 while targeting and paying).
  - Pending copies: the actual copy face, not the original card's printing.
  - Disclosed live objects anywhere (`objects.rs`, `OrderLibrary`, a known library position from a remembered rank, an outside-game copy): the current appearance — `game.object_mana_value(object)`, `game.object_pt(object)` (CR 604.3 CDAs in all zones), `record.types`, `record.is_legendary()`, `record.keywords`, `game.state.object_counters`. A remembered rank that still identifies the object reads that object, never the printing (review: Suki, Kyoshi Warrior is 2 with two creatures, and the printing has no literal power; Suki is in 12 corrected-panel decks and no training main deck).
  - Known multisets with no bound appearance (`known_hand` counts, `pool`, stacked sideboard inventory): compute board-dependent characteristics from the printing and its owner through `flow/resolution.rs::printed_pt`, which shares the per-stat read with `printed_power`. Read the printing's mana value at X = 0.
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
4. **Sideboard inventory emission is gated by IR-driven `accesses_outside_game(CardDefId)` on the viewer-disclosed main deck and visible in-game objects (plus unconditional `revealed_outside_game()` and explicit offers/selections).** Corrected by the second concept review: the sideboard itself (and outside-game nodes) never counts as access — an off-color Pop Quiz left in a draft pool turned on two spurious rows.
   - **Probe evidence (`tla-frontier-c5fba4-w64.json`, `ScenePolicy(64, 4, depth=2)` on CPU, 16-decision chunk):** All 134 TLA frontier decks carry 12–19 leftover draft-pool sideboard cards (median 15 distinct printings/seat), while zero TLA cards have `Effect::Learn` or `ObjectSelector::OutsideGame`. Adding +15 sideboard nodes (viewer only) increased CPU prep+fwd+bwd from 64.84 ms to 82.25 ms (**+26.9%**); adding +30 sideboard nodes (both seats open) increased it to 116.31 ms (**+79.4%**).
   - The review accepted this gate for the interaction but not as free: concealed-printing equality (target 2) and native projection cost must be shown in Pass 1.
   - Rule: emit individual `ObjectNode`s (`zone = 0, outside = 1`) in `self.cards` for any outside-game `ObjectId` currently active in `revealed_outside_game()` or in viewer's `Decision::Learn` / `Decision::SelectCards { OutsideGame }` candidates/selected. For remaining outside-game cards (`zone_of.is_none()` and not in `self.cards`), emit stacked `ObjectNode`s (`count = N`) per distinct `CardDefId` for each `seat` where `game.decklist_known(seat, self.viewer)` is true AND either `seat`'s disclosed main deck or any visible in-game (non-outside) object has `accesses_outside_game == true`.
   - Zero card names, no card-id inputs, viewer-safe (never inspects an undisclosed deck), 0 extra nodes on TLA, full sideboard visibility at priority/mulligan/Learn for Pop Quiz and Wish (`Extrapolate the Impossible`).
   - *Passed over:* unconditional sideboard emission (costs +27–79% wall time on TLA for cards that can never enter play) or Learn-decision-only emission (fails to show sideboard Lessons at priority before casting Pop Quiz).
5. **Controlled-player Learn fixture (`test_bloodbending_learn_can_read_the_hand_but_neither_sideboard`):**
   - Under CR 100.4 / 723.5b, when `caster` (`self.viewer`) controls `controlled`'s turn and `controlled` resolves Pop Quiz, `caster` still knows `caster`'s own sideboard (already exposed in `Observation.agent_sideboard` in the same fixture: probe showed `agent_sideboard: ["It'll Quench Ya!"]`, `opp.remaining_sideboard_counts: None`), cannot see `controlled`'s sideboard (`hidden`), and cannot offer cards from either sideboard for `controlled`'s Learn.
   - Update `test_scene_learn.py:211` to assert: (a) `hidden` never appears anywhere in `scene.nodes` and both `hidden` values produce identical `SceneInput` tensors, (b) `"It'll Quench Ya!"` appears only as a viewer-owned outside-game node (`zone == 0, outside == 1, viewer_owns == 1`) with no offer edge, and (c) Learn offers remain strictly `[LearnDiscard(Gray Ogre), LearnDiscard(Island), Decline]`.
   - *Passed over:* hiding `viewer`'s own sideboard solely during opponent-owned `Decision::Learn` (breaks viewer state monotonicity between priority and Learn).
6. **Paired TLA comparison: fresh matched v1 Scene controls at base `50dd3c8fa9` + pinned retained v11 u400 controls, on a frozen deck-disjoint held-out panel, with an evaluator-local v1 input reader.**
   - **Fresh v1 controls:** retained `tla_scene_parity` v1 runs (`50903`/`50904`) predate R14 batched scoring (`92d870649`, 24–27% CPU speedup), so 2 fresh v1 seeds at `50dd3c8fa9` train beside 2 v2 seeds at `HEAD` (~$5.10 training + ~$1.50 eval). Resizing the projection changes later random initialization even with the same seed, so report each seed pair individually.
   - **Panel (corrected by concept review):** the `held_out` split label does not make a deck new to the frontier roster. Eleven of the 128 decks in `held_out_deal(0..64)` equal a `frontier.corpus().decks` entry by native `Deck.identity` (e.g. held-out pool 11 = training entry 19, identity `6f163287d49a…`), affecting deals 5, 6, 8, 15, 26, 27, 30, 35, 38, 49. Rule: build each seat's deck with the scorer's own constructor, skip a whole pair if either `Deck.identity` is in the training roster, keep original deal index, RNG seed and four crossed games, take the first 64 qualifying pairs in corpus order. Result: indices 0–73 minus those ten — 64 deals, 128 decks, 0 training matches, 30 main-deck card names absent from training main decks. Freeze this list in the experiment file and assert it. Claims stay "new decks with some new cards"; a win rate cannot establish 100% unseen-card generalization. *(Recommended direction taken headless; alternative — replacing overlapping deals with later indices at the same positions — passed over because it re-orders seeds; mark for ship-review.)*
   - **v1 scoring (superseded by the `card_frames` toggle, Pass 8):** column truncation alone did not reproduce v1 (an outside-game node moved logits 1.4e-5 and value 6.0e-4 through attention and the count-weighted critic), so Pass 2 built an evaluator-local graph rebuild. With the toggle, `card_frames=False` *is* the v1 column set, and the ordinary reader admits both layouts; the scoring job keeps only its fail-closed guard against graph changes (outside-game nodes, remembered-only joins) for 50dd3c8fa9 checkpoints. A catalog scan found no Learn/OutsideGame printing in the training roster or the corrected panel.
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
  - `manabot/scene/config.py::SceneConfig.card_frames` (default False), recorded in `scene_architecture` and checked on admission in `manabot/scene/checkpoint.py`; passed to native projection. Pre-field checkpoints infer it from recorded columns. The TLA scoring job keeps a fail-closed graph guard for 50dd3c8fa9 checkpoints.
- **Engine sharing:** one remaining-outside-game traversal used by `agent/observation.rs` and Scene; one printed-stat reader in `flow/resolution.rs` used by Scene's known-multiset nodes and native rules. `CastChoices::mana_value` serves announcement and cast prohibitions.
- **Unchanged consumers that must keep working:**
  - `manabot/infra/provenance.py` (`_Scene.columns()` fingerprints automatically), Academy Scene serving (`managym/policy.py`, `manabot/sim/policy_provider.py`), v11 checkpoints (encoding changes only for the Pass 5 spell mana value correction), `scripts/public_api.py check` (patch-clean; Scene stays private), `tests/test_package_boundaries.py`.
- **Shipped documentation (updated in `write-docs`):**
  - `docs/engine.md` (`## Experimental Scene graph` and Manifest Dread in Scene — `card_frames` default-off 20-column vs opt-in 47-column layout, sideboard disclosure in both, dual-layout checkpoint loading)
  - `managym/README.md` (Learn and outside-game disclosure across both Scene layouts)
  - `manabot/README.md` (private Torch Scene family summary, `SceneConfig(..., card_frames=True)` example, dual-layout checkpoint admission)
  - *(Note: `docs/observation-and-model.md` covers published v11 `ActorCritic` and decision memory only, not the private Scene family, so no Scene toggle section was added there.)*
- **Experiment & report:**
  - `experiments/tla_scene_object_stats.py` and `experiments/reports/tla-scene-object-stats.md`.

## Absent and error states

- **Concealed objects (`definition: None` — opponent closed hand, face-down exile not visible to viewer, unknown reference):** `power`, `toughness`, `mana_value`, `plus_one_counters`, `outside`, all 9 `CardType` flags, `is_legendary`, and all 14 evergreen keyword flags MUST be `0`.
- **Concealed face-down permanent on battlefield:** `definition: None`, `face_down = 1`, layered `power`/`toughness` (2/2, or 3/3 with a public `+1/+1` counter), `mana_value = 0`, `is_creature = 1`, all other card types `0`, `is_legendary = 0`, all 14 evergreen keywords `0` (reads layered `view`, never the underlying printing; scenes identical when the printing is swapped).
- **Non-creature cards:** `power`/`toughness` follow the characteristic, not the type — a Vehicle such as Fire Nation Warship is an artifact with a 4/4 frame and reach in hand; cards with no P/T read `0`; lands have `mana_value = 0`.
- **Empty sideboard or non-Learn match (TLA):** 0 outside-game nodes emitted; `zone = 0, outside = 1` never appears.
- **Closed opponent sideboard / controlled-player Learn:** `decklist_known(opponent, viewer)` is false -> 0 opponent sideboard nodes emitted; only `revealed_outside_game()` cards (if any) are visible to the opponent.
- **Earlier / malformed Scene checkpoints:** `read_scene_checkpoint` admits the v1 (`card_frames=False`) and 47-column (`card_frames=True`) layouts and raises `UnsupportedPolicy` naming the writer's revision for any other. The TLA scoring job fails a deal whose graph would differ from the 50dd3c8fa9 writer's.
- **Unadmitted runtime word / missing offered sideboard object:** `SceneReadError` (existing unreadable-game recovery path handles it cleanly without crashing collection).

## Operational boundary

- **Zero extra attention tokens on TLA:** median live node count per TLA decision stays identical to v1 (~51 open, ~32 closed); 0 sideboard nodes emitted when no outside-game card is present.
- **Host preparation & forward/backward overhead (with `card_frames=True`; the default-off layout must match v1):** adding 27 integer columns to `ObjectNode` (`28 -> 55` inputs to one `ProjectionLayer`) must stay within noise (target `< 5%` change on CPU 16-row chunk prep+fwd+bwd, and L4 active training time within `1.05×` of matched batched v1 Scene on the same seeds/provider). Result: CPU met; L4 missed narrowly (1.0550 / 1.0526) — recorded as a refuted prediction, not a defect to fix.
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
- The evaluator-local v1 column rebuild (`scene-v1-layout` tags in `experiments/tla_scene_object_stats.py`, `manabot/scene/rows.py`, `managym/src/scene/mod.rs`, `managym/src/scene/packed.rs`), replaced by `card_frames=False` in Pass 8.

## Passes

1–3. Projection, writer parity, paired experiment — `c70c52f7b`..`f3a22edf5`.
4. Second concept review's five targets — `a1c08464e`, `edd11456f`. The third review (`969e529f9`) found all five met.
5. Public stack mana value follows the rules in v11, text and observation JSON — `12a690d72`. The fourth review (`2700358ac`, `scratch/concept-review.html`) found both targets met at `c33d5d7bb`: Disturb reads 2 for both seats through Scene, the getter, v11 (effective 0.2, printed 0.0) and text; Exude Toxin X=1 reads 3; the exceptional capture round-trips; pinned pilot, public API and package boundaries pass.
6. Printed costs use the bound definition when it describes the occurrence — `bac8f2424`. The fifth review (`233f843e0`, `scratch/concept-review.html`) found targets 1 and 3 met: disturbed Drogskol Armaments reads mana value 2 with "no mana cost" on its definition for both seats; Exude Toxin (X=1) keeps `{X}{B}{B}` and mana value 3 before and after restore; a definition with an explicit `{0}` keeps it; `manabot-text-11`, LLM replay, pinned pilot, public API and package boundaries pass. Target 2 is unmet for unbound zero-cost occurrences.
7. The shared text formatter omits ambiguous `{0}` for manifests and their face-up copies — `d2ff7d82a`. The sixth review (`ad09b033a`, `scratch/concept-review.html`, at `5609a4d4e`) found all three Pass 7 targets met and no remaining implementation blocker. `lf compress` followed (`16fa79ba0`, `0badbfd1b`).
8. Scene defaults to the 20-column layout, reopens both checkpoint layouts, and preserves sideboard disclosure and frozen deal outcomes — `b23bb223d`. See Pass 8 in `scratch/questions.md` for the byte comparison, noisy timings, and replay results.
9. USD 0 readouts — `45e037365`. The report records 1,536 replay-verified u200 TLA games, pooled v2 vs v1 at 54.3% (95% interval 50.8–58.2). FDN was withheld by a word-coverage rule this pass invented; the seventh review (`06df9d117`, `scratch/concept-review.html`) found that rule is not the ordinary serving contract.
10. FDN zero-shot and shared printing programs — `367315d0e`. The report records both updates and seeds on the full 64-deal panel under ordinary serving. Both layouts share one host catalog and produce byte-identical CPU logits and values on the sampled FDN decisions. The default layout's object value buffers match `50dd3c8fa9` byte for byte. Packets grew by 104 bytes per chunk (64 bytes of decision metadata and 40 bytes of program tokens). CPU wall time remains unresolved on this host. The eighth review (`834a787b1`) found all three Pass 10 targets met.
11. Sync with `9b7f9d32d` (`0c1a1bfab`), v11+frames recipe error and ledger row `kept` (`f49220bd3`), Etude discovery (`f95c41e7a`). The ninth review (`da2e72c26`, `scratch/concept-review.html`, at `4ddb14fa6`) found targets 1–3 met; target 4 (mixed Scene/v11 scalar replay) passed in 86.66 s at `0c1a1bfab` and is CI-owned at head. It found two consumers that rebuild the default layout after a researcher chose frames.
12. **Next: layout-owning consumers.** Both ninth-review `Fix here` findings in one pass (~30 min, CPU fixtures only, USD 0). Teaches whether any other consumer re-derives the layout from the request instead of the checkpoint or capture.

## Review targets

Pass 12 must make true:

1. **Frontier admits either Scene layout.** `experiments/tla_frontier.py::_registration` (~:1253) compares the checkpoint's Scene decision settings (action cap, overflow, mana settings) to `SceneSpace.from_config(observation).settings` while keeping the checkpoint's own columns; v11 stays strict `space.config == observation`. `tests/eval/test_pairing_play.py::test_frontier_registers_its_checkpoint_layout` registers a 20-column and a 47-column Scene fixture plus v11, and each still rejects a changed action cap ("checkpoint observation differs from frontier protocol"). Reproduction before the fix: the stored u200 47-column checkpoint for seed 60903 is rejected at protocol cap 64.
2. **Unreadable-decision replay uses the captured layout.** The layout chosen at collection (`collector._input` at `manabot/training/rollout/collection.py:2789`) is kept in the private unreadable-attempt evidence and passed to `SceneSpace(...)` at `manabot/training/state/game_errors.py:436`, without a new field on published `GameAttempt` or shared `DecisionSettings` (`scripts/public_api.py check` passes unchanged). A test drives an error raised only when frames are on through capture, the on-disk receipt (JSON round-trip) and the ordinary replay reader, and asserts the native projection received `card_frames=True` and replay reproduced the retained error. A receipt written without the layout still replays as the default layout. Replace the fixture at `tests/training/test_scene_self_play.py:266` that raises for either value.

The scored path is unaffected (published scores used the object-stats batch callback; TLA and FDN runs reported zero unreadable games), so neither fix reopens the report.

Settled by the ninth review (`da2e72c26`): v11+frames fails at recipe admission with the `policy_input="scene"` remedy (default, both layouts, `model_copy` presets); the synced tree keeps `ObjectLki`, face permissions and cleave (Dig Up reads 1 on the stack); the ledger records frames `kept`. Settled by the eighth review (`834a787b1`, at `5098eac30`): FDN scores at u200/u400 for both seeds on 64 deals × 4 legs (768 matchups, 3,072 Command replays, nine missing word keys, USD 0); one `program_catalog()` owner across layouts with byte-identical logits/values on 128 decisions over eight checkpoints; default-layout cost stated (identical object values, +104 packet bytes per chunk, CPU time unresolved). Earlier reviews settled the projection, disclosure, checkpoint reopening and TLA readout.

Ship review owns: the `card_frames` default-off shape and inferring the flag from recorded columns for pre-field checkpoints (recommended headless; alternative — a separate Scene layout version number — passed over because the column list already identifies the layout); erroring on v11+frames rather than inferring Scene from the flag (recommended; switching families would change trunk, input and heads together); keeping the expanded private layout despite the refuted 55% / 1.05× prediction (u400 51.0% [47.7, 54.1] TLA, 49.0% [45.5, 52.1] FDN; 43.4% at equal active time; L4 1.0550× / 1.0526×) with no basis for another paid run; whether byte-identical object input suffices for the default layout or a quiet-host CPU wall-time bound is a ship condition; serving unseen FDN words with zero embeddings; the main-deck-or-visible-object inventory gate; the Void Winnower / odd-Disturb legality change and v11 observation correction (additive optional serialized field) and its forward-only reader direction (an older strict `WireStackObjectData` reader rejects a new exceptional capture); reconciliation of the provisional USD 0.41 launcher figure against the USD 15 cap.

## Deferred findings

- MTG-697 owns Scene preparation and kernel throughput; MTG-699 owns encoder scaling. Neither is needed to interpret the comparison (separate outcomes).
- Strength on all unseen cards or across new training seeds is unmeasured; a further paid run needs a new hypothesis (Drop for this Task).
- Settled launcher spend for the original u400 experiment (provisional USD 0.41) belongs with that receipt, not this pass (File Task if the launcher figure stays provisional).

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
Expected result: the default layout has 20 object columns and keeps battlefield power and toughness. The enabled layout has 47 object columns with all-zone stats. Pop Quiz and Bloodbending preserve disclosure in both layouts. Both stored checkpoint layouts reopen through the ordinary loader, and the scoring job checks the v1 writer’s graph. The public API snapshot matches.

**Experiment acceptance check (Pass 3):**
```bash
uv run etude report experiments/tla_scene_object_stats.py --source r2://manabot/jobs/tla_scene_object_stats
```
Expected result: both 400-update v2 Scene and matched v1 Scene seeds complete with zero unreadable-game aborts, all scheduled games on the frozen deck-disjoint 64-deal panel (256 games/seed pair) pass Command replay, and `experiments/reports/tla-scene-object-stats.md` reports paired held-out scores with whole-deal 95% CIs, active L4 wall-time ratios, per-row phase timings, and settled spend within the USD 15 cap.

## Done when

1. Every visible `ObjectNode` across battlefield, stack, announced spells, hand, graveyard, exile, known library, pool, and sideboard exposes accurate `mana_value`, all-zone `power`/`toughness`, all 9 CR card types, `is_legendary`, all 14 v11 evergreen keywords (verified against `Keyword::ALL[..KEYWORD_COUNT]`), and `plus_one_counters`, read from the same authority the rules use for that appearance — with zero extra attention tokens and no card-id inputs.
2. Concealed objects (closed hand backs, hidden exile, concealed face-down permanents, closed/controlled-player sideboards) leak zero stats, types, keywords, or definitions; paired hidden-printing inputs are identical.
3. Viewer-disclosed sideboard inventory is projected at priority and Learn for outside-game-capable decks (`Pop Quiz`, `Extrapolate the Impossible`), decrements on retrieval, adds zero nodes on TLA decks, and preserves controlled-player Learn isolation.
4. Stacked nodes match their unstacked expansions in logits, value, and gradients; scoring a `50dd3c8fa9` checkpoint reproduces its writer's outputs exactly (fail-closed on graph changes) while the ordinary loader refuses Scene layouts other than v1 and v2; `scripts/public_api.py check` and package boundaries pass.
5. Paired 400-update L4 training and Command-replayed evaluation on the frozen deck-disjoint 64-deal panel against matched v1 Scene (`50dd3c8fa9`), retained v11 u400, and `native-v4` are completed and recorded in `experiments/reports/tla-scene-object-stats.md` within the USD 15 cap, with all rentals verified absent.
6. `SceneConfig.card_frames` (default False) selects the v1 or 47-column `ObjectNode` layout with no card-frame work when off; sideboard disclosure works in both; v1 and v2 checkpoints both load through the ordinary reader, and consumers that seat a checkpoint (frontier registration) or replay a captured decision use the recorded layout rather than rebuilding the default.
7. The report records the u200 TLA readout and the u200/u400 FDN zero-shot scores under ordinary serving (unseen words at zero embeddings, coverage gap stated beside them) at USD 0, and PR #742 returns to ship-review.
