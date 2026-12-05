# MTG-683 open questions and assumptions

All three concept-review questions were answered headless with the review's recommendation; each is reversible and marked for `ship-review` in the plan.

- **Q1 → 1a: emit `"finish ability"` plus a `Target::StackAbility` reference from `effect_execution` and Scene.**
  Adds one hashed name (`effect_execution.rs`, `cards/token_renames.rs`). Passed over: no token (1b), where the frame doesn't say which stack row is resolving. If Pass 1 shows the pinned v11 pilot moves, bring the diff to a person (1c) instead of re-recording.

- **Q2 → 2a: keep `MATCH_STATE_HASH_VERSION = 41` and reword its comment.**
  The encoding is byte-identical for every state that never held `resolving_state_trigger`. Passed over: bumping to 42 and re-recording every receipt and fixture.

- **Q3 → 3a: clone the resolving ability first, then measure.**
  Add an abilities-only borrow only if the paired measurement is outside the 10% budget. Removing the spell clone is separate `engine-performance` work. Passed over: borrowing for all three variants.

- **Engine Budget baseline and frozen conformance receipts.** Keep the clone candidate for directed rules coverage. The paired abilities-only borrow ran the same workloads and increased worst-reply time. Bring the worst-reply overage and moved digests to `ship-review`. The pinned v11 pilot passed. See the Pass 1 measurements in the plan.
- **Scene links the choice holder to the ability's stack row.** Read the caller chain for that join so an entry replacement or spell announcement can own the prompt during ability resolution. The stack row retains its separate source link.
- **State-trigger fixtures.** Emperor Crocodile triggers when its controller has no other creatures. The Crocodile and Olivia fixtures substitute scry for the resolving instructions to keep each trigger's identity and condition intact through a choice. The still-true condition should produce a fresh occurrence before priority.
- **Freeze the Academy receipts while realigning spell capture.** The paired run found a later payment-offer change after ward counters Allies at Last. Keep the narrower semantic-kernel receipt and stage the Academy receipts for diagnosis. Pass 3 records the code paths and witnesses.

- **Concept review 2 Q1 → 1a: drop the mana receipt from the retained `SpellLki.copiable` spell.** Reversible; for `ship-review`. Passed over 1b (capture only for copy-capable triggers) and 1c (re-record Academy receipts).
- **Concept review 2 Q2 → 2a: judge the worst-reply overage after the fix from one fresh paired run, with moved games attributed.**
- **Pass 4 receipt comparison.** Review the four suspension checkpoints and the lifetime of the ward copy record. The 174 Academy Commands and their events are identical to the frozen run. The terminal hash still differs because canonical state keeps the ward capture past stack release. Keep the recorded receipts for the review.
- **Pass 4 Engine Budget.** The diagnostic reproduced every reference digest by restoring pre-existing mana retention and removing ward only while it resolved. Decide which departed spell choices future instructions can read before adopting a baseline.

- **Concept review 3 Q1 → 1a: release a departed spell's copy data when the last waiting or stacked trigger naming it leaves, in `remove_stack_ability`/`exile_stack`.** Reversible; for `ship-review`. Passed over 1b (move it onto the trigger now — belongs in MTG-625) and 1c (keep it all game and re-record every receipt).
- **Concept review 3 Q2 → 2a: re-record the frozen Academy authority and parity receipts in this PR once only the four suspended choices and two inventory rows differ, listing them.** Re-recording frozen evidence is for a person at `ship-review`; alternative 2b holds the PR.
- **Concept review 3 Q3 → 3a: adopt a new Engine Budget baseline from one paired run if every moved game is attributed to the base's dead-receipt land splitting.** For `ship-review`; alternative 3b brings the run to a person first.
- **MTG-625 brief:** added the deferred move of retained copy data onto the trigger, with no separate Task.
- **Pass 5 turn ending:** clear retained spell copy data in one sweep after discarding all waiting and stacked triggers. The ward-plus-Teach fixture forks at that point to exercise Sundial of the Infinite.
- **Pass 5 Academy receipt decision:** stage the candidate receipts and hold the frozen pins. Live seat 0 retains the resolving abilities in four decision-memory records, which changes both viewer digests through the terminal checkpoint. The rules witness and Command tape are unchanged outside the planned suspension checkpoints.
- **Pass 5 Engine Budget decision:** keep the current baseline for review. The same-host timings pass, and dropping dead payment origins accounts for step seed 30 and search seed 1. Search seeds 2 and 3 also depend on references to targets in the expired copy records.

## MTG-683 sync

Keep the MTG-683 assumptions first alongside the incoming notes from main.

- Keep this Task's plan, review page and tour on the active scratch paths.
  Main's MTG-726 versions remain at `bb1a42a139`.
- Use main's v42 hash with the resolving ability in canonical stack state.
  Regenerate the active semantic receipt from the merged catalog. Keep
  main's frozen receipts and leave Academy receipt adoption to the Pass 5
  copy-lifetime comparison.

- Sync to `5f44ebdc48` keeps the MTG-683 plan, concept review and tour on
  the active scratch paths. Main retains the HOB 2 versions. Record the
  combined semantic receipt under `hob-2-play-permissions-ability-resolution`
  and keep Academy receipt adoption in Pass 6.

# MTG-725 open questions

- **`MEDIUM` cap sizing (reversible).** Taken: `44 h / $6.00 / 8` (exact 2× of
  `22 h / $3.00 / 4`). Alternative: `40 h / $5.50 / 6`.
- **Equal-updates endpoint against shorter frozen cohorts (reversible).** Taken:
  `equal_update_target` reads the highest shared update (`u400` / `u2000`).
  Alternative: mark equal-updates missing when the control ends early.
- **Keep `tla-v3` for the 4,000-step schedule (hard to undo once `tla-v3`
  control pins exist).** Taken: keep the version, dated ledger amendment.
  Alternative: bump to `tla-v4`. For `ship-review`. Note: MTG-655's 2,000-step
  TLA+FDN champion is also titled `tla-v3` but never used the standing `settings()`.
- **Equal-time endpoint release (changes a documented rule for future trials).**
  Taken: read once the candidate is past the control end. Alternative: wait for
  run end (~13 h later on L4). For `ship-review`.

- **`tla-v3` cohort owner (outward).** Recommended: steer MTG-662 to also pin
  the `tla-v3` `MEDIUM` cohort. Alternative: a separate Task. For `ship-review`.

- The evaluator uses Etude’s saved checkpoint order for the last save at each
  update, including saves on a continuation.
- Draft publication uses `gh pr create --draft` with the installed Loopflow
  version. Its `lf publish` command marks PRs ready.

# MTG-671 open questions

- **CR 601.2g/h payment order (needs a person).** The engine offers one interleaved
  payment decision and withholds a delve exile until a graveyard-reading mana ability
  is tapped. Following the rules' order (activate mana abilities, then pay) would remove
  delve-vs-mana coupling but changes the payment action space, replay digests and
  Academy's payment panel. Taken: leave as is (2a). Alternative: file a Task to study it.
- **One read set vs. direct/characteristic split (reversible).** Taken: one read set;
  Teval + Theorix runs a ≤ generic+1 state coupled search. Revisit if `bench_steps` shows it.

- The shared read slice uses a graveyard-and-exile revision so an exile-only
  zone move refreshes a layer that counts exiled cards.
- The catalog guard checks registered definitions and their inset spells.
  Catalog registration supplies the back faces, meld results, tokens and emblems.
- The ten-Forest regression treats 155 visited states as an upper bound so a
  cheaper search can pass. Its payable and unpayable controls cover legality.
- The classifier returns `None` for settled statics. A retained static may
  have an empty read set, so the catalog guard still checks it.

## MTG-685 sync

Main retains the shared scratch paths for MTG-671. The MTG-685 plan and tour
are archived in `.lf/scratch/mtg-685-review` alongside its earlier reviews.

## MTG-716 sync

Consign uses the composable target clause from main. Its ability branch adds
an optional kind restriction, so clauses that accept either ability kind keep
their existing serialized form.

## MTG-703 sync

The Academy fixtures use main's recorded commands, which match the Hobbit
branch's commands. The combined catalog gets new conformance receipts under
`hob-batch-1-target-clauses`. The main-side receipts remain as frozen evidence.

## MTG-716 and MTG-703 sync

Mind Twist selects X cards from the targeted hand and discards them as a
batch through the random selection path used by Curse-Marring Demon and
Getaway Barrel. The Academy openings retain main's Commands, which match
the FRA branch's Commands. The active receipts use the combined catalog.
The FRA review notes are archived in `.lf/scratch/mtg-716-review`.

## MTG-706 assumptions (reversible)

- The sync at `76532034d` keeps the HOB 2 plan in the shared scratch path. The MTG-725 plan is recorded in that main commit.
- **Recruit composed as a catalog helper (no dedicated `Effect::Recruit`).** Zero HOB cards trigger on or replace "recruit" as a keyword action, and `Decision::Discard` already populates `frame.this_way` through `discard_batch(EventBinding::ThisWay, ...)`. Taken: compose `recruit()` in `managym/cards/src/hob.rs`; promote to an engine variant only if a future card references recruit events.
- **Unifying `Effect::AttachSourceTo` -> `Effect::Attach` (M5).** Taken: unify into `Effect::Attach { attachment, what }` (defaulting `attachment` to `ObjectSelector::This` with `skip_serializing_if`) and map `Effect::AttachSourceTo` -> `Effect::Attach` in `managym/src/cards/token_renames.rs`. Reversible fallback: keep the variant name `AttachSourceTo` and add optional `attachment` if any frozen pilot asserts the literal name without `token_renames.rs` resolution.
- **`Dwarven Shortsword` + token doubling.** Taken: follow `CreateTokens("token.dwarf_2_2_r", 1)` with `SelectCards` from `CreatedThisWay` (`min: 1, max: 1`) -> `Attach(This, Selected)`, which skips trivially for 1 Dwarf under `skip_trivial` and offers a complete choice when Bard creates 2 Dwarves.
- **`token.bird_soldier_4_4_w_flying` color.** Scryfall's THOB token JSON (`9ed2d2f3-e1b0-41e0-a29d-31624e5e9004`) currently has `colors: []`, while `The Eagles Are Coming!` Oracle text explicitly specifies "4/4 white Bird Soldier creature token with flying". Taken: set `Colors::from_iter([Color::White])` per Oracle text.

## MTG-582 sync

The Academy openings use main's recorded Commands, which match the VOW branch's
Commands. The Hobbit and VOW receipts use the suffix `hob-batch-1-vow-commons`.
The branch keeps its VOW plan and tour in `scratch/`.

The MTG-582 compress pass keeps the existing JSON shapes for searches and
library looks. It uses the Serde attributes on each selection domain. The
VOW reading order and handoff record stay with its plan under `scratch/`.

The FRA sync uses the shared benchmark advance helper and keeps both catalog
fixtures' entries. The refreshed receipts use the suffix
`fra-special-guests-hob-batch-1-vow-commons`.

## MTG-706 sync with VOW

The combined effect catalog has 104 variants. Bramble Armor uses the
shared attachment effect, and zone movement keeps both resumable draws
and library placement. The VOW receipts carry forward. The HOB 2 plan
refreshes combined-catalog evidence in Slice 6.

Tarmogoyf landed on main in `4433cd324`. MTG-706 covers the 41 HOB cards.

## MTG-706 slice 6 (reversible)

- Receipt suffix `hob-2-scoped-results` names the active combined catalog.
  The earlier suffixes kept growing (`fra-special-guests-hob-batch-1-vow-commons`).
- The local venv got the locked `dev` extra through
  `uv sync --extra dev --inexact --no-install-workspace`, so the editable
  engine and its installed release extension stayed in place.

## MTG-706 concept review (pass 7, reversible)

- **`equipped` representations.** Taken: cut the departed field, and the in-layer path too if the MTG-671 catalog guard would refuse an under-read static. Alternative: keep the in-layer path as an untested guard. For `ship-review`.
- **Spell division unification.** Taken: deferred as a Task to file. Alternative: wait for a second card that needs the spell-only shape.

## MTG-726 decisions after concept review 1 (reversible, taken headless)

- **Q1 → 1a:** `StaticAbility::Flashback` / `Disturb` stay as authored keywords
  expanding to a permission via `play_permission()`. Alternative: delete them
  and have authors write the permission (kickoff plan).
- **Q2 → 2b:** `CastWindow.free: bool` stays; fold to `cost: PlayCost` when a
  resolution-time cast first needs another cost.
- `play_route_code` fallbacks for new shapes: graveyard static → 7, exile
  static → 12, rather than appending codes 13+ (observed column).
- `MaxHandSize::Unlimited` absorbs both no-maximum variants.

## MTG-726 linked-exile query

- The shared query returns distinct `CardTypes` for the exact linked exile
  appearances. The predicate tests for a match and the discount counts the
  intersection. The linked-name predicate reads names through the same exile
  iterator.

## MTG-726 decisions after concept review 2 (reversible, taken headless)

- Combined offers: one offer per distinct resolved cast among unlimited/SelfCard
  routes, first admitting source named. Passed over: a fifth
  `PlayRoute::Unlimited(scope)` and splitting `PlayTerms` into admission/cast.
- Granted flashback = `LeaveStack::Exile` via `PlayTerms::flashback(cost)`.
  Passed over: `keyword` on `Effect::GrantPlay` (Option B).

## MTG-726 Pass 1 decisions

- Retain the priced obligations in the existing payment and carry stack
  departure and turn-limit use in the announced cast. Payment can remove the
  permission source without looking the terms up again.
- Compare timing, alternative-cost availability and waterbend along with the
  resolved cost, additional costs, spending and stack departure. This keeps
  routes that happen to have the same price but allow different casts.
- Forge's [MayPlay application](https://github.com/Card-Forge/forge/blob/master/forge-game/src/main/java/forge/game/staticability/StaticAbilityContinuous.java)
  passes the approving static to the card. XMage's [asThough query](https://github.com/magefree/mage/blob/master/Mage/src/main/java/mage/abilities/effects/ContinuousEffects.java)
  collects approving abilities. These paths preserve source identity and do
  not establish a precedent for merging equal offers.

## MTG-597 assumptions and choices

Settled choices and their alternatives live in the plan's "Choices taken
headless". Open for ship-review:

- **Scope widening (premise question).** Standard-set judgment (~2,840 unbuilt
  identities) moves into `review.jsonl` and the November ledgers freeze, which
  changes `card-implement.md` and `card-batch.md`. Taken because one record per
  idea; the roadmap did not say either way.
- **CLI name** `scripts/cards/coverage.py report|refresh` is cheap now and
  awkward later.

## MTG-597 implementation choices

- Kept defect-only rows for admitted cards and authored-set reports such as
  `report --set lea`. Authored sets can report test gaps using the native
  catalog. Target lists supply the membership for `--missing`.
- Kept `targets.tsv` as the work order and `--cube <list>=<path>` for cube
  imports. Sheet rows follow their hosts from the shared sheet inventory.
- Added `report --members` for per-identity audit evidence, including the
  complete paper Arena list when bulk data is supplied. `--missing` prints
  Oracle IDs so authors can find the exact review row.
- The frozen VOW ledger only covers the 41-card batch now admitted, and the
  November snapshot has no TRK ledger. Used the available cube and Standard
  reviews when they overlap. Kept blank cohort fields for the 329 unbuilt
  identities where the retained sources supplied no judgment.
- When two ledgers reviewed the same identity, the earlier target supplies
  the cohort. Kept each distinct obligation and uncertainty and ordered
  dependencies with the earlier target's entries first.
- Card authors record cross-Task blockers in the batch plan. The review row
  keeps rules judgment, and its `defects` field tracks known card bugs.
- **Sheet rows leave `targets.tsv` (revises the earlier done-when).** Concept
  review 2 recommended 19 hand-written rows with sheets derived from
  `SHEETS`, and committed membership in both report modes. Taken (1a, 2a,
  3a); alternatives in the plan's "Choices taken headless".
- **Bulk snapshot older than committed membership.** Show `dates unavailable`
  for the affected New and Reprinted cells and keep the committed identity
  counts. Refresh alone resolves the pinned sheet printing IDs.
- **Adjacent products → direct card check (revises done-when).** Concept
  review 3 recommended asking "which new Standard-legal cards are in no
  Standard list" over the bulk file and deleting `ADJACENT` and its table
  (1a). Taken for Pass 4; alternatives 1b (keep both) and 1c (as built) in
  the plan's "Choices taken headless".
- **Banned booster cards are Stage 1 work (concept review 4, 1a/2a).**
  Taken: commit `<set>-boosters.tsv` so a set closes for Limited; Vivi
  Ornitier and Cori-Steel Cutter move from Gaelaria to FIN/TDM. Alternative:
  keep bulk-only (1b) or as built (1c/2b). Roadmap silent; for ship-review.
- When the flags are unpopulated, both report modes show the committed host
  count with the unpopulated marker. A refresh drops a generated booster list
  if the supplied snapshot no longer flags its host.
- The set's `--missing` output prints shared set and main-booster cards once.
  Selecting the booster list directly still shows all its missing cards.
- The Standard gap groups each identity under its first paper set. Same-day
  printings use the first set code alphabetically. The cutoff uses Standard
  targets present in the supplied snapshot. With no target dates, the check
  has no cutoff and emits no gap lines.
- **Stale planning rows (concept review 5, 1a).** Taken: removed the seven
  rows for cards main built after the conversion; rerun `report` after the last
  sync before landing. Alternative 1b: leave them for the next VOW Task.

## MTG-726 sync

The active plan, concept review and tour stay with MTG-726. The MTG-725
versions are in their main commit. The VOW catalog and behavior tests keep
the incoming additions alongside the permission definitions and regression.

## MTG-726 Pass 2 decisions

- Hand-size adjustments add before clamping at zero. This preserves the
  previous result of `7 - 9 + 3 = 1` and the plan's net-adjustment rule.
- The v11 `no_maximum_hand_size` flag still requires a resolved unlimited
  effect and an unlimited effective maximum. Printed abilities remain in the
  card program, as the existing static hand-count witness expects.

## MTG-726 Pass 3 decisions

- Shared play scopes and linked-exile terms retire the old combined program
  tokens. Like-for-like duration and mana-value names carry their learned
  vectors forward. The numeric hand-size modifier supplies the vector for
  `MaxHandSize` in both the program and the effect-name table.
- Canonical match-state hash version 42 covers the new permission and
  announcement serialization. The new receipts use the `play-permissions`
  suffix.
- The pinned pilot replayed before recording. The declared vocabulary update
  changes only the recording's reason and revision.

## MTG-726 Pass 4 decisions

- The permission-heavy run uses 100 seeds and one basic land of each color
  after the opening decisions, so expensive permission sources enter play.
  All 12 route codes occurred in the resulting offers.
- Keep the exact label comparison to the original base. Use the synced
  base as a second control to attribute label changes from the VOW sync.

## MTG-726 decisions after concept review 3 (reversible, taken headless)

- **Q1 → 1a:** add `PlayCost::OwnManaCost` and `is_alternative()`; the four
  granted-flashback cards author it and legality stops reading `LeaveStack::Exile`
  for "is this an alternative cost". Passed over: keep the departure inference
  until jump-start lands. Adds one program token inside the declared pilot break.
- **Q2 → 2a:** resolve each route's permission once per offer in this Task
  (`Arc<StaticPlay>`, scope-only accessor). Passed over: only if CI's Engine
  Budget fails.

## MTG-597 compression

A selected authored set includes linked defects for its eligible definitions,
including cards outside the visible membership lists. This follows the same
selection rule as its untested-card and leftover-review problems.

## MTG-597 draft publication

- The installed `lf` lacks `lf pr publish` and its `lf publish` creates ready
  PRs. Use `gh pr create --draft` after `lf sync`.
- The final verifier passed 22 Rust catalog tests and 247 Python tests. The
  December 4 snapshot reproduced all 42 lists and showed zero new Standard
  identities outside the targets. Reconciliation found all 517 FDN ledger
  identities admitted and all obligations retained for the 121 unbuilt HOB
  entries. Each live set list omits the five basic lands in its ledger.

## MTG-706 sync with the coverage audit

The shared plan, concept review and tour describe HOB 2. The coverage audit's
versions are in main commit `8936514ea`. The November HOB ledger stays frozen at
that revision. The live audit removes the 36 HOB 2 judgments backed by directed
tests and keeps the five that still need them. The old ledger cites a
Goblin-town Flunkies test for Down, Down to Goblin-town, so that Saga's
obligation remains open.

## MTG-706 performance comparison

Use the Task's synchronized merge base `8936514ea0` for the budget comparison.
The earlier revision at the top of the plan dates the card audit. For the two
trigger-order searches, include size 12 because their size-4 rollouts can
finish choosing the trigger order within the four-step horizon.

For HOB CPU sampling, use the size-16 boards, three replies and a
16-world, four-rollout search so the short checkpoints yield samples.
Keep the four-step horizon. The four-world stock replies remain the
instruction and digest comparison.

## MTG-689 sync

Main's VOW notes keep their paths. The CUDA compile plan, questions and tour
are archived in `mtg-689-review/`. CUDA compilation applies to v11 policies.
The benchmark pins the measured 2,000-update schedule while the standing TLA
recipe adopts 4,000 updates.
This sync target predates PR #736. The later landing of PR #736 or #738
owns enabling compile in `load_evaluator` and recording it in
`InferenceExecution`.

The installed Academy smoke test reproduced HTTP 500 with FastAPI 0.165.1
and OpenTelemetry 1.46. Disable FastAPI's OpenTelemetry log integration in
Academy while keeping the existing local logging and supported dependency range.

For the HOB draw queue, keep each owed draw in player order. A FIFO queue
preserves the existing serialized sequence and lets each completed batch
hand the remaining draws directly to its successor.

## MTG-706 draft publication

Use `gh pr create --draft` after `lf sync`. The installed Loopflow publisher
creates ready PRs and the older `lf pr publish` promotes drafts.

## MTG-706 ship-review (headless)

- Advanced to delivery as built (PR #757). Filed follow-up Task `733c11`
  (`task_733c11bb70094bb0a28e1c5104824783`, `engine` wave, pending Linear sync
  via `lf task sync 733c11`) to retire `PrintedCharacteristics.division` and
  `target_shares`.
- Open questions Q1–Q3 remain on `.lf/scratch/ship-review.page.html`:
  (1) keeping the in-layer `CardPredicate.equipped` guard,
  (2) Dáin Ironfoot + Bard using one reflexive trigger per CR 603.12, and
  (3) leaving the five untested composing HOB 2 cards tracked in `review.jsonl`
  for `MTG-727`.

## MTG-726 sync with MTG-597

The shared plan, concept review and tour describe MTG-726. The MTG-597
versions are in main commit `8936514ea`. This sync brings in the coverage
audit and its review records without changing the engine catalog or
conformance receipts.

## MTG-726 Pass 5 decisions

- The permission board adds Omnipresence beside Omniscience and Iroh beside
  printed flashback so it exercises equal offers in hand and graveyard. It
  also keeps Vizier's library-top play and Muldrotha's per-type offers.
- `OwnManaCost` has no predecessor token. The four updated definitions move
  the catalog digest within the declared pilot vocabulary change. The active
  Academy and conformance receipts replay against that catalog.

## Concept review 4 (realign pass 3)

- Finding 1 (carry one resolved permission view through pricing): took 1a,
  leave it until the first non-mana `PlayCost`. Alternative 1b collapses the
  four wrapper pairs now at the cost of a lifetime through payment, preview,
  Scene and observation. Recorded under the plan's Deferred findings for
  ship-review.

## MTG-726 compression

Keep the selected priority cast as the value passed to preview and target
selection. A resolving instruction already owns a `CastOffer` and can build
its choices directly. This removes `CastAuthority` without carrying a
borrowed permission through payment.

## MTG-726 draft publication

Use GitHub's draft option after `lf sync`. The installed app's `lf publish`
publishes ready PRs, and the older `lf pr publish` also marks drafts ready.

## MTG-726 Engine Budget repair

Keep the 10% budget and its reference. In run 47415530426 at `c413de4720`,
all four digests matched. The worst reply was 1.514 s against a 1.510 s
limit. Both candidate samples used more process CPU time than either
reference sample. Reuse the priority scan's evaluated play rules and check
the selected face once across its routes.

All 20 directed debug tests passed. The local release search run matched
all three full score digests, 22,784 simulations and zero caps against the
reference and the failed CI run. On the M4 Max a single run of the fix retired
656,998,760,765 instructions against 647,709,560,817 for the budget reference
(+1.43%). The same-runner CI comparison decides the timing gate.

## MTG-677 sync

CUDA v11 compilation stays scoped to registered checkpoint evaluation. Academy
and sweep forwards keep the eager execution measured in the search report.
Main's QA page keeps its path. The search QA source moves to
`scratch/search-sweep-qa.page.html` beside its screenshots.

Keep both vector readers during the credit-assignment sync. Search reads
terminal winners through `winner_indices`, and credit assignment reads live
decision counters through `_acting_player_clocks`.

## MTG-706 integration repair

Use six fixed card programs ending around the GRU's 64-step boundaries for
gradient parity. The live catalog binding has its own test. The former
full-catalog width-64 case took 54.98 seconds locally and hit CI's five-minute
limit in backward on `e294a60cff`.

## MTG-741 assumptions and choices

- **`WHOLE_SET_BOOSTERS = {"fra"}` in `scripts/cards/limited_sheets.py::main_booster`, no promo clause (concept review 1a, taken headless; for ship-review).** Passed over: the planned `UNFLAGGED_BOOSTER_SETS` with a `not promo` clause, whose name collides with "unflagged means no index" and whose clause selects nothing.
- **Per-sheet `indexed_in_boosters` switch (concept review 2a, taken headless).** File a separate Task to delete it; folding it in (2b) would change `dft`/`tdm`/`eoe`/`ecl`/`spm` pools, outside this Task.
- **Select `fra-spg` by `released_at="2026-10-02"` with no new JSONL fixture (reversible, for ship-review).** `set:spg` + `released_at == "2026-10-02"` uniquely matches all 10 FRA Play Booster Special Guests (CN 159–168) on Scryfall and already backs `.lf/wave/coverage/targets/fra-spg.tsv`. Passed over: adding a duplicate `managym/cards/tests/fixtures/fra-spg-bonus-sheet.jsonl`.
- Scope the printing refresh to the FRA memberships. The December 4 snapshot
  adds 28 unrelated memberships and changes reprint metadata under both
  generator versions. Keep those changes for a separate catalog refresh.
- The Rust catalog test checks exact FRA membership. The Python test uses
  the public format to count 295 cards, admit a pool-backed deck containing
  Ajani Resolute and Necrodominance, and reject Force of Negation.
- Headless ship-review kept `WHOLE_SET_BOOSTERS = {"fra"}`, the `2026-10-02`
  release-date selector for `fra-spg`, and the FRA-scoped `boosters.tsv` diff
  unchanged, left `LimitedSheet.indexed_in_boosters` removal and the 28-row
  Scryfall snapshot drift with MTG-729 (no duplicate Task filed), and advanced
  to delivery; Questions 1–2 remain open in the review page at `cb74d9db58`.

## MTG-706 sync with FRA boosters

The shared plan, concept review, ship review and tour stay with HOB 2. The
FRA versions remain in main commit `cb74d9db58`. FRA booster membership
lives outside card definition digests, so the existing HOB 2 receipts apply.

## MTG-726 sync with MTG-741

Keep the MTG-726 plan, concept review, QA pages and tour at their working
paths. The FRA versions are in main commit `cb74d9db58`, along with the
Limited booster index. Booster membership is printing metadata outside the
card definition digests.

## MTG-683 concept review 4

- **Q1 → 1a (headless, for `ship-review`):** re-record the frozen Academy authority and parity receipts in this PR against the three-part list (4 suspended choices, 2 inventory rows, 4 decision-memory records 23/27/32/39 naming the resolving ability). Passed over 1b (filter the resolving object out of decision memory) and 1c (hold the PR).
- **Q2 → 2a (headless, for `ship-review`):** adopt this PR's own Engine Budget CI run as the reference with the reason "expired spell copy records no longer distinguish their payments and targets". Passed over 2b (bring the CI comparison to a person first).
- **Pass 6 receipt recording.** Reuse the active Academy receipt paths and
  regenerate from the synced catalog. The older staged receipts supply the
  expected changes, and the frozen receipts at `5f44ebdc48` supply the control
  with the same catalog identities.

## MTG-706 sync with play permissions

Keep the HOB 2 plan, concept review and tour at their shared paths. The
MTG-726 versions are in main commit `bb1a42a139`. Eruth retains its draw
replacement behavior and uses the shared `PlayDuration`. Record the combined
catalog under `hob-2-play-permissions` using the incoming hash contract,
preserve main's receipts, and remove the superseded HOB-only receipts.

## MTG-696 evaluator recovery

The Mini reboot cleared the launch checkout in /tmp. Resume the original deal
schedule from the clean launch commit in ~/src/manabot-mtg696-eval on mini-heart,
using one Metal worker and the existing Etude records in R2. The retained Mini
track directory and R2 still contain the pre-reboot results.

The first resumed worker peaked at 10.4 GiB while a second experiment used
10.4 GiB on the 16 GiB Mini. Etude saved the pass on SIGTERM. Limit reusable
MLX buffers in this experiment's Metal worker to 128 MiB for the remaining
deals. The allocator setting lives in the evaluation venv, outside the tracked source.

Use Etude’s latest completed record per deal for the reported score. Preserve
the original and later scores together for the 216 two-epoch endpoint deals
repeated before abandoned local records were recovered (Etude Task a3689f).

- Headless experiment-review (2026-12-04, pass 1) advanced MTG-696 without a
  human reply. The report answers its question in plain words up front, is
  labeled exploratory (one seed, shared L40S), and keeps the incumbent
  (1 epoch, baseline rate) on the evidence. Ledger rows 85–87 mark two epochs
  as inconclusive and four epochs and 3×–4× rates as rejected. Jack Heart has
  not reviewed this. Ship-review should check whether "rejected" is too strong
  for the one-seed 4× arm, which stopped at u107 after an OOM.

## MTG-698 sync

Keep the MTG-698 review files in `scratch/`. Append the Scene result after
main's new ledger rows, preserving the existing row order.

## MTG-683 compress

Share the saved-caller walk between v11, Scene and hidden-card sampling.
Keep trigger-owned spell copy data in MTG-625 as planned. This pass moves
the departing spell’s choices into its existing last-known record.

## QA (2026-12-04)

- Academy History writes "<source>'s trigger resolved" when an ability starts
  resolving (`presentation_resolving`), so a paused ability now reads as
  resolved while it is still listed on the stack as "resolves next". Spells
  already did this. Left unchanged because it alters History presentation;
  ship-review decides whether to file it (wording "resolving", or emit the line
  at the final step).

## MTG-683 publication

Use the paired [Engine Budget run](https://github.com/loopflowstudio/manabot/actions/runs/47462060668)
for ship review. Head `a4cecfce85` met the 10% timing budget and reproduced
the four moved digests and one additional step from Pass 5. Subsequent
changes update the Fabled Passage and text retarget tests for the visible
resolving ability. Baseline adoption remains a ship-review decision.

## MTG-683 ship-review (headless)

- Advanced PR #761 to delivery. Adopted the Engine Budget baseline from paired
  CI run `47462060668` (`a4cecfce85`, recorded in `46e8146261`) with reason
  "expired spell copy records no longer distinguish their payments and targets":
  timings were -6.14% steps/s, +6.51% search total, and +2.48% worst reply
  against Dec 3's `7b6a7834c`, of which `main` (`31a2adc5c3`, run
  `47459917320`) already accounted for -5.00% steps/s and +4.38% search total;
  all five digest/count deltas are 100% attributed to releasing expired copy
  records.
- Kept settled headless defaults: v11 `"finish ability"` + Scene `Ability`
  link, three-part Academy authority/parity receipt re-recording (including
  decision memory), unchanged `MATCH_STATE_HASH_VERSION = 42`, and cloning
  resolving abilities in `resolve_top_of_stack`.
- Filed two follow-up Tasks locally (pending Linear sync): `c37618`
  (`academy` wave: show resolving spells/abilities as in-progress in History
  and stack rail; sync via `lf task sync c37618`) and `85e835` (`engine` wave,
  run with `--graph engine-performance`: measure borrowing `StackObject` across
  all three variants in `resolve_top_of_stack`; sync via `lf task sync 85e835`).
  Left moving `Arc<CopiableSpell>` onto triggers with `MTG-625`.
- Questions 1–4 remain open for confirmation or reversal on
  `.lf/scratch/ship-review.page.html`.
