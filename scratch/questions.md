# Open questions (MTG-578)

Slice 5 choices, each reversible:

- Bloodvial Purveyor's "Blood token defending player controls" counts the
  Blood tokens of the attacking player's opponents. The engine plays exactly
  two players (`setup.rs`), where the defending player is the nonactive
  player (CR 506.2). A multiplayer engine would need a defending-player scope.
- Voldaren Bloodcaster's "Whenever you create a Blood token" is a Blood token
  entering under your control: a token comes into being only by entering
  (CR 111.1) and cannot re-enter.
- Bloodcaster's "this creature or another nontoken creature you control dies"
  is two death triggers (`This`, and another nontoken creature), so a token
  copy of Bloodcaster still bleeds.

Slice 6 choices, each reversible:

- Skulking Killer's "if that opponent controls no other creatures" counts
  creatures your opponents control other than the target; with two players
  that opponent is the only one.
- `token.insect_1_1_g` takes the first plain 1/1 green Insect token printing
  on Scryfall (`p03`, aa47df37…), not VOW's own token printing.
- Old Rutstein's land-creature case (Treasure and Insect) is covered by the
  composition (independent `CardsThisWayMatch` checks) but not tested: no land
  creature card is defined yet.

Concept-review choices (realign, decision pass 1), each reversible:

- Remaining sacrifice count rides the continuation fact counter payments use
  for their remainder, not a new sacrifice-specific field.
- Markov Retribution keeps its enumeration order and filters modes by a
  first-witness distinct-target completeness check.
- State-trigger timing within one resolution, announced-X target bounds and
  damage-trigger role binding are deferred (plan, Deferred findings).

Sync choices:

- Kept main's Academy fixture scenarios and replayed their recorded commands
  against the merged engine to refresh the derived fields.
- Circle's linked name check composes through `SourceRelation`. The two-Circle
  regression stays in Pass 7.
- Granted state triggers use main's inline program and separate intervening-if
  condition. Inherited grants carry their slot index through placement.

Pass 7 choices, each reversible:

- R3: the defender question checks the entering object with the same
  look-ahead entry replacements use (`entry_matches_predicate`, creature);
  installation checks the installed permanent's effective view. A static
  animation (March of the Machines style) can make the two differ; then the
  permanent enters outside combat. No card here does that.
- R5: a `Reveal { Selected }` publishes a library position only when the
  selection looked at one card (`selected` of one, nothing unselected).
  `LibraryTop` reveals keep their positions.
- R5's test injects a look-at-two ability into `cards/tests/cards/vow.rs`
  beside Runo rather than opening the rules test root.
- R6: the remaining count is the announcement frame's `mode` (as a multi-tap
  cost) plus a text-only summary line; no new execution field, so no
  vocabulary change. `reserved_sacrifice` keeps its first-object contract;
  the receipt text lists every reserved object.
- R7: Blood makers call `Effect::create_tokens(BLOOD, n)` with one `BLOOD`
  key constant.

Realign after concept review 2 (decision pass 2):

- Superseded Pass 7 choices: R3 (offer vs installation may differ under a static
  animation) and R5 (one-card selection pins a position) and R6 (remainder in
  `mode`) are reversed in Pass 8 as N4, N1, N3.
- Olivia's CR 603.8 timing stays deferred to its own Task (review 2 asked for
  it here); alternative was folding an engine-wide trigger-timing change into a
  card Task. Marked for ship-review.

Sync onto main at `b3c40ef4d`:

- Kept main's Academy fixture scenarios and replayed their same Commands.
  The combined conformance receipt has its own file.
- VOW's life-gain conditions use main's turn-history counter. Its unrestricted
  discard costs use the default card predicate.
- Kept the multi-sacrifice text in main's shared payment projection. The
  independent policy fact and prompt changes remain in Pass 8.

Pass 8 choices, each reversible:

- N3: the sacrifice remainder is an effect-execution fact (`sacrifices remaining`,
  beside `counters remaining`) rather than a new relation column, so no layout
  change. Multi-tap costs keep their pre-existing count in `mode`; moving them
  would change what stored pilots read.
- N1: only a selection whose pool is exactly one inspected top card
  (`LibraryTop` of one) positions a later `Reveal { Selected }`.
- N2: booster rows come from Scryfall search of each card's Oracle ID
  (booster flag, set type), the same rule as `refresh_printings.py`, instead of
  the full bulk download.
- N5: `WasCreated` is a trigger wrapper (like `WasCast`) over the entry
  trigger: the entering object has no origin zone and is a token.

Pass 9 choices, each reversible:

- N4: the prospective view clones the game and commits the entry there
  (only for an attacking entry during combat, so the clone is rare). Other
  entry replacements still read `entry_matches_predicate` (printed face plus
  entry choices); moving them onto the clone view is outside this Task.

Realign after concept review 3 (decision pass 3):

- Pass 9's N4 note (other entry replacements keep the printed face) is
  reversed as M1: one prospective view serves all replacement filters.
  If the clone is too costly on `bench_steps`, swap it for a hypothetical
  installed-row layer evaluation rather than splitting off a Task.

Sync onto main at `04607e84c`:

- Deadly Dancer uses main's `Transforms` condition on its back face with no
  extra face predicate. Main processes the transform before another
  instruction can change the face again.
- Kept main's Academy fixture Commands and re-recorded their derived fields.
  The combined conformance receipts use the `cr-effects-fra-vow-blood` suffix.

Pass 10 choices, each reversible:

- M1: `ProspectiveEntry` (proposed_event.rs) is the one CR 614.12 view. A
  discovery round builds one per entering object; it commits the entry on a
  clone only when a filter (land-type overwrite, entry counters, enters-tapped
  static, other-you-control copy/counter replacement) or the defender question
  asks. Every round rebuilds it from the current entry, so an applied copy or
  face choice is seen by the next round. Its predicate asker is the
  replacement's source (all callers were `Asker::Source`).
- M1 cost: no local release `bench_steps` before/after; the Engine Budget CI
  check compares candidate and reference on one runner (timing and digest).
- M2: Academy's prompt line no longer scrapes the sacrifice count; the Rail
  instruction carries it. Pending line reads "N still to sacrifice."

Realign after concept review 4 (decision pass 4):

- P1 lands with an injected `All`-scoped ability-loss test in `tla.rs` beside
  Zhao rather than waiting for a printed Humility-style card.
- P1 gates the view on a `removes_abilities` board flag instead of matching
  each overwrite's predicate (alternative: one predicate list per way of losing
  abilities; passed over because the view already orders them by layer and
  timestamp).

Pass 11 choices, each reversible:

- The entry-copy decision (`choose_entry_copy`) looks its bound replacement up
  by index on the entering face rather than rebuilding a view: the offer
  already established the replacement exists, so no clone is needed there.
- `removes_abilities` counts any Type/Ability-layer plan with an ability loss
  or land-type overwrite over a predicate scope (not `This`, `Attached`,
  `SpellsYouControl`), whose condition holds; overestimating only costs a clone.

Card-perf measurement choices:

- Use the Task checkout base `83833e827`, the shared source in the most recent sync, for the same-machine comparison.
- In the Blood payment fixture, tap every other Blood. Both tapped and untapped Blood can pay the sacrifice cost, and the two classes leave the payment decisions visible with trivial skipping on.
- For Olivia's accumulated reanimations, install her printed grant on each creature during setup. For Authority, return the entire graveyard in one Rise of the Dark Realms resolution. These choices isolate the board and the entry batch from the turns needed to assemble them.

Engine-measure fixture choices

- To price Olivia's grants separately from her board, leave every Aura attached and omit only the granted state triggers. Measure both the native game step and the step returning an observation.
- For Forebear, keep the graveyard size fixed by replacing extra copies with Gray Ogres. For Estate, keep both mana abilities and give the Blood activation the exact price for the initial Vampire count. The cast measurement ends at its payment decision.

Entry profiling pass

- The replacement and defender questions use the same layer evaluator at different times. Authority counts the existing battlefield. Krothuss needs the creature type on arrival so its eighth Airship can attack a chosen defender. The proposed permanent occupies one temporary layer slot and the game keeps the original zones.
- Measure the unchanged Ogre operation with the same macOS instruction counter around each of the three release forks. The permanent test asserts the tapped arrivals and the ordering offers outside the timed operation.

Sacrifice feasibility measurement

- Use the previous pass's final Steps, Search and eight-state measurements as the baseline. Only scratch notes changed between its measured engine and this pass. The two-state comparison uses its saved release probe and the same arguments in both arms.
- Give three Blood tokens different charge counter counts for the payment test. This keeps every ordered pair individually selectable so the test can check which objects the stack receipt records.

Estate discount measurement

- Use the prior pass's release binary, eight-state results, Steps and Search as the baseline. The only intervening commit edits scratch notes. Count scans in a separate probe so tracing adds no instructions to the measured cast.
- Keep discount counts with the existing per-controller battlefield totals, allocated on demand. An inline map exceeded the engine's compile-time cache size limit. Clear discounts on every revision because predicates can read tapped state and counters independently of the raw layer board.
- Share immutable totals with search forks. Copying the populated table added 415 bytes per Estate fork at every measured size.

Olivia state-trigger measurement

- Use High-Society Hunter's draw trigger to pause play while the controller orders the Ogre's exile trigger. Fork at that choice, then return the Ogre to hand on one fork to distinguish the captured appearance from the physical card.
- Compare the native game step and the step returning the viewer's observation separately on the same Blood Fountain resolution. Count source snapshots in a separate trace so its instrumentation does not enter either instruction measurement.

Performance review pass 2

- Use the Task's most recent sync as the curated base. Extend the existing Dominating Vampire resolution to 32 copies per side to distinguish its growth from fixed per-step costs. A fixed limit of N + 1 is an equivalent control only at that fixture's first target choice.

Dominating Vampire and Steps attribution

- Measure the printed trigger against the preceding pass’s printed trigger at the same resolution checkpoint. Check its Vampire count separately from instruction timing.
- Use the first 64 default Steps seeds to locate the excess, then check the implicated scopes on all 512 seeds. Run one instruction probe at a time and compare the complete ordered action-count and choice tape. Use separate uninstrumented Steps and Search-64 runs for the budget comparison.

Performance review pass 3

- Reuse the last synced base and the unchanged 512-game tape for the allocator comparison. Treat page statistics as process totals. A sampled allocation site is a place to measure, and attributing the excess to that site requires a per-caller count.

Printed rules-text measurement

- The catalog control restores the base VOW cards, tokens and printing tables on the candidate engine. Compare its page requests on the curated action tape. Use the full catalog for every acceptance measurement.
- Keep printed rules text on the face as an immutable shared string. A retained observation owns a reference to the face text it showed, including generated text and text read from historical JSON.

Compression decisions

- The firing pass can retain a slot in the captured list of granted abilities. Layer finalization only reprices activated abilities, so the grant order in last-known information is the same as the order used to match the trigger. The pending occurrence keeps its existing ability index.
- Old Rutstein’s mill test uses one table for Forest, Llanowar Elves, Lightning Bolt and Dryad Arbor. Every row checks the exact milled card and all three token counts.

Publication sync

- Keep main's unified payment choices, entry payments and copy effects. Use
  the VOW sacrifice feasibility scan for both announced offers and validation.
- Use VOW's prospective entry row with main's shared EffectValue evaluator.
  Bloodsworn Knight counts matching graveyard cards through ZoneMatching.
- Keep main's Academy Command traces and refresh their derived fields. Give
  combined FRA and VOW conformance evidence its own receipt filenames.

Day/night sync

- Keep main's VOW catalog order and append the Blood batch. Both batches
  create the same green 1/1 Insect, so share main's token printing.
- Keep main's transform authority and match Blood triggers against it.
  Replay main's Academy fixture Commands and give the combined catalog
  its own conformance receipts.
