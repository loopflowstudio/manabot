# MTG-577 open choices (Slice 1)

- Day/night lives on `TurnState::day_night` (with `previous_turn_spells`),
  not a new `GameState` field: the turn state is already hashed, cloned and
  walked, and the count is recorded only once it is day or night or a
  permanent is phased out (one could phase in before the untap check), so
  games without daybound keep their canonical hashes. Reversible.
- `GameEvent::DayNightChanged { from, to }` (Slice 6, steer) is emitted by
  `set_day_night` before any permanent turns over. Academy tells it as the
  `day_night` presentation kind (`to: "day" | "night"`, a plain string like
  `TurnView.day_night`). It stays out of observation `events` and policy
  history: the change is already in the player columns and `turn.day_night`,
  and LLM text reads that state ("It is night.") because `render` rejects any
  event increment. Becoming day from neither is told too; only the
  `DayNightChanges` trigger ignores it.
- `TransformCause` lives in `flow::zones` beside `transform_permanent`; there
  is no third cause yet ("entering back face up" is no transform, CR
  712.14a, and never asks `can_transform`).
- "Enters transformed at night" is chosen in `zone_move_proposal` and again
  after an entry-copy choice (`Game::night_entry_face`), so replacements see
  the face that enters (Slice 8).
- Day/night reconciliation (`sync_day_night`) runs at every stabilization and
  right after phasing in the untap step: at neither, any daybound permanent
  makes it day, else any nightbound one makes it night (Slice 8).
- `DayNight` stays `Day`/`Night` in serde (learning tokens, rules JSON); the
  experience wire uses a lowercase schema-only `DayNightWire` and a serde
  `with` module in `experience.rs` rather than renaming the native enum.
- Volatile Arsonist: three empty clauses, then one `Simultaneously` over
  `ClauseTarget(0..3)` (Drakuseth precedent) (Slice 9).
- `DayNight` serializes as `Day`/`Night` (learning tokens, rules JSON); the
  observation/Python wire name is lowercase via `DayNight::name`.
- VOW has no set ledger under `.lf/wave/coverage/research/standard-2026-11/sets/`
  (not a Standard set); none written.
- Revealing Eye: `RevealHandDiscardChosen { optional: true }` + `if_you_do`, not a SelectCards over the opponent's hand; the discard now binds `EventBinding::Moved` for every user (Duress, Pilfer, etc. have no follow-up reading it).
- Wildsong Howler "enters or transforms into" is two triggered abilities with the same effects; no event is both.
- `PlaysExiledWithThis` matches links whose ability set is the source's current printed face (`Game::printed_ability_set`); a trigger granted by a Layer-6 effect would not pair with a linked exile. No installed card grants it.
- Graveyard-exile cost exiles each chosen card immediately (like forage's graveyard branch) and is offered only while the mana still owed is payable, so a committed payment never strands.
- Slice 5: `cards_discarded` pushed `Game` 8 bytes past its 5248 inline ceiling; `Game::card_capture` (opt-in recording, ~150 bytes inline) is now `Option<Box<CardCapture>>` instead of raising the ceiling.
- Odious Witch's "defending player" is `PlayerSelector::EachOpponent` (two players; planeswalker attacks still have the opponent as defending player). No `DefendingPlayer` selector exists; add one with a multiplayer world.
- "Another Wolf or Werewolf" is `Condition::compare(each_other_you_control(..).count(), Ge, 1)`: `Each`'s `except: This` leaves the source out by identity. Once the source has left the battlefield nothing is excluded (Packsong Pup's intervening-if then has nothing to put a counter on).

## Overturned by the concept review (540a6e887); see plan Slices 8–9
- Day/night at entry only → reconcile on every effective-keyword change.
- Arsonist sequential damage clauses → one damage batch.
- Graveyard-exile cost moving each card at once → reserve, then one batch.
- `PlaysExiledWithThis` on the current printed set → the firing ability's linked set.
- Slice 9: reserved graveyard exiles stay on the receipt under their
  graveyard ids (like reserved sacrifices); the receipt projection labels
  them "exiled" before they move, with `cards to exile remaining` beside it.
  Delve candidates do not exclude forage-reserved cards (no installed card
  has both).
- Slice 9: the graveyard-exile cost no longer excludes its own source; a
  predicate says "other" when a card needs it.
- Slice 10: decision-history `DecisionContext.day_night` is recorded (JSON,
  replay, forks, LLM text `time: day|night`, printed only once set) but not
  encoded in the `decision_records` rows. The current observation already
  carries day/night (player columns, `turn.day_night`), memory records hold
  no other global turn state, and a new record feature would change the
  memory model's input width for stored memory checkpoints. Revisit if a
  memory-model study needs past day/night per choice.

## Overturned by the second concept review (2915ccbb4); see plan Slices 11–12
- Day/night reconciled only at stabilization → also at each event-batch
  boundary and before suspending an instruction (F1).
- Night entry face from printed keywords → from prospective characteristics (F2).
- Decision-history day/night kept out of `decision_records` → appended named
  columns for fresh memory-enabled models, old widths unchanged (F6).
- `GraveyardExileCost` excluding nothing but filtering stale reservations →
  stale reservation invalidates the payment (F5).

## Slice 11 choices
- F1: `sync_day_night` reads `LayerBoard::day_night_bound` (phased-in
  permanents whose layered keywords include daybound/nightbound), so the
  board's revision invalidation decides when it is rescanned; no printed-card
  shortcut. `settle_day_night` runs after each event batch, before each
  instruction of a resolution, and before `FrameCompletion::Decision`
  suspends; it matches only when something changed. `Effect::SetDayNight`
  matches its transformations right away so a later instruction turning
  them back cannot erase the trigger. Cost on bound-free boards not yet
  measured (deferred to card-perf).
- F2: entering-face ability loss is read from layer-6 statics recorded on
  the board like land-type overwrites (`LayerBoard::daybound_losses`,
  `EntryCoverage`), matched through `entry_matches_predicate` under the
  prospective controller. Grants of daybound to entering cards are not
  modeled (no installed card grants it).
- F3b: the turn number is the record that a turn ended (only `advance_step`
  increments it), so `check_day_night_at_untap` skips turn 1; no new field,
  old states read unchanged.
- F4: `DealDamageToPlayer` now binds `EventBinding::Damage` too, so every
  damage verb clears `damaged`/excess through one binding.
- `TransformCause::DayNight` is still unused by the engine (day/night calls
  `commit_transform`); kept because `can_transform` documents the rule.

## Slice 12 choices
- F5: `graveyard_payers(player, spell)` is the one set delve, forage, the
  coupled payer and `cost_after_delve` read; it leaves out cards the pending
  payment of that spell already chose. Graveyard-exile activation costs read
  `graveyard_exile_matches`, which leaves out a card source whose own cost
  moves it (exile, discard, return, sacrifice) and reserved cards; admission
  counts the same set. `count: 0` owes nothing (no component pushed).
- F5: a stale reservation fails `complete_announced_payment` with an
  `AgentError` like a departed grantor does; no installed mana ability can
  move a reserved graveyard card mid-payment, so there is no rewind.
- F5: forage card offers still check mana feasibility with every unreserved
  card counted for delve, so a forage+delve spell whose {1} only delve can pay
  is not admitted at all (admission reads mana alone). Not changed.
- F5: "X, chosen for exile[ toward]" while a reserved card is still in the
  graveyard, like "sacrificed when the payment completes".
- F6: `decision_records` appends `day` and `night` flag columns (74, 75).
  The record featurizer appends them only when the policy's saved
  `decision_records` prefix reaches them (`records_day_night`, from
  `Layout.widths`), and `Dimensions.memory_record` sizes the record map
  (38 or 40), so stored memory checkpoints build and read as before.
  Memory archives with 74-column records restore with both flags zero.
- F7b (keyword spellings from `keywords!`) is not built in this pass; it is
  a refactor with no behavior change and needs its own extension rebuild.

## Sync onto main

- Prospective daybound loss uses the same source-relative predicate context
  as land-type overwrites. Keep the static's source and layer-time controller
  in its entry coverage. The VOW entry test varies the source's chosen color
  and controller.
- Use main's Academy fixture positions and replay their Commands on the merged
  engine to refresh derived fields. The release check in Slice 13 owns the
  conformance re-recording for the merged catalog.
- Slice 15: capture history keeps `PublicHistory.version` 1 and adds kind 6
  (DayNight, amount 0 day / 1 night) rather than a new history version; the
  text view renders "It became night." Reversible: bump to v2 if a reader
  must reject unknown kinds by version.
- Slice 15: forage admission pre-reduces the cost by the delve-eligible
  cards left after forage (as `cost_after_delve` does) rather than letting
  the stateful-delve coupled planner choose; a board whose mana depends on
  graveyard size may be judged conservatively.

## Slice 16 (R2) — graveyard-exile mana abilities
- Assumed: the payment planner never plans a mana ability whose cost exiles
  graveyard cards (the cards are the player's pick, like delve). Such an
  ability is offered at priority (floats on) and inside any payment's mana
  step, but castability/activation checks at priority do not count it, so a
  spell payable only through it is not offered until its mana floats.
  Reversible: teach the planner a graveyard-card budget if a card needs it.
- Only the unsupported-cost exclusion for graveyard exile was lifted from
  `mana_parts`; sacrifice-another, discard, waterbend etc. still make an
  ability non-mana (pre-existing; no installed card hits them).

## Slice 18 — graveyard-exile mana in the payer
- Delve still pre-reduces its cost by the whole graveyard
  (`cost_after_delve`) while graveyard-exile mana abilities count the same
  cards, so a board with both can be judged payable when the cards cannot
  cover both. No installed card has a graveyard-exile mana ability (only
  test fixtures); left as is.
- `graveyard_exile_choice_payable` falls back to the whole-cost check on
  coupled boards: the native fork reserves graveyard cards only once
  chosen. Pure boards reserve the chosen card exactly.
- Exiling graveyard cards for a mana ability is not an `ActivationFacts`
  mutation, so a mana source whose output reads graveyard size is planned
  on the pure path. None installed.
- F4 (Slice 18b): the assumption that sacrifice costs could be paid when
  chosen was refuted (it forbids tapping the sacrificed creature for mana
  or waterbend first, both legal under CR 601.2h). Taking the alternative:
  delve names the reserved Food and exiles its successor after the
  sacrifice event.

## Realign after review of 7a4f81f1d
- R2 (cast sequence: stack appearance at announcement, mana window before
  costs, costs along actual zone moves) deferred to its own Task rather than
  Slice 18b's pending-delve field. Reversible; flagged for ship-review.
- Open idea: since no installed card has a graveyard-exile mana ability,
  Slices 16/18 could be reverted in favour of rejecting that definition
  shape until a card needs it. Not taken: CR 605.1a makes such abilities
  mana abilities, and the payer work is already built.

## Slice 19 (R1, R6–R9)
- R1: the cast admission reserves the spell through a new
  `CostPermissionContext.casting`; the bargain branch (sacrifice model via
  `can_pay_mana_and_life`) does not. Bargain + cast from graveyard +
  graveyard-exile mana is not reachable with installed cards.
- R8: the decision context prefers a pending mana ability's frame over a
  kind-5 resolution frame for its source (a mana ability runs as a
  sourceless frame), so a mana ability activated while paying "unless"
  during a resolution now names the ability's permanent. A spell
  announcement (kind 4) still wins.
- R7: CR references follow the 2026-11-06 text (701.27d non-DFC, 701.27e
  instant/sorcery face, 701.27f "transforms into", 712.11a transformed
  entry). Other files still cite the older numbering; not swept.

## Realign after review of eab0f64ce (decision pass 6)
- Advanced with F1–F6 deferred (plan "Fifth concept review"): none breaks an
  installed VOW card; F1/F3/F5 need a synthetic graveyard-exiling mana
  ability, F2 a synthetic daybound copy-entrant, F4 is pre-existing on main
  (bargain branch identical there). Reversible; flagged for ship-review.
  Alternative: one more spot-fix pass for F2/F4 (small) here.

## Card-perf measurement choices

- Used the last merged local main (`1549f0bed`) as the branch base. Its
  engine tree is identical to the remote merge base (`8a44f87b9`).
- Held the damage listener count at one while varying recipients or blockers.
  Used separate daybound and ordinary-creature boards for the same dusk spell.
  Kept the three differently restricted mana producers in a temporary fixture
  because the catalog has no mana ability with a graveyard-exile cost.


## Engine-measure choices

- Kept the committed Blossom-Clad search root as the comparison for the
  branch. Used a separate settled fixture to distinguish pending transform
  references from the cost of producing two mana. The settled root has two
  payment offers at all three sizes.
- Used temporary builds for the function timers, allocation attribution
  and single-change curated comparisons. Section 5 records the results.

## Payment-source measurement

- Used the synced checkout (`ea3efa796`) for the before arm. The sync brought
  in rules changes after the profile, so the paired measurements use the same
  engine and catalog apart from the payment-source edit.

## Wolfrider payment measurements

I counted model constructions in the existing benchmark-only payment metrics.
For the short first-exile step, I used the median of three instruction counts
around the operation, following the earlier profile. Whole-process counts also
include catalog startup, fixture traversal and output.

## Transform measurements

Used the prior pass's retained default-feature results for the curated baseline.
Only scratch notes changed between its measured engine and this pass. For
dusk and dawn, measured the pre-edit release binary on both the pack and
Ogre boards. Kept the per-step replay capture and instruction reader outside
the timed benchmark.

## Performance review controls

Used synced main `b593967e8` for the curated comparison and synced VOW
`ea3efa796` for the eight-shape comparison because main lacks those cards.
Extended the existing pack to 32 permanents to distinguish the dusk
listener fix from the cost of entering at night. Gray Ogre was the
same-cost, single-faced entry control. The pack without board-wide
grants kept Howlpack Piper and used Fearful Villager and Oakshade Stalker.
An earlier variant with Weary Prisoner ended the game before reaching
the larger checkpoints and contributed no measurements to the comparison.

## Night-entry measurement

Used the retained pre-edit Fearful Villager measurements from the preceding
performance review. Only the review notes changed after that build. The
shortcut recognizes P/T modifiers and grants or losses of unrelated keywords.
Other statics, command-zone objects, effect records, nonempty entry counters
and nonstandard card forms keep the prospective layer calculation.

## Final performance comparison

Reused the synced-main timing and CPU profiles and the final engine's
uninstrumented timing. Only scratch files changed after that engine build.
Sampled the final candidate separately so profiling could not affect the
retired-instruction comparison.

## Compress scope

Kept the reviewed timing of graveyard costs and night-entry replacements.
The shared payment change removes reserved cards from an ordered candidate
list. The cast-sequence and copy-entry findings stay with the follow-up work
in the plan.

## Ship-review cuts · 2026-12-02

- Forage keeps the delayed batch exile (cards reserved on the receipt and
  exiled with the payment), since the kept `graveyard_payers` exclusion and
  `reserved_graveyard_exiles` serve it; its offers and `can_forage` went back
  to main's mana-only feasibility check (no delve-aware search).
- The two `DamagedThisWay` tests collapsed into the Wolf Strike-shaped bite
  with its victim gone; the player-only and nothing-damaged second
  instructions are no longer tested separately.

## Main sync · 2026-12-02

- Used main's frame-owned effect projection and shared turn builder for VOW's
  remaining exile picks, optional discard and day/night. Kept the native
  keyword mirror in the reorganized Python extension.
- Used main's default naming for the three VOW tokens. Both sides had the
  same commands for all five conflicted Academy fixtures, so they can be
  replayed with the merged catalog.

## FRA sync · 2026-12-02

- VOW uses main's batch discard accounting and shared turn-history conditions.
  The policy layout keeps main's turn-history columns and appends day and night
  to the player row. Trigger matching carries the linked ability set into
  main's event occurrence collector.
- All five Academy fixtures had identical recorded command prefixes on both
  sides. Replaying main's fixture commands on the combined engine preserved
  their offer labels and decision kinds and refreshed the derived fields.

## Sixth concept review (d89b7d140) · 2026-12-02
- Advanced without an implement pass per the ship-review steer. R1 (Wolfrider
  offer when a sacrificed nontoken mana source supplies the exile card) and R2
  (entry face before copy/ability-removal replacements) fold into the deferred
  cast-sequence and copy-before-night-face Tasks; R3 waits on PR 703; R4 is a
  measurement. Reversible: an implement pass for R1 alone was the alternative.

## Card-perf rerun after the FRA sync

Used the last merged main commit, `b3c40ef4d`, as the base. Its tree matches
`b47534d91`, the merge base with `origin/main` at measurement time. Reused
the eight VOW recipes from `acf6964da` in a temporary snapshot to preserve
the ship-review cut. Used Pyroclasm for the damage comparison because it is
registered and leaves the Avenger and Hill Giants alive. The control replaces
the Avenger with one more Hill Giant at night.

## Sync onto main (2026-12-02, CompletedTurn / Transforms)
- `TurnState::previous_turn_spells` is gone: the untap day/night check reads
  main's `casts.previous` (`CompletedTurn.casts[active_player]`); no
  previous turn means no check, replacing the `turn_number <= 1` guard.
- Main and the branch both added `TriggerCondition::Transforms` and
  `GameEvent::PermanentTransformed`; main's `{ subject, into, or_enters }`
  stays. Howlpack Piper's back face is one `or_enters` ability; both VOW
  back-face triggers name their face in `into`, as DKA does.
- `transform_permanent(_, TransformCause)` keeps the branch's shape and adds
  main's `refresh_control` (in `commit_transform`) and copy-face exception
  (in `turnable_faces`). A copy entering at night re-reads `night_entry_face`
  after main's entry-copy face reset.
- Match-state hash version 41 (day/night bound). `vow-day-night` semantic,
  authored and parity receipts re-recorded on the merged engine (174
  Commands, every replay outcome unchanged); Academy fixtures refreshed.

## Performance review after the transform sync

Used the merge's main parent `04607e84c` for the curated baseline. To isolate
control refresh during simultaneous transforms, the temporary dusk fixture
can replace the mixed pack with Fearful Villagers, which have no transform
triggers. One Confiscate on an opposing Hill Giant keeps a control effect
active across dusk. A friendly Hill Giant in the Aura's slot holds the
permanent count fixed for the comparison.

## Batched transform measurement

Used the saved measurements at `5c0438722` as the before arm. The next
sync at `0c6f8a2e0` changed no files under `managym/`. The candidate uses
the same retained harness, host, fixtures and release build settings.

## Compress after the main sync

Kept the public transform eligibility query and the explicit transform cause.
The engine can carry the chosen faces through a simultaneous transform because
every member is selected from the same layer view before control is refreshed.

## Publication checks

- Earlier v11 archives have no day/night columns. Read their original player
  row width and use zero for both fields, following the existing archive
  behavior for appended columns.
- The drift test reduces the least likely legal logit by one. This makes the
  diagnostic exercise a change in action probabilities without relying on
  how the seeded model responds to a uniform weight perturbation.
