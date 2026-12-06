# MTG-675 Planning Assumptions

- **MTG-577 sync boundary (`cfd9b86243742625f0a5b369e23298662f045f06`, PR #704):** This checkout starts at `ac7e2ee22c7bb7fa47820badeb48c6e0011644e4` (`main`), before MTG-577 lands. Assumed the `sync` step (or `lf sync MTG-577` once PR #704 merges) will bring `managym/src/flow/day_night.rs`, `managym/cards/src/vow.rs`, and `Kessig Wolfrider`'s graveyard-exile cost into this checkout; Slices 1–3 are ordered so the shared CR 601.2a/g/h engine and `main` reproductions build independently, and Slice 4 + VOW tests finish after sync.
- **Pre-601.2g coupled-board tests (`coupled_boards.rs:922, 986`):** `coupled_help_tap_enables_the_mana_for_a_colored_pip` and `coupled_convoke_keeps_delve_for_a_later_sacrifice` currently activate a mana ability *after* a convoke/improvise/waterbend tap, which CR 601.2g forbids ("Mana abilities must be activated before costs are paid"). Assumed Slice 3 reconciles those two tests to CR 601.2g->601.2h while keeping tap-then-sacrifice for 601.2h sacrifice costs and 601.2g-mana-tap -> 601.2h-sacrifice (`iko.rs`).
- **Commutative invariant fixed taps:** Assumed pure, board-independent `FixedOnly` mana taps (with `!stateful_tap && !sensitive_tap` and disjoint from unpaid sacrifice/tap candidates) may still auto-complete on `PayCost` after entering 601.2h to avoid doubling RL/human branching on ordinary `Delve`/`Convoke`/`Waterbend`/`Thrill` casts, while strictly closing 601.2g for every explicit, mutating, or coupled mana ability.
- **Duplicate `arsonist_attack` comment:** On `cfd9b86243742625f0a5b369e23298662f045f06:managym/cards/src/vow.rs:523-525`, `arsonist_attack` has a single 2-line doc comment (and a separate test comment on `vow.rs:505`). Verify after syncing MTG-577 whether a duplicate comment remains or was already collapsed, and clean it up if present.
- **Collapse `AnnouncedSpell` into the stack entry? (open, irreversible once snapshots ship):** Concept review Question 1. This Task keeps `AnnouncedSpell` as the PendingChoice carrier and mirrors each announcement choice onto `SpellOnStack` as it is made (no serialized-shape change). Deleting `AnnouncedSpell` so `Operation::Spell` names the stack object changes the PendingChoice/snapshot format; a person should decide whether retained evidence relies on mid-announcement snapshots before a follow-up Task does it.
- **601.2g/h boundary as `PaymentStep` (reversible):** Receipt cannot derive it (discard and counter removal leave no contribution), so a named `PaymentStep::{ManaAbilities, Costs}` replaces the planned `mana_window_open` bool.
- **`CastChoices::origin` is not serialized (reversible):** `#[serde(skip)]` keeps the PendingChoice/record vocabulary shape unchanged; the stack entry's `cast_from` already shows the zone, and the origin appearance is stale once the card is on the stack.
- **CR 111.8 draw of a library token (reversible):** the guard in `commit_zone_move` also stops a token in a library from being drawn; `draw` still counts the draw. `cr_400_identity::card_zone_readers_preserve_transient_token_occupants` now asserts the token stays on top. Real games never reach it (SBA removes the token first).
- **Name collision for F3:** `flow/mana.rs` already has a private `PaymentStep` (mana-step iterator). Slice 3 must pick another name (e.g. `CostStage`) or rename the existing one.
- **Deferred commit instead of a 601.2g window decision (reversible):** Slice 3a keeps each cost choice where it was offered and delays the chosen discards, sacrifices and graveyard exiles until 601.2g ends (completion, or a delve pick of a card they put into the graveyard). This orders the transitions as CR 601.2g-h require without a new decision, extra branching or breaking tap-then-sacrifice. An explicit window would only be needed if a policy must see mana abilities offered before the cost choice itself.
- **Receipt names the chosen discard (reversible):** a cost discard's receipt contribution is the hand appearance chosen, like a sacrifice's battlefield appearance, not the arrival after replacement. Only `prepare_card_activated_ability` reads discarded contributions, and it already expects the chosen appearance.
- **Arrival prediction (reversible):** a discard or sacrifice counts as a delve credit only when `zone_move_replacements` offers nothing for its move to the graveyard and it is a card (CR 111.8). Optional replacements (madness) therefore withhold the credit; that is conservative.
- **F6 superseded by Slice 3a's deferred commit (reversible):** Since 3a, the receipt plus `CostStage` is the one representation of costs chosen and not yet made: discards, sacrifices, forage picks and graveyard-exile picks all reserve on it and move in one event once 601.2g ends. Moving only graveyard picks to a `selected` field on the component would split that representation again, so `reserved_graveyard_exiles` stays as the reader over it. A component-held `selected` only pays off if the receipt stops carrying reservations for every kind.
- **Graveyard-exile picks after the mana (Slice 3b):** `ExileFromGraveyard` now sits after `Mana` in `owed`; `complete_announced_payment` zeroes the paid mana component and offers the picks before completing. Affordability runs through `CoupledSearch` only when the graveyard is short now (`GraveyardExile` on `CoupledPayment`), so ordinary Wolfrider activations stay on the pure model. A graveyard-exiling mana ability that would shrink a sufficient graveyard is not modeled (no such card is registered).
- **601.2g closes on help taps and delve (Slice 3c, reversible):** `CostStage` now has three values: `ManaAbilities`; `Costs`, meaning a convoke/improvise/waterbend tap or a delve of a graveyard card has started 601.2h; and `ChosenCostsMade`, which replaces the old `Costs`. `CostPermissionContext::stage` carries the stage into `HelpedCost`, so `CoupledSearch`'s memo key sees it. One owner, `PaymentModel::close_mana_abilities`, drops activated mana abilities and keeps fixed taps only on boards without `stateful_tap`, the coupled search's Mutator line. A rule requiring `!sensitive_tap` as well would let Teval's statics strand ordinary land taps after a delve, and this supersedes the stricter assumption above. Resolution payments (ward, waterbend during resolution) close only in the offer filter (`help_taps`), not live. This is stricter, never a dead end.
- **Thrill + graveyard-exiling mana ability negative test not written:** no mana activation can carry a graveyard-exile cost (`ManaUpfront` has no such component), so the card can't be defined without new mana-cost machinery. Since Slice 3a's deferred discard, the discarded card isn't in the graveyard during 601.2g, which enforces the same rule by construction.
- **601.2a pricing fork stays in `payable_spell_cost` (reversible):** that fork *prices* the spell with it on the stack (CR 601.2f). `CoupledSearch` *pays* a cost that is already priced. Folding pricing into the search would add pricing state to every coupled memo key and make neither smaller, so the plan item is declined. `graveyard_payers`' `spell` exclusion stays.
- **F4 entry ability changes cover controller scopes (Slice 4, reversible):** `YouControl`/`OtherYouControl`/`OpponentsControl` statics apply to an entrant by its prospective controller, `Other` reads as `All`; the old land-type list read only `All`. `printed_entry_replacements` drops a face's own replacements under any covering ability loss, not only for lands. Keyword grants/losses are recorded generally, not only Daybound.
- **Counter-granted daybound (Slice 6):** written after the sync; main's `EnteringPermanent` carries entry counters.
- **Night entry on main's `ProspectiveEntry` (R2, reversible):** at sync, the CR 616.1d daybound check reads main's prospective entrant view and the branch's `entry_ability_changes` list is deleted. Alternative (keep both readers) passed over: two CR 614.12 answers and a per-rebuild anthem cost.
- **Delve credit for multi-permanent sacrifices (Slice 6, reversible):** main's `sacrifice_choice_exists` searches `count` sacrifices; with delve, `Game::sacrifices_payable` tries each split of feeding (cards that will join the graveyard) and other candidates, most feeding first. Exhaustive over split sizes, not over which feeders.
- **Spent `Mana` leaves `owed` (R3, reversible):** `Payment::mana()`/`help()` read zero cost and no help once spent, so offer code during graveyard-exile picks sees nothing owed. A snapshot taken during those picks no longer shows a zeroed `Mana` component.
- **F1 payment router placement (reversible):** the spend completion drops the spent `Mana` (after recording waterbending) and calls `advance_payment`, which alone routes to graveyard-exile picks or completion. Alternative passed over: keep the check in both `advance_payment` and `complete_announced_payment`.

- The performance comparison uses the recorded stack parent (`fe619c490`) as the base and the last synced main (`88a57c219`) as a second control. The S2 fixture uses Altar's Reap because Village Rites is absent from the catalog. Both spells sacrifice one creature and draw two cards. Altar's Reap also costs one generic mana. The S1 fixture uses Copy Artifact copying Food to make nontoken Foods.

- For engine-measure, the recorded 768-simulation search prefix is the control for isolating branch overhead. It keeps the score digest and native configuration fixed. CPU profiles used the running main thread after macOS `sample` produced no report. Temporary diagnostic binaries supply attribution only.

- Slice 8 changes search order only for the Boolean check after a particular mana source or color. Priority enumeration retains the canonical first witness recorded by the benchmark. This preserves the per-query witness digest and concentrates the saving on opening and stepping the payment, where the profile found repeated sacrifices.

- Slice 9 keeps the canonical payment search for casting and uses the first graveyard card as the representative only for a Boolean delve offer on independent fixed-source boards. This retains an executable proof on the actual board, preserves witness order, and lets debug builds compare every other card against its own exile.

- Slice 10 uses the pass-start checkout `501dc7c7d` to reproduce the Slice 9 baseline. Only scratch notes changed after `35516101d`. The matched search prefix changes only the seed list and decision count in a temporary copy of the CI example.

- The performance review extended the payment recipes by doubling the board until the benchmark limit of 64. Each reported row must reach the same native choice. Wolfrider at 64 gave priority to the other seat, so its last comparable size is 32.

- Slice 11 uses the pass-start engine at `a6397c01b` for both the sized and curated comparisons. On the sized board, replay every published Food choice and every following action, and expand the aliases to check which physical cards they cover. The recorded stack-parent controls remain the comparison for branch overhead.

- Slice 12 compares with its starting engine at `bdc85bd32`. The reserved model answers only when it produces a complete fixed-tap witness for the colored remainder. A failed proof goes through the native search, which also serves as the debug oracle for the exact successful path.

- Slice 13 uses `fd64b4f93` as its paired control. The earlier stack-parent run remains the reference for the branch-wide search excess. The Wolfrider fork comparison takes each published action and each immediate reply at 8, 16 and 32 Clones.

- Pass 4 attributes per-step search cost only to playout pairs with identical complete native offers, sampled indices, lengths and winners after the root action. The uninstrumented prefix remains the measure of end-to-end cost. Using the full serialized action space makes object identity and focus part of this diagnostic comparison.

- Slice 14 isolates the front-profile borrow before changing any Wolfrider search. A constructed layer effect reads a graveyard Maro's power to check an indirect hand-size dependency outside the curated matchup. The debug oracle's seven-versus-six result rules out the shortcut with the present dependency model.

- Pass 5 takes the Wolfrider source checks first. Their equivalence can be tested on the existing payment forks while spell announcement keeps the invalidation required by the Maro witness.

- Slice 15 uses the existing native rules census to group sources within a single offer computation. A source reserved by the payment keeps its own answer, including reservations outside the live board state.

- Pass 6 chooses ordinary hand-to-stack casts on boards without layer effects as the first cache-reuse experiment. How many matched casts qualify and how much this saves are still open. Layered casts keep the Maro witness as their control.

- Slice 16 keeps the conservative hand dependency on the cached layer board. Payment feasibility still uses the evaluator's own read set. The experiment narrows the zone move to front-face spells cast from hand.

- Pass 7 prioritizes the matched cast regression. The next experiment covers hand changes on boards with counters and resolved constant effects. Cold Wolfrider priority remains a separate measured cost.

- Slice 17 treats every static layer plan and every unclassified resolved modification as a potential hand read. The measured exception covers counters and the three stored modifications used by earthbend. The existing matched-prefix cohort decides whether to keep it.

- Pass 8 takes the fixed power/toughness statics first. The matched cast pairs place 5,716 net extra rebuilds on the First-Time Flyer and White Lotus boards with no effect records or only earthbend. Whether a narrower hand dependency saves release instructions is the next experiment.

- Slice 18 classifies one fixed power/toughness bonus with a bound target or a battlefield subtype predicate and, optionally, a graveyard subtype threshold. Comparing the whole predicate to the subtype constructor keeps compound and future fields conservative. The pass uses `6a55a8d17` as its paired control.

- Pass 9 takes the two type-counting power expressions as one experiment in layer dependencies. Their boards account for 2,889 net extra rebuilds on matched casts. Whether certifying those counts saves release instructions is still open.

- Slice 19 admits a count of controlled permanents or graveyard cards with a card-type requirement or simple card-type exclusions. Other selectors and compound exclusions keep their existing hand dependency. The paired control is `6964d8953`.

- Pass 11 uses a Mountain in place of one Swamp as the control for a short first payment witness. The two-Swamp fixture remains the comparison for any change to search because both arms must produce the same ordered witness.

- Slice 21 also measures the four-decision seed-1 prefix separately from the full release search. This is the workload with matching trajectories against the stack parent.

- Pass 12 uses the same two-Swamp board with trailing Clones tapped to vary the number of eligible producers while retaining the first sources in native order. The control keeps the ordered witness for that many ready Clones.

- Slice 22 bounded each trial's cache by permanent and ability slot, retaining the last finalized list across sibling forks. The second trial bypassed the cache on any board with mana triggers. The release controls rejected both choices.

- Slice 23 uses two ready Clones, two graveyard cards and no lands as the failed payment control. Both Clones can supply cards for exile, but their mana falls one short. This exercises converging failures under the same priority query as the successful controls.

- Pass 14 chooses the pre-announcement cost check for the next trial because both curated workloads execute it and neither enters the coupled proof. Its share of the 761 matched playouts' excess still needs measurement.

- Slice 24 uses the same seed-1, four-decision search prefix to sample the cast-cost check. The two implementations see the same card and warmed layer board. The full game and search controls price the change in ordinary play.

- Pass 15 measures from a selected cast through the next published priority or terminal state. This includes intervening payment choices and any forced play. It gives both rules versions the same observable endpoint after the stack move changed steps.

- Slice 25 pairs the four seed-1 search decisions by world seed, world index, root action and rollout. Keep the root step separate so post-root cast intervals can be compared with pass 15. Count a prospective entrant evaluation separately from a rebuild of the battlefield.

- Pass 16 uses the synced main revision as a second reference and holds the graveyard at 16 cards to separate the Food count from graveyard size. Only positions reaching the same payment checkpoint supply a selection measurement.

- Slice 26 compares the ordinary Feed step with native trivial skipping enabled. A separate replay from each delve prompt holds the post-payment priority pass so the completed spell is still on the stack when its receipt is read.

- Pass 17 uses the two-Swamp and Mountain Wolfrider boards to compare the entire optional fixed-source witness at every eligible payment check. The ordinary projection supplies the reference for both failed and successful attempts.

- Slice 27 uses a second pair of uninstrumented release runs in reverse order to check the small curated instruction differences. The 81-fork median measures the cold priority decision on each land configuration.

- Pass 18 compares Slice 27 with its immediate base for the curated controls. Bloom Tender and counted taps exercise boards where individual mana abilities can depend on the board, alongside the two Wolfrider land controls.

- Slice 28 reuses the 81-fork cold-priority median on two Swamps and on a Swamp and Mountain. A two-Clone board without lands exercises a failed proof. Bloom Tender and counted taps exercise the per-ability check on a board with a set flag.

- Pass 19 uses the immutable starting board of one coupled search as the reference for its failure keys. The component measurement prepares that board once outside the counter. The implementation comparison must include preparation in every full priority decision.

- Slice 29 compared borrowing already ordered root slots with normalizing both slots at every visit. The curated controls rejected the faster of those trials. Both full-decision measurements include root preparation.

- Pass 20 uses the 8/16/32-Clone series for cold priority. At size 64 the stock recipe gives the opponent priority. The departure-record probe keeps every ancestor alive through the final sacrifice, as the native search does along its first witness.

- Slice 30 uses the same two land controls and failed payment as Slice 29. Repeat both curated controls in reverse order to check small instruction differences.

- Compression preserves the serialized pending announcement and its stack projection. The shared conversion keeps saved choices and replay receipts readable.
