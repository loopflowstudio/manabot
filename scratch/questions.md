# Open choices (headless defaults taken; see plan "Design decisions")

- F1/F15: new cost parts go in `ActivatedAbilityDefinition.costs` only when the
  flag bag cannot express them. Alternative: all new FRA parts in `costs`.
- F3: kept `hybrid: Vec<[Color;2]>`, added `monocolored_hybrid`; both announced
  at CR 601.2b. Alternative: one `HybridPip` list (moves hybrid digests).
- F6: adopt `token_renames.rs` entries for Flashback, EntersTappedUnlessControls,
  Half, DistinctManaValues, CastFromHandWithoutManaCost, AttacksDespiteDefender.
  These serialized names are hard to undo once shipped.
- F8: outside-game selection domain (Learn + Extrapolate) in scope.
- F14: Molten Tide as a delayed triggered mana ability, not a player record.
- Pass 1 stores the exact beheld appearance as a `How::Beheld` contribution
  on the existing payment receipt. `ObjectSelector::Paid` reads it. This
  reuses the cast's paid-object binding alongside the viewer's hand minima.
- Pass 1 retires the old Half and EntersTappedUnlessControls token names
  without aliasing them to the wider new forms. Flashback retains its
  variant name and can carry an extra-cost list.
- Pass 2 followed verified FRA Oracle text where it differs from the draft.
  Karn has five different `{2/color}` symbols and Yuriko locks both players
  during combat. Geist moved from Pass 5 to provide the noncreature reducer
  control in the Karn test.
- Null Summoner reuses the linked exile grant, with the threshold checked for
  the source's current controller. Uldaros creates exact exile copies and
  debits the mana value of the chosen spell face from the cast offer's budget.
- Split second uses the effective stack keyword, including Samut's grant, in
  the same prohibition gate as Yuriko. The learner reads it as a keyword fact.
- Sync keeps FRA entry payments in main's active-player choice ordering. The
  unit-test build measured 5,264 inline bytes for `Game`, so payment search
  counters move out of line in tests to retain the 5,248-byte ceiling.
- Pass 3 shares immutable zone-selection provenance between the pending
  decision and its child frames. This kept the existing Game layout budget
  in the engine unit-test build and preserved the serialized binding.
- Return to the Light Realms answers independent Aura attachments in a
  stable order within each player. All entrants wait for the batch to
  commit, so they cannot be chosen as one another’s attachments.
- Hall keeps a fixed copy snapshot in an ordinary duration record. Forms,
  entry copies, token copies and departure snapshots read the same layer-1
  values. The legend exception belongs to the activating player.
- Dark Matter Manipulator divides the graveyard size into whole groups of
  seven before applying +2 per group. Hexhaven's target may be any creature
  satisfying the printed attack restriction. The prepare instruction checks
  whether it has a prepare spell on resolution.
- Constant distinct-name searches serialize their existing integer count.
  Fblthp evaluates its announced X. Platypus-Bear uses the scoped combat
  rule and its old standalone variant token is retired.
- Sphinx's Approach uses one optional four-card selection and moves its exact
  source with the selected objects in one batch. No composite payment path is
  needed for the printed resolution instruction.
- Fblthp uses the existing exact-source move. When that appearance is gone,
  the owner's shuffle still runs even though there is no object left to move.
- Pass 6 (as-built review questions, headless defaults): fix Ancestral
  Recall's missing player target here (alternative: separate bug Task);
  Yuriko's "attacks a player alone" ignores attackers at that player's
  planeswalkers (alternative: count them); `managym.Keywords.split_second`
  stays published like `changeling` (alternative: native-only).
- Hexhaven Invigorator was the only remaining user of `Effect::May`. Its
  search now uses the existing two-mode choice. Verdant Kraken creates its
  token as a mandatory upkeep trigger.
- Property sets span as many words as the subtype table needs. One word
  covers colors and basic land types, but creature types exceed 32.
- The Rust replacement field is `token`. Its serialized field remains
  `token_name`, matching `CreateToken` and the catalog's token-definition join.
- Re-review f1 (headless default): convert all seven `ForPlayer{[DrawCards{You}]}`
  wrappers to `DrawCards{who}` in this Task. Alternative: only Prophesied End,
  file the six older cards separately.
- Pass 8 rebinds the Academy test position to the recorded catalog by name
  before checking its historical digest. Replacing the digest would bind the
  test to the current definition IDs again.
- Pass 9 announces blue for both faces of Thranduil, following the funded
  fixture's former automatic payment order when blue and green were available.
- Card performance uses the current merge base with main for the curated
  comparison. Hall's stress board uses vanilla creatures beside the legendary
  target so the fixture reaches the copy resolution at every measured size.
- Start optimization with Hall's copy lookups. They appeared directly in
  both curated profiles and can be measured independently of cast legality.
- Copy and phasing presence use booleans in the existing effect index.
  Record retention already rebuilds both, so neither needs a counter.
- Pass 11b: a cost that names one exact object is `PaymentCost::Object { what,
  how }` (`This` or `Grantor` × the receipt's `How`), not one variant per verb.
  Chosen-object costs keep `Sacrifice(SacrificeCost)`, `Discard`, `Exile` until
  11d reshapes `SacrificeCost`. Alternative: `Sacrifice { what }`-style verbs.
- December 2 sync adopts main's Academy opening fixtures as the baseline for
  Pass 12's refresh. The Academy recovery test keeps its historical
  definition-ID mapping. Carth's loyalty adjustment counts source loyalty
  additions and removals in the same net payment as the printed symbol.
- Pass 11c2 keeps `ActivatedAbilityDefinition.mana_cost` and `waterbend`
  outside `costs`. The mana cost carries the spending purpose, {X} and the
  reductions and increases statics apply, as a spell's mana cost does beside
  its additional costs; waterbend is how that mana is paid (Waterbend {X}
  exists, which `PaymentCost::Waterbend { generic }` cannot state).
  Alternative: `PaymentCost::Mana` in `costs` behind `mana()`/`mana_mut()`
  accessors (~1,500 references) and an X-capable waterbend variant.
  `tap_source` → `PaymentCost::source(How::Tapped)`, `loyalty` →
  `PaymentCost::Loyalty` (accessors `taps_source()`, `loyalty_cost()`).
- Pass 11d announces "sacrifice X or pay {N}", "pay 5 life or pay {2}" and
  "forage or pay {B}" as the spell's additional-cost branch before targets
  (CR 601.2b), not as a pay-time "Pay {N} instead" offer, and Redirect
  Lightning no longer marks the spell kicked for its mana branch. Activations
  have no "sacrifice or pay" form (no card printed one). Waterbend {X} is a
  field on `PaymentCost::Waterbend`; forage is its own `PaymentCost::Forage`.
- Pass 12a: static amounts are `EffectValue`s. `LayerValue`/`LayerCount` are gone;
  counts are `Objects`/`Property` over `Each` or `ZoneMatching` selectors, the
  affected object is the new `ObjectSelector::Affected` (Opalescence, Zookeeper),
  Tarmogoyf reads `ObjectProperty::CardTypes` with `Aggregate::Distinct`, and
  arithmetic is `EffectValue::Sum`/`Min`. Three readers remain over the one
  type (layer board `Eval::value`, off-battlefield CDA in statics.rs,
  resolution); a shared reader trait was not attempted. Alternative: one
  generic evaluator over a read-context trait. Only same-meaning leaves rename
  (`Fixed`, `Scaled`, `CardsInHand`); restructured counts retire with no successor.
- Pass 12b: the verb is `Effect::MayCast(CastWindow)`, not `CastWithoutPaying`:
  Chandra (`MayCastExiled`), Bilbo (`CastFromGraveyard`) and Boiling Rock
  Rioter (`CastExiledWithSource`) pay their costs, so `free` is a field and
  all nine resolution-cast verbs fold (plan named seven). `CastFrom` keeps
  the acquisition steps (`UntilNonland`, `Cascade`, `EachLibraryTop`,
  `CopiesOf`) and their leftovers (hand, random bottom) as sources rather
  than composing `ExileUntil` + `MayCast { Exiled(Moved) }`. Alternative:
  a separate exile-until verb and `if_none_cast: [Move Moved → hand]` for
  Solstice Revelations. The runtime record is `CastOffer` (frozen `below`,
  `budget`, `remaining`, `free`, graveyard replacement, `if_none_cast`,
  `Leftover`); `ResolutionCastOffer` is gone. A cascade's bound now projects
  as "spell mana value limit" (old text token renamed to it).
- Pass 12c (distinct search): `Effect::SearchDistinctNames` and
  `DistinctSearchEnd` are gone. Three Dreams and the FRA basic-land search are
  `Effect::search_distinct_names(pred, max, [move_to(Selected, Hand)])`;
  Elemental Teachings nests `OpponentChoosesRevealed { from: Selected, count:
  2, effects: [Selected → graveyard, Unselected → battlefield tapped] }`.
  `OpponentChoosesRevealed` now carries `count` and a child program, scoped
  like `SelectCards` (`Selected` = the opponent's picks, `Unselected` = the
  rest), and `Decision::OpponentSplitsRevealed` keeps its name (no `to_hand`;
  `chosen` + `effects`). Chosen cards now move after the whole choice, not
  one at a time. Outside-game cards reach the hand through the ordinary
  revealed `Move` (known-hand bookkeeping extended to `from: None`).
  Distinct-name selections are no longer revealed one at a time during the
  search; they are revealed when they move to hand or when the opponent
  chooses. Obligation code 14 is retired.

## Pass 12c-ii — each-player choices (2026-12-02)

- `EachPlayerChoosesToExile`, `EachPlayerKeepsCreatures` and `EachPlayerSacrifices` are now one `Effect::EachPlayerChooses { from, own, starting_with_you, min, max, max_total_power, effects }`. It walks `Decision::SelectCards` with a `walk: Option<Box<SelectionWalk>>`. `Decision::KeepPermanents`, `Decision::ChooseToExile` and `KeepLimit` are deleted.
- A sacrifice is now a choice of what to **sacrifice**, not of what to keep (CR 701.21a). Destined Confrontation still selects what to keep: its verb is `Sacrifice { who: EachPlayer, what: Unselected }`.
- `Effect::Sacrifice` gained `who: PlayerSelector`, default `You`, which is skipped when it serializes. With `who` set to anyone other than `You`, the binding is `OwnSacrifices`, so "if you do" reads only what the resolving player sacrificed.
- Decision code: obligation 26 is renamed `EACH_PLAYER_CHOOSES` and covers every walk turn. Code 20 (keep) is retired. The heuristic treats 26 as `SelectForLoss`, so on Destined Confrontation the heuristic keeps its *least* valuable creatures. Accepted; this is a heuristic-only weakness.
- After a pick, if no remaining candidate fits the power budget, the turn is not closed early: Decline is the only action left, and `skip_trivial` takes it.
- The CR 608.2h lock on dynamic quantities and costs is deferred to a follow-up. The steer of 2026-12-02 said: no new scope, finish 12c-ii and 12d only.

- The main sync records public resolution payments after any retained sacrifice batch and its followups. A surveil with a subsequent library order carries the graveyard results through that choice and publishes the counts at completion.

## MTG-542 sync

- Kept main's committed damage counts and history revisions. Wordsmith uses
  the same current-turn damage condition as the incoming FRA cards.
- Jiang Yanggu and Yuriko share the existing defender-specific attack count.
  Incoming filtered discard activations use `PaymentCost::DiscardMatching`.
- Proliferate has a committed turn-history flag appended after main's v11
  columns. The main and branch opening fixture tapes picked the same offers.

## Comprehensive Rules examples sync

- Main keeps decision code 40 for spell-copy order and its three turn-state
  columns at 23–25. Behold uses 46 and proliferate appends at column 26.
- Main's prospective copy replacement order, physical faces and retained copy
  exceptions combine with FRA's temporary layer-one copies. Crew contributors
  still tap together. Silvergill Adept announces its reveal or mana branch,
  and Lost Order of Jarkeld counts the linked player's creatures with the
  layer value expression used by the other static abilities.
- Academy opening tapes use main's recorded Commands. The regenerated
  receipts use match-state hash version 41.

## Pass 14 (2026-12-02, headless)

- Deleted `conformance/**/{*fra-complete*,evidence-fra-choices}.json`: branch-only receipts superseded by `fra-rules-examples`, never on main, referenced by nothing. Reversible from git.
- `Decision::publicly_revealed` now returns `looked` for public `ChoosePile`/`PartitionPiles` (both piles revealed), not only the first pile; samplers pin them. Alternative: leave publicly separated piles unpinned.

## Pass 14 engine measurement

- Reused the four release binaries and their timing receipts from the card gate. The only change from its candidate `d2af7dfac` to `6110ce2ed` was in `scratch/plan.md`, and the merge base was still `c3205c05c`.

- For the battlefield-count slice, the scaling witness is `counted-buffs`. Both Tempest Djinn and Blanchwood Armor count lands their controller controls. The curated search exercises Suki's creature count.

- For the graveyard-count slice, the parent binary is the previous pass's measured `a91b46b2e`. The intervening commit changed only scratch notes. Compare with `cargo build --release --locked -p managym` for the same features. The workspace build added `fixtures`, so its timing was excluded. The `herbalist` observation fixture puts Dragonfly Swarm in hand at sizes 4, 8 and 16.
- Two contended step pairs changed retired instructions by +0.027% and −0.287% against the parent. The parent alone ranged from 36.94 to 37.05 billion instructions before builds cleared. The final pair had 88 and 59 involuntary context switches (parent and candidate) and ran in 2.68 and 2.90 seconds. Use its retired instructions for this slice.
- The `herbalist` observation receipts matched at each size. Whole-process instruction changes were +23.71%, −4.05% and −2.23% at sizes 4, 8 and 16. These include startup and fixture construction, and give no consistent sizing trend.

- For the visibility slice, the parent binaries are the preceding pass’s measured `75b339f25` build. Only documentation changed through `b01126398`. Both player rows use the same viewer, so their unseen-deck counts can share the exact pin set for that observation. A new game read gets a new set.
- The first visibility search pair ran with 1,761 involuntary context switches on the parent and 86,122 on the candidate (+0.177% instructions). Reversing the order gave 36,640 on the candidate and 5,072 on the parent (+0.050%). The final candidate followed that parent and had 49,753 switches (+0.079%). The search pairs establish no speedup. Each run is compared against the same 120 decisions and exact scores.
- The combined Behold and Extrapolate processes at sizes 4, 8 and 16 retired 124.93M, 126.53M and 130.01M instructions on the parent and 162.57M, 130.91M and 131.97M on the candidate. These include startup under uneven load. All 51 checkpoint/layer rows and three aggregate digests matched. The 15 full recipe projections and captures matched byte for byte (SHA-256 `5e4362ac0e6d5e030bffc565ece542c3a407f2f3555fd3ecc3f137f1fc8e7091`).

- For the activation-cost slice, the parent is the existing `cc499a3a1` release build. Its only intervening commit (`ae3457373`) changed scratch notes. Both curated builds select `-p managym` with default features. Loot’s priority offers at sizes 4, 8 and 16 exercise the variable-mana payment planner.
- The gate profile contained 341 selector destruction samples below activation methods on the branch and zero on its merge base. Parent and candidate search for the borrowing change had 34,240 and 39,417 involuntary switches. The release disassembly of `taps_source` confirms the candidate eliminated the selector destructor call. Each size’s Loot process includes startup. Parent → candidate retired instructions were 137.52M → 110.55M, 79.78M → 80.50M and 80.58M → 82.15M at sizes 4, 8 and 16 respectively. These readings establish no consistent Loot speedup. The exact offers, work counters and digests agree.

- For decision pass 1, kept the original gate base `c3205c05c` to compare all four changes on one baseline. The base and optimized search binaries sampled through exit have SHA-256 `163fb494761bd2ae8860bd7f4f1b90a710609dc1e6fef5c027e7af8d4f809b5c` and `19871127e57f71a0bfb0fc4b1d69c1c214e7d2de5c99d16751f4e84a4a298d01`, respectively. Instruction counts come from their separate unprofiled runs.

- For mana classification, reused the measured `db4a42d21` parent binaries. Only scratch files changed through `2fcba4080`. The planner still checks the raw ability for board dependencies because finalizing Loot's mana resolves its dynamic output. The timed search had 26,438 involuntary context switches on the parent and 44,573 on the candidate. Steps had 511 and 3,842 respectively. The comparison uses retired instructions.

- For the zone scan, Fiend Artisan supplies the scaling check because its power and toughness both count creature cards in its controller's graveyard. Compared the parent and candidate at sizes 4, 8 and 16. The default-workload comparison uses the package build (`-p managym`), matching the retained base and parent binaries. Excluded the initial workspace run after its Cargo fingerprint showed the additional `fixtures` feature.

- Decision pass 2 keeps the original card-gate base `c3205c05c` for continuity across the six measured changes. The current merge base `664509d7c` adds training-deck grouping and focus-scoring changes outside the curated scalar workloads. The next trial uses the existing live/departed predicate context for supertype reads.

- For the supertype trial, reused the release binaries for `900b85496`. Only scratch files changed between that build and `31e5d599b`. Reran the gate base `c3205c05c` immediately after the candidate for each default workload. Hall of Echoes supplies the temporary-copy scaling check.

## Compress after the performance gate

- Kept the stored Behold decision, cast offer and selection fields so the simplifications reuse existing replay identities. Public piles enter both viewers’ observations through the shared public reveal list before either player’s private looks.

## Publication

- Reverted the final compression as one change to restore the measured search path. The repeat used the existing `c3205c05c` gate binaries. The changes from that baseline to current `main` affect training and vector environments outside the two scalar workloads.

## Ship review decision pass 1 (2026-12-02, headless)

- Advance PR #670 to delivery. The prior review's f1–f4 fixes are in the published diff. The coverage ledger closes all 77 entries in scope, and the Chromium rerun verified Academy's `Pay {4}` offer and the remaining Callous Inspector.
- Keep the deferred CR 608.2h work with the first concrete card witness. Keep Destined Confrontation's heuristic limitation for a bot evaluation where it affects the result. The two choices are recorded in the review page. Neither finding clears the Task bar on current evidence.
- The last available Linux artifact at initial review was for `55af86bcb`, before the final revert. Its per-seed simulation counts, action counts and score digests agree with the CI reference, so its timing regressions come from more time for the same work. The local restored pair is +1.02% steps and +1.64% search in retired instructions. See `scratch/ship-review.html` for the CI run and comparison.
