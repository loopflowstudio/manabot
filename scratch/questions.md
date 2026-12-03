# MTG-589 assumptions and questions

Reversible defaults taken headless (2026-12-01). Items 1–6 refer to choices in `scratch/plan.md`.

1. Ledger statuses reduced to `tested`/`needs`/`out-of-scope`; open bugs read from `#[ignore = "MTG-<n>: …"]` (plan choice 1; concept review Q4 → a).
2. Copy-spell fold: new `Effect::CopySpell` for new cards and fold `CopyTriggeringSpellForEach` with a token rename; `CopyTriggeringObject` stays (choice 6; Q1 → a). **Hard to undo once checkpoints train on the renamed token — surface at ship-review.**
3. Spell copies clear mana only, keep life and sacrifices (choice 7; Q3).
4. Follow-on grouping lives in coverage Wave memory plus PR body (choice 9; Q2 → b).
5. `Redirect::OwnerLibraryShuffled` folds into `OwnerLibrary { end }` with a rename entry; alternative is a separate `OwnerLibraryTop` (choice 8).
6. Full-card fidelity gate, `701.12a #1` stays `needs`, first non-promo English printings (`/tmp/mtg589-debut-printings.json`) — carried from kickoff.
7. The MTG-588 sync keeps these MTG-589 notes in place. The parent decisions remain at `905ba33f9:scratch/questions.md`. At sync, the engine README described the five statuses and the planned Pass 1 migration together.
8. CR 609.2 #1 includes a casting surcharge. The engine implements only reductions, so the row is `needs: ["spell-cost-increases"]`. The other Pass 1 cases and both card passes can proceed independently.
9. The unnamed spell-copy and token-creation effects in CR 707.10 #2 and
   701.42c #1 use Teach by Example and Rite of Replication. The generic
   graveyard and death trigger witnesses in CR 713.8 use the shared scenario
   fixtures.
10. The second MTG-588 sync keeps the three ledger statuses and uses the
    parent’s `any-player-may-pay` for CR 101.2 #1 and CR 608.3e #1.
    MTG-588's completed blocker declaration and inherited trigger choices
    combine with MTG-589's meld graveyard binding. The parent's review choices
    are at `58021cfde:scratch/questions.md`.
11. The first shared-rules build covers named searches, fixed library
    positions and the inherited blocker witness. It leaves the copy,
    cast-history, entry, naming, piles, payment and combat primitives in
    Pass 3. Bounded named searches retain their existing decline behavior.
    A search for all matches keeps its inspection prompt even when its
    name is undefined.
12. The MTG-588 sync through `57d537d90` keeps Fling and adopts the parent's
    counterpart predicate for Wall of Tears. It keeps the library redirect
    token aliases and drops the retirement for the branch-only
    `KeywordAction::Cycle`. Parent notes remain at
    `57d537d90:scratch/questions.md`.
13. The copy work is split at the stack and battlefield boundary. The stack
    pass also adds Copy Artifact using the existing entry-copy path. For
    `CopyTargets::Set`, the controller uses the ordinary object-selection
    decision when several legal objects are available.
14. The pinned text for CR 707.9e says the second copy replacement supersedes
    Altered Ego's additional counters. Its ledger summary now reflects that
    outcome. The printed Croaking Counterpart is a sorcery, although the
    example for CR 723.3c calls it an instant. Use the printing's timing.
15. Frontline Heroism's linked Scryfall token is a plain 1/1 red Soldier.
    The local printing snapshot has no red 1/1 Soldier with haste. Register
    the distinct rules token with no Scryfall ID.
16. The sync through `a42d75916` uses MTG-588's set partitions. All, BOK,
    J25, and UDS use the buckets covering their set codes for both definitions
    and tests. Chittering Host is exposed from the EMN bucket as a meld
    result. The parent decisions remain at `a42d75916:scratch/questions.md`.
17. The permanent-copy slice covers retained abilities on the battlefield
    first. Its resolving frame keeps the exact announced activation or
    captured trigger as a copy exception. Chained entry replacements stay
    together because they share a pending entry through every choice.
18. Entry-copy replacement identity uses the prospective definition and slot
    for a replacement on the entrant, and the exact source object and slot
    for other permanents. Copying the same definition back onto the entrant
    keeps its already-used replacement spent.
19. A copy replacement can change whether a prospective face is a Saga.
    Derive intrinsic lore in the same replacement pass as intrinsic loyalty.
    Esper Origins still supplies its finality counter when Essence of the
    Wild replaces the Saga face.
20. Keep a manifested card face down over its copy and a meld permanent's two
    components joined under the copy. The manifested card's printing still
    supplies the cost to turn it up. Physical double-faced orientation stays
    with the Werewolf pass that tests it.
21. The sync through `9b92aadc4` keeps this Task's plan and coverage counts.
    The ledger guard uses MTG-588's module registry and MTG-589's three
    statuses, with issue references on ignored tests. The parent casting
    decision is recorded at `9b92aadc4:scratch/questions.md`.
22. Inline vectors for both turns failed the `Game` size assertion. Share
    one copy-on-write cast record across snapshots and rotate the two sets
    of vectors when the next turn starts. Last-turn counts do not pin
    objects during action folding.
23. A transform event names one permanent. Huntmaster's single ability
    listens to entry and transform events. Ravager uses one damage
    instruction over the two clauses so both recipients are affected
    together. Delver uses the existing private top-card selection and an
    explicit reveal, including when the player chooses to reveal a land.
24. Publish the physical face up under copies as a permanent observation
    column. It lets the reader distinguish a double-faced copy from a
    single-faced Clone with the same shown characteristics. Face-down
    observations omit the field.
25. Commit Arbiter of the Ideal's extra type as an indefinite layer effect
    at the entrant's timestamp. The manifestation counter stays an ordinary
    counter, and the effect belongs to the exact battlefield appearance.
26. Lost Order of Jarkeld uses the native entry choice with one offer in
    two-player games. Store the chosen seat on the permanent and project it
    relative to the viewer in the policy fact row.
27. The sync through `11335678a` keeps the MTG-589 notes, coverage counts,
    and tour. The parent’s publication checks and search budget decision
    remain at `11335678a:scratch/report.md` and
    `11335678a:scratch/questions.md`.
28. Complete the reveal cost and targeted shuffle together. Scoped naming
    and public piles continue in the next pass because they change the
    membership and visibility of decisions shared with other consumers.
    The installed cp313 catalog measured 91 artifact names in 81 separate
    runs across 1,293 rows. The 64-offer naming prompt cannot use one offer
    per artifact or one group per contiguous artifact run. Keep global name
    rows and make scope membership explicit when grouping filtered names.
29. Silvergill Adept's mana branch contributes to the total before reductions.
    Freeze the difference between the two reduced totals at announcement.
    Loaming Shaman uses the existing shuffle batch binding, including for an
    empty batch.
30. Artifact names use a balanced slice of eligible names. Group bounds and
    leaf joins keep their full catalog rows. The appended flag lets both
    policies use the exact artifact subsequence and lets the archive reader
    expand prior four-column name rows with a zero.
31. Fact or Fiction uses the native split and choose actions with the opponent
    as splitter. The public group labels the existing wire buckets First and
    Second. Record the five reveals and their library positions before the
    first split action so observation and sampling share the same evidence.
32. Dispossess says any number. Its search may stop with a public match left
    in the graveyard. Splinter's search for all matches still requires the
    public finds.
33. The sync through `56d7463c6` keeps the MTG-589 plan, report, review page,
    and tour. The parent's review and decisions are recorded at
    `56d7463c6:scratch/concept-review.page.html` and
    `56d7463c6:scratch/questions.md`. Cast admission shares one priced cost
    and includes the reveal-or-mana surcharge before reductions when no
    eligible reveal is available.

- Pass 3i treats each crew contribution as one occurrence under CR 702.122b.
  The card binds the crewed Vehicle from the event. This keeps the modifier on
  the exact battlefield appearance. If the Vehicle leaves, its next appearance
  never receives the modifier.
- Tapestry Warden's combat and station abilities share the same power and
  toughness comparison. Each remains a separate printed static ability so
  effects can grant, copy, or remove them independently.
- Record the three Pass 3i examples as `tested` after their directed tests
  pass. The pass's prior note about keeping rows in `needs` applies to
  mechanics that still lack a faithful example.
- The crew payment stops at the first contribution that reaches its power
  threshold. CR 702.122a also permits additional creatures in the same cost.
  Two Motorists and a crew-3 Vehicle make that choice observable through two
  separate bonuses. A complete crew offer needs a way to finish payment
  after the threshold while still offering more contributors.
- The sync through `7cb033f69` keeps MTG-589's entry replacement sequence,
  previous-turn cast record, and combat and station rules. Those paths use
  MTG-588's source-aware predicate matching. Entry predicates see the added
  card type on the prospective face. The parent's predicate and receipt
  decisions remain at `7cb033f69:scratch/questions.md`.

## Pass 4 decisions

- Use the `cr-effects` suffix for the v37 receipts within the existing
  conformance corpora. The manifest, Phase matrix, and prior receipts keep
  their recorded identities.
- Keep the verified Scryfall shell rows for existing names and add the 32
  missing entries from the prior passes' debut-printing snapshots.

## Pass 5 review choices (2026-12-01)

- Crew/saddle: native finish action once the threshold is met, beside further legal taps (review Q1 → a).
- Archive: one verified upcast for the full stacked-base v11 schema with documented defaults (Q2 → a).
- Copy for each target: collect the copy controller's order in the resolving frame, then publish (Q3 → a).
- The copy choices name the next copy to resolve, so the completed order
  enters the stack in reverse. Crew and saddle reuse `PayCost` for finish
  and complete automatically when there is no legal additional tap.

- The sync through `186c0f405f` keeps MTG-589's plan, report, review and
  tour. MTG-588's review and plan remain at
  `186c0f405f:scratch/concept-review.page.html` and
  `186c0f405f:scratch/plan.md`. The merged statics keep both the hand
  visibility rule and the library-top access check.

## Pass 6 review choices (2026-12-01, headless)

- Revealed hands: one native viewer-scoped hand query feeds observation, text capture and search; evidence is written to `SeenLedger` at the rules boundary while visible (review Q1). Alternative passed over: Python allowlist for Telepathy.
- Crew/saddle: pending cost holds the chosen contributors; all taps apply at finish on one pre-payment board (review Q2). Alternative passed over: lookahead over live taps.
- Copy order: committed prefix projected as viewer-safe object references with offer aliases (review Q3).

- The sync through `143d6edb6` keeps MTG-589's plan, report, review and tour.
  MTG-588's notes remain at that revision. Exhaust tracking runs inside the
  shared announcement boundary, and the combined conformance receipts use
  the `cr-effects-announcement` suffix.

- Capture v7 binds the hand object references. The text reader keeps its
  historical permission checks for captures v3 through v6.
- Academy places inspected hand cards on the owner's hand ribbon. Copy
  order entries expose the permanent's inspector and show the public object
  number when two permanents have the same name.

- The sync through `dffe296b8` keeps MTG-589's plan, report, review and
  tour. MTG-588's notes are available at that revision. A single library
  inspection method covers the full pending order, and real shuffles
  retire revealed appearances before restoring fixed arrival positions.

## Pass 7 review choices (2026-12-02)

- Scalar evaluation carries `viewer_frame_version` in the game record's
  evaluator context. An absent version reads the original projection. Replay
  reads the current version's native continuation before committing the action.
- Pending copy targets use the copied choices and face, with an identity
  allocated at publication. The new suspended-state encoding uses hash
  version 38. The version-37 receipts remain at their original paths.
- The crew witness puts a +1/+1 counter on one Hill Giant so both Giants are
  distinct legal offers. The rail uses the selected entry's public board number
  when the battlefield contains a duplicate name.

- The sync through `5cbf69c3c` keeps the MTG-589 report and reading order.
  MTG-588's compression checks and tour are at that revision. The chooser
  uses shared library inspection for public piles and only the face-up cards
  for private piles.

## Pass 8 review choices (2026-12-02)

- The viewer context uses an optional `retarget` field. Chosen targets keep
  their slot even when the appearance is unavailable. The Keep entry follows
  the native legal offer and has a nullable target, so an expired target and
  the absence of a Keep offer remain distinct.
- Scalar records write `native-decision-context-v2`. The v1 reader projects
  the original context and preserves its target summary text, and the reader
  for unversioned records still uses the original frame projection. The
  retarget field is additive in the Experience and decision capture schemas.

## Pass 9 choices (2026-12-02)

- `native-decision-context-v2` is branch-only, so Pass 9 changes its retarget
  projection in place rather than adding v3. Concept-review question 3 is
  answered by that: no retained Arena evidence binds v2.
- A pending copy whose original left the stack is identified by its captured
  public label alone (concept-review question 1); revisit if review finds two
  same-named pending copies in one decision.
- Academy prints the native stack ID beside each entry referenced by the
  current target choice. The same number appears in Keep and Target labels.
- The sync through `0a3dd1f95` keeps the MTG-589 coverage report and links
  MTG-588's second QA results by revision, as its test counts describe the
  parent branch.
- The sync onto main at `b593967e8` keeps MTG-589's plan, report, review,
  and tour. The inherited MTG-588 QA and ship-review artifacts are available
  by revision in the report.

## Pass 10 choices (2026-12-02)

- Stack-target labels and live retarget prompts show the stack ID. Keep labels
  show the inherited object's display ID. These labels use native references
  directly and need no name matching in the browser.
- Arena v2 appears only on this branch, so the projection keeps that version.
  The existing v11 execution relations encode the next inherited target.
  Experience and capture retain their existing schema shapes.

## Decision pass 7 (2026-12-02)

- Advanced instead of iterating on the `f85e4a4d1` review's three findings (decision-memory retarget timing, stack-ability identity in memory, Academy Keep inspection). Alternative: an eleventh pass. Passed over because none breaks promised behavior or leaks private information, passes 5–10 each surfaced new identity findings beyond the CR-example scope, and the plan already deferred identity findings outside the verified projections. Ship-review should propose one follow-on Task for them.

## Compression choices (2026-12-02)

- Give each CR 613.4d ledger row its own test name so a failing case identifies
  the affected example. The three tests share the same starting position.
- Use the stack as it stands before a target choice as the witness for when
  a copy appears. The shared fixture already contains two unrelated spells.

## QA (2026-12-02): retained activated ability keeps its finalized cost

`copy_activation` (`managym/src/flow/play.rs`) now clears the layer-stamped
spending context (`mana_cost.purpose`) from the ability a copy retains
("except it has this ability"). It still copies the finalized cost, so a cost
reduction active at activation time would stay in the copied text. CR 707.9b
says the copy has the ability as written. This is unverified: no QA case
reduced the 'Dane's {1}. Assumed out of scope; a follow-up would take the
retained ability from the source's unfinalized layer view.

## Pass 11 implementation order (2026-12-02)

- Put transform predicates and cast history in the first slice. Both prior
  CI token failures traced to face names stored as text, including Python's
  `286565959` for Huntmaster of the Fells. The shared predicate encodes
  these names as definition references.
- Add the previous active seat with the remaining observation layout work.
  That keeps its viewer and archive projections in the same change.
- For the retained-copy witness, Training Grounds cannot reduce a generic
  `{1}` cost below one. Use an injected self-cost reduction for the exact
  `{1}` case, or an increased fixture cost with a registered reducer.

## Pass 11 copy convergence

- Use a source-power reduction and Aegis Turtle for the exact `{1}` witness.
  The reduction takes the 'Dane's activation to zero and the Turtle's zero
  power leaves the acquired text's cost visible.
- Use one entry copy replacement scoped to either the entrant choosing a
  model or another creature copying the replacement's source. Both apply
  through the same prospective entry and copy-counter code.
- Use one cast target filter with player and permanent subjects and an
  explicit quantifier. “Only” requires a single distinct target and still
  permits that same target in multiple clauses.
- Take MTG-543's affected-object selector now. Keep indefinite copies in the
  existing object form. The layer-1 record and durations move together in
  MTG-543, which also updates copy ordering, observations, and state identity.

## Pass 11 preceding active seat

- Store the outgoing active player with the cast lists in `TurnCasts`.
  Project its public ID and mark the matching viewer-relative policy row.
  Opening observations omit the ID and carry two zero flags.
- Keep both prior packed v11 layouts readable. The reader appends a zero flag
  to archives from before the seat was stored, since their rows cannot identify
  it after an extra turn.
- Use two named creature offers and an excluded land offer for the heuristic
  cutoff witness. This position keeps the choice at the boundary as the
  catalog grows.

## Concept review 853fa97c1 (headless answers)

- Q1: no ObservationBatch archive from f0096d010..45563971c is retained evidence (branch-only commits); drop the middle decode layout.
- Q2: skip default `turn`/`aggregate` in `TurnHistory` serialization (recommended; matches MTG-542's two-field form). Alternative: always write four fields. For ship-review.
- Q3: leave `SpellTargetQuantifier::Any` (MTG-542 already uses the name).

## Main sync at 9efb2bf98

- Accept the coverage `MEMORY.md` deletion from MTG-663. The 15 follow-on
  proposals are in [the task report](report.md#proposed-follow-on-tasks).
  Saving them to Wave memory publishes a separate plan ref, so leave that
  write for after the owned sync.

## Pass 12 receipt identity

`ContentPack::content_digest` hashes serialized definitions. With the shared
cast count and defaulted fields, record new active semantic and Academy proofs
under `cr-effects-cast-counts` and refresh the checked openings. Keep the earlier
v39 receipts at their original paths.

The compress pass returns Innistrad’s two upkeep triggers in front/back order. All four card definitions use both. The archive witness uses the recorded layout fingerprint directly and builds its later-turn row as soon as every decision memory table has data.

## Publication sync with FRA turn history

Keep the v11 column order from main and append the rules-example columns. The
archive reader recognizes both the FRA layout and the preceding pre-FRA layout.
Count spells and FRA's committed events through one `TurnHistory` program.
A shared completed-turn record carries its active player, casts and counters
across the turn boundary.

## Headless ship-review disposition

Keep the recorded direction in `ship-review-direction.md`: one PR, the
accepted rules vocabulary, and no new Tasks. The FRA sync closes the
completed-turn finding. VOW still owns its day/night consumer and uses
the shared record when it syncs. The Lost Days CI failure is a stale
witness at the new copy-order decision. Select the offered recipients
before reusing the existing receipt and capacity assertions.
