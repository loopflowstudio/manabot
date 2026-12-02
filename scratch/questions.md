# MTG-588 assumptions and questions

Recorded during headless kickoff (2026-12-01). The defaults are in the MTG-588 plan at `57d537d90:scratch/plan.md`.

1. **Ledger status for Task 2 & Task 3 sections (Parts 2, 3, 609–616, 700–703/705+):**
   Marked `unreviewed` (renamed from `pending` per concept review) (with clear multiplayer/casual/procedure rows marked `out-of-scope`) rather than `needs`, so MTG-588 does not conflate deferred sections with verified missing engine mechanics. Guard test forbids `unreviewed` inside its reviewed-section list.
2. **Stickers (`123.6b #1`, `123.6c #1–#3`) and `Blatant Thievery` (`608.2f #1`):**
   Marked `out-of-scope` (Unfinity/casual stickers outside modeled competitive formats; Blatant Thievery requires 2+ opponents to exercise simultaneous multi-target control gain). `101.4 #1` (APNAP simultaneous sacrifice) applies in 2-player and is tested rather than excluded.
3. **Full-card fidelity gate on missing cards:**
   Cards that have any ability needing a whole new keyword mechanic (e.g. `Heart-Piercer Manticore` for Embalm, `Spitting Image` for Retrace, `Plague Spores` for Regeneration, `Stormscape Battlemage` for multi-kicker + Regeneration) stay `needs` rows instead of being authored with omitted abilities.
4. **CR 111.4 unnamed token naming (`Dwarven Reinforcements`):**
   Settled headless per concept review: ignored test + filed bug Task here; the rename (~50 tokens, naming vocabulary) is its own outcome.
5. **No content-hash or refresh script (Vision D):**
   Deferred out of MTG-588 per `scratch/design.md`.
6. **Concept review questions 1–3 (2026-12-01)** were unanswered; recommended answers (a) taken for all three — see plan "Concept review" section. Reversible until cards and tokens ship.

7. **CR 112.4 #1.** This example needs a stack continuous-effect model.
   The spell path reads colors from the spell's characteristics and the
   battlefield path applies color modifications to live permanents. No
   existing effect changes a spell's color and carries it into its successor
   appearance. The row records `stack-continuous-effects` as a missing
   subsystem, leaving the other Pass 1 examples independent of it.

8. **Pass 2 printing selection.** Use the regular printing when a card has
   showcase or etched variants in its debut set. Use the earliest paper
   token with the same characteristics, including the 2001 Magic Player
   Rewards Saproling.

9. **Worms of the Earth.** Keep CR 101.2 #1 and CR 608.3e #1 classified as
   needing land prohibitions and ordered optional payment. The land clauses
   in the plan cover the examples but leave the upkeep ability incomplete.
   The engine needs a choice in upkeep order that can accept two selected
   land sacrifices, accept damage or pass to the next player. Dryad Arbor
   has a complete definition and a separate land-play and mana test.
10. **Color exclusion.** Store a compact mask and serialize the excluded color
    names. A vector widened the inline `Game` past its existing size limit.
11. **Pass 4 receipt names.** The current checks had moved to the Foundations
    Special Guests recordings when this branch synced. Use `cr-examples` for
    the new semantic-kernel, authority and parity receipts and preserve the
    existing recordings.
12. **MTG-543 coordination (2026-12-01).** The coordination comment sent on
    behalf of Jack Heart says, “`cycling: bool` stays separate as an
    ability-kind/trigger marker (CR 702.29), NOT a cost part.” If MTG-543
    lands first, the sync should move `discard_source` to the replacement
    `PaymentCost` and preserve `cycling: true` and
    `FrameCompletion::Activated { cycling }`. MTG-543 has the reciprocal
    instruction if MTG-588 lands first. [PR #670](https://github.com/loopflowstudio/manabot/pull/670)
13. **As-built concept review questions (2026-12-01, at `71893a402`)** were
    unanswered; recommended answers taken: Q1 a (add `per` to block triggers
    here), Q2 a (delete `KeywordAction::Cycle`), Q3 all four small fixes.
    See Pass 5 of the MTG-588 plan. Reversible until the new trigger fields ship.
14. **Block declaration event.** Pass both trigger forms the completed
    declaration. Batch occurrences bind the creature named by the trigger
    subject. Per-object occurrences bind its counterpart in the assignment,
    and their conditions retain their serialized shape. The regression
    exercises the same distinction as CR 700.1. Its ledger section is deferred.
15. **Post-Pass-5 concept review questions (2026-12-01, at `f3455cf2f`)**
    were unanswered; recommended answers taken: Q1 a (replace `per` on block
    triggers with an optional predicate for the other creature, reversing
    question 13's Q1), Q2 all three small fixes. See Pass 6 of the MTG-588 plan.
    Reversible until the trigger fields ship.
16. **Third concept review questions (2026-12-01, at `cb31dcb94`)** were
    unanswered. The defaults were Q1 a (document `Restriction::CantBlock`
    as the spelling for who can't block and move the three empty-predicate
    definitions, including a token, in a separate Task) and Q2 a (add nine
    doc comments). See Pass 7 of the MTG-588 plan.
17. **Sync with split card targets.** Register `m3c` in the existing `m`
    set crate and mount the `m11` and `m3c` tests in its matching test root.
    The ledger keeps its set-based test names and checks all card test roots.
    Put Tarmogoyf's printed characteristics in the shared crate so its card
    and named token use the same definition across the two crates.
18. **Casting restrictions.** Store each prohibition with the player it
    affects when evaluating the board. Void Winnower’s test checks the same
    spell from both sides. The printed ability still names its actor.

## MTG-611

1. **Mana and cost commits during resolution.** No separate state-trigger
   check after mana-ability or tap/life cost commits inside a resolution
   payment. The resolving frame's next instruction checks the committed state.
   Only a condition that becomes true and false again within one payment
   would be missed; no card in the catalog does that.
   **Superseded by the concept review:** the Sunbaked Canyon probe misses
   exactly this (ends 18, expected 22). Pass 4 checks after each activation.

2. **Concept review questions 1–3** unanswered; recommended "yes" taken for
   all: completed actions own detection with the resolving ability kept on
   the stack; simultaneous picks commit together; occurrence identity comes
   from the retained stack entry.

3. **Concept review 2 questions 1–3 (2026-12-01, at `36776b00b`)**
   unanswered; recommended "yes" taken for all: complete-action owners check
   state triggers; grants carry exact slot; waiting occurrence, resolving
   link and copy status are projected in this Task (reverses the earlier
   deferral of review-1 finding 9). Reversible until the new projection
   tokens ship.

4. **Sync onto main.** Keep the active MTG-611 plan, questions and report.
   Look and Select uses the resolving frame for source-relative predicates
   and commits all picks together. Visible library tops refresh after each
   completed draw.

5. **Pass 8b copy column.** A copied triggered ability fills the existing
   v11 stack `is_copy` column rather than an appended one: the column already
   means "this stack object is a copy" and read zero for ability copies only
   because the engine left them out. The field is `is_copy` everywhere
   (`StackObjectData`, JSON, Python, experience, Academy); `copy` shadows
   pydantic's `BaseModel.copy`. The resolving-stack link is the root
   resolution frame's relation parent, not a new execution token, so no
   vocabulary row is added. Reversible until release.

6. **Concept review 3 questions 1–2 (2026-12-02, at `df06ef862`)**
   unanswered; recommended "yes" taken for both: every retained selection
   gives the sampler its source zone, eligibility and viewer knowledge (no
   pinning of unknown copies); Academy describes the waiting kind-7
   occurrence in its existing pending text, not a parallel queue.

7. **Concept review 4 questions 1–2 (2026-12-02, at `483457af4`)**
   unanswered; recommended "yes" taken for both: the native instruction owns
   a simultaneous move or tap across all its subjects (Elemental Teachings,
   Crashing Wave); the entry batch and library-bottom completion share one
   description of the inspected positions and eligibility. Alternative
   passed over: defer all detection until the spell leaves, which would hide
   the real empty hand between a discard and a draw.

8. **Pass 13 placement and audit choices (2026-12-02).** A trigger that
   placement certainly removes for want of a required target (CR 603.3d)
   leaves before the ordering prompt rather than being ordered: its order is
   unobservable. Clauses that can target an ability, and modal triggers, are
   kept for the ordinary prompt because placement can change their outcome.
   The `ForEachTarget` audit kept Zimone's counter doubling (each target
   reads its own counters) and Foggy Swamp Visions (a token per exiled
   card); every other per-target program now acts once over its targets.
   Reversible.


9. **Concept review 5 questions 1–2 (2026-12-02, at `a2cc8f041`)**
   unanswered; recommended "yes" taken for both, reversing #8's Visions and
   Zimone exceptions and pass 13's Clone repin: each printed instruction
   finishes across all its subjects and its result feeds the next
   (Visions: exile together, copy together, one delayed sacrifice; Zimone:
   one counter batch from each recipient's own pre-action counters); a
   sampled inspection fixes only positions the viewer's evidence justifies
   (public entrant and inspection size constrain the deal; unknown ranks
   are sampled; exact replay keeps original order). Card-program changes
   move catalog identity: check pinned pilot, refresh current fixtures, keep
   historical receipts. Alternative passed over: per-target loops, which
   publish intermediate states other abilities can see.

10. **Pass 14 choices (2026-12-02).** Foggy Swamp Visions copies
    `ObjectSelector::Moved` (the exile's arrivals) rather than filtering to
    arrivals in exile: no replacement in the catalog redirects a graveyard
    card's exile. A captured source-relative predicate is resolved to a
    concrete comparison at capture (`named`, `colors_any`, `subtypes_any`)
    instead of storing the source on `ObjectBinding`, which would have
    changed its serialized form and interchangeability walk; a missing
    source or entry choice names nothing (CR 201.2a). `ForEachTarget` was
    deleted rather than kept unused. Reversible.

11. **Concept review 6 questions 1–2 (2026-12-02, through `75dba2aa2`)**
    unanswered; recommended "yes" taken for both: a known printing at an
    inspected rank constrains which objects may occupy it (exact identity
    only for evidence that singles out the copy), keeping both duplicate-
    Clone worlds open and exact replay intact; a multi-permanent tap cost
    retains its chosen contributors in the continuation and taps them all
    when the component is complete. Alternatives passed over: hiding the
    unseen count only in Academy (policy and search would still see it);
    publishing the half-paid board, which records false triggers in games.

12. **Pass 15 choices (2026-12-02).** Crew (`TapPower`) follows the same
    whole-cost commit as `Tap` components: CR 702.122a taps "any number of
    untapped creatures" as one cost. Announced-cost picks stay on the
    receipt (the one owner of contributions) and are recognized as the
    untapped `How::Tapped` contributions; mana-ability picks live on
    `ManaUpfront.tapping`, which has no receipt. Placement treats an
    ability-targeting clause as satisfiable when any other independently
    placeable ability is in the same group, without checking that ability
    would be a legal target (`SpellOrAbilityWithSingleTarget`); the order
    choice it keeps always places that ability, so the prompt cannot
    repeat. Inspected ranks: rather than a separate constraint type, an
    evidence order of the library rearranges the group so every reader of
    a known rank sees the same thing from both roots. Reversible.

13. **Concept review 7 questions 1–2 (2026-12-02, through `ea747ecf1`)**
    unanswered; recommended "yes" taken for both: an inspected rank carries
    the exact appearance while continuously visible and only the remembered
    printing afterwards unless other evidence fixes the copy; the first
    forage pick commits to the forage route, and the board and receipt
    change once when the three-card cost (or Greatwurm's six counters)
    completes, retaining every pick needed to resume. Alternatives passed
    over: pinning every same-name observation to a physical card (discloses
    the private selection); catching the stale-object panic (fork keeps a
    different public history); per-pick payment (publishes false triggers).

14. **Sync with main at `a9d0d9a46`.** The Academy fixture inputs match on
    both parents. Refresh the generated positions using main's fixtures and
    the combined engine. Record the combined conformance under
    `state-triggers-token-names`; each parent's receipts stay at their
    recorded revision.

15. **Pass 16 choices (2026-12-02).** Delve still exiles each card as it is
    chosen (the `Mana` component's help, not in review 7); it is the same
    class of per-pick board change and could follow forage if a reviewer
    asks. Placement's putative abilities count only toward the number of
    ability targets and pass a `DistinctFromEarlier` lookahead; they still
    over-approximate `SpellOrAbilityWithSingleTarget` (an ability may have
    several targets), so a trigger removed in every order can keep a
    harmless order choice. Reversible.

16. **Concept review 8 questions 1–2 (2026-12-02, through `4fdff15da`)**
    unanswered; recommended "yes" taken for both: a proposed spell has one
    stack appearance from announcement through resolution, with its origin
    zone retained for costs and history; the payer may choose mana-first or
    counters-first when the order changes whether a watcher fires.
    Alternatives passed over: subtracting the spell from hand predicates
    (graveyard predicates, targeting and viewer projections stay wrong);
    reordering the queue in Academy only (search and replay miss one
    result). Placement findings take the permissive bound rather than an
    exact reachability search. Reversible.

17. **Pass 18a choices (2026-12-02).** The attachment lookahead reads every
    eligible host only while its host clause is below its minimum, not up
    to its maximum: spells and activations offer targets without a
    completion search, and past the minimum the player may stop with no
    attached partner. A "min 1, max 2" host clause therefore still rejects
    a bare first host (choose the equipped creature first); triggers keep
    every legal set through their set search. Reversible.

18. **Pass 18b counterexample (2026-12-02): offer prices must see the card
    on the stack.** With the move at announcement, a priority offer still
    prices a cast with the card in its origin zone. Gran-Gran ("noncreature
    spells cost {1} less with three or more Lessons in your graveyard") plus
    Iroh's {1} Lesson flashback and exactly three Lessons: the offer counts
    the Lesson being cast and prices it {0}; after the move only two count,
    it costs {1}, and with no mana the payment has no actions
    (`vector_env::tests::uniform_roots_cover_all_pairs_and_seats_with_exact_setups`
    crashes on an empty `PayOrNot`). Directed repro, ignored:
    `tla::gran_gran_does_not_count_the_lesson_being_cast`. The old engine
    was consistent (it priced both with the card in the graveyard) but
    CR-wrong (CR 601.2f fixes the total cost after the 601.2a move).
    Options for realign, none chosen:
    a. Price each candidate cast on a moved clone (exact; one clone per
       castable candidate per priority decision, a cost search and
       training pay on every decision).
    b. Thread a "departing object" through the cost path (`effective_spell_cost`,
       `check_condition`/`check_static_condition`, zone counts such as
       `count_graveyard_matching`, `controller_value`) so offer-time scans
       skip the card; exact for cost reads, no clone, wide signature change.
    c. Move at announcement but rewind an announcement whose cost becomes
       unpayable (CR 732-style reversal at the rules boundary); offers stay
       approximate, so a published offer can be a no-op.
    d. Keep the move at commit, as before, and instead make the
       `add_produced_mana` / payment-time state check read the spell as
       departed (the narrower fix review 8 passed over in #16).

19. **Concept review 9 questions 1–2 (2026-12-02, through `f9c204de5`)**
    unanswered; recommended "yes" taken for both: an exact game-local
    proposal (copy-on-write fork with the card on the stack) is the
    reference for every cast offer and payment preview, with cheaper
    queries only where they agree; the public stack object owns each
    completed announcement choice (spells now; nonmana activations
    deferred), the continuation only unfinished ones. Resolves #18 as
    option a. Scoped out to separate Tasks: activation stack appearance at
    announcement and activation admission over complete target sets
    (pre-existing; recurring placement/announcement findings). Reversible.

20. **Pass 19 choices (2026-12-02).** Cast prohibitions are checked on the
    parent before the proposal moves the card, as `begin_cast` does; with an
    X spell under a prohibition, `legal_x_values` therefore prices X with the
    card in its origin zone in both places. Alternative: check prohibitions
    on the proposal (and move `begin_cast`'s check after the move, which then
    needs an abort that undoes the move). `pay_rest` returns at a priority
    action space, so callers no longer guess from stack size whether an
    automatic payment already finished. Reversible.

21. **Pass 19b (2026-12-02): the proposal's cost needs a design choice.**
    With the layer board kept across the move, the exact proposal still
    costs ~1.45× release `bench_steps` against `6020296e2` (CI gate 10%);
    the residue is the fork itself (clone + drop ≈ 15% of samples) plus
    pricing on it. Choices: copy-on-write game storage (biggest change,
    helps search too), a debug-asserted fast path on the parent where the
    cast's pricing reads no origin-zone or stack contents, or recording the
    budget baseline with a reason. Not taken headless: each changes scope
    or the budget's meaning.

22. **Concept review 10 questions 1–2 (2026-12-02, through `32eef0046`)**
    unanswered; recommended directions taken headless: (1) grouped casts
    bind target choices enumerated on the proposal and fall back to
    sequential prompts when the binder cannot express a choice; (2) try a
    narrowly proven parent-board shortcut, debug-asserted against the exact
    proposal, before investing in cheaper forks; keep the 10% budget. This
    answers #21's first fork; if the shortcut cannot meet the budget, the
    shared-storage-vs-budget-record choice in #21 returns to Jack Heart.
    Review 10 also reverses #20: prohibitions and X legality must be proven
    on the proposal together (Rolling Thunder + Void Winnower + Teval).
    Reversible.

23. **R8 `Help.delve` keeps its spell id (pass 20, 2026-12-02).** Since the
    spell is on the stack before payment, the id no longer excludes
    anything; `cost_after_delve` now counts the graveyard without copying
    it. Turning the field into a bool would change the serialized `help`
    of every in-flight delve payment (`"delve": <object>` → `true`), which
    R8 says to keep, so the id stays as a serialized identity. Reversible:
    make it a bool together with the pass 23 digest rerecord if wanted.

24. **Pass 21 choices (2026-12-02).** Resolves #20 the other way, as
    review 10 asked: prohibitions and legal X are checked on the proposal.
    `begin_cast` proves them on a separate proposal before moving the card
    rather than moving first and undoing, so a refusal needs no rollback (one
    extra clone per cast while any prohibition applies). Grouped cast
    lowering trusts that the proposal's target set equals the native
    prompt's; when no prompt appears it accepts only a one-member set
    (otherwise `Invariant`). Reversible.

25. **Pass 22 choices (2026-12-02).** Targeting events are matched as soon
    as targets are declared (`process_game_events` in `finish_casting`),
    which also matches events the announcement emitted earlier (the move
    to the stack) before payment rather than at the next priority. Ward
    then waits as a pending trigger through payment. Academy matches the
    announced spell by `object_id` (falling back to the drawn card id);
    nothing in Academy changed for activations, which stay off the stack
    until paid (deferred Task). Reversible.

26. **Pass 23 R5 shape (2026-12-02).** Rather than a new `Payment` with
    a separate locked total and selection state, the existing `owed` order
    carries the payer's choice: in an unstarted counter-removal, discard or
    exile-from-hand step with payable mana owed, `PayCost` ("Pay {cost}
    first") moves the `Mana` step to the front; once spent it returns,
    owing nothing, behind the components still chosen
    (`Payment::mana_spent`). Sacrifice and forage keep their order (their
    `PayCost` already means "pay instead"), as do tap/crew steps (taps can
    pay the mana). No separate mana-ability window inside payment: floating
    mana at priority before casting gives the counters-first order with
    six untapped Forests. Adds a decision to every discard-cost cast with
    mana owed (Thrill of Possibility). Reversible.

27. **Concept review 11 questions 1–2 (2026-12-02, `66a6b50f6`).** Headless,
    recommended directions taken: (1) one native mana-ability window, then a
    choice among payable cost components — replaces #26's `PayCost` reorder
    (alternative, another meaning on `PayCost`, keeps source activation and
    cost commitment coupled); (2) the stack spell owns declared targets and
    the continuation carries only remaining division work (alternative,
    keeping `AnnouncedSpell`'s copy, leaves ward/viewers reading late).
    Serialized field meanings and receipts preserved. Reversible before ship.

28. **Pass 24 payment shape (2026-12-02).** Taken headless, reversible:
    (a) the spend-first `PayCost` is offered only while a state trigger is
    on the battlefield (`Game::has_state_triggers`); otherwise the order is
    unobservable and the chosen components are paid first, unasked, which
    keeps decision counts for ordinary sacrifice/discard costs. (b) "Forage
    or pay" and "sacrifice or pay" are decided before the window as
    `PayCost` (pay) / `Decline` (keep), taken unasked when one branch is
    payable; a fork now asks one more question when both are. (c) The
    window keeps one witness per component (first sacrifice candidate when
    every one could leave by its own mana ability; counter-holding
    creatures, most counters first): a line needing a different witness is
    not offered, and mana abilities that sacrifice other permanents or
    remove counters as their cost are not counted. (d) Mana made by a
    deliberate tap in the window still pays as it is made; only floating or
    automatically produced mana stays unspent until the spend step. (e)
    Several chosen components keep their announced order among themselves;
    only the mana's place is free. (f) The continuation frame's `sacrifice`
    relation and the decision context's `reserved_sacrifice` are no longer
    set by announced payments, since sacrifices happen when chosen;
    retiring them touches policy input and Academy consumers (pass 25).


29. **Pass 25 (2026-12-02).** Taken headless, reversible:
    (a) Requirement-level division (Rolling Thunder) now runs after every
    clause's targets are chosen and published (CR 601.2c then 601.2d);
    previously each clause divided before the next clause chose. No catalog
    card has two dividing clauses, so only the stack timing is observable.
    `AnnouncedSpell.targets` still duplicates the stack spell's targets
    while dividing and paying; retiring it touches payment projection and
    preview and is left for ship-review. (b) The continuation frame's
    `sacrifice` field and the decision context's `reserved_sacrifice` stay:
    frames parse with `deny_unknown_fields` and retained captures encode the
    relation row, so removal would break reading old evidence. New frames
    leave them empty; the field says so.

30. **Concept review 12 questions 1–3 (2026-12-02, `c982a806c`).** Headless,
    taken as recommended, reversible until shipped: (1) every payment offer
    guarantees a complete legal continuation and every distinguishable first
    choice is offered (alternative: one preferred reservation; it hid a
    marked Treasure and admitted Ramos at six counters). (2) Manual and
    automatic production both end in the pool; the payer orders components
    after the window (alternative: keep early commit; it changes the
    six-Forest result). (3) Nonmana activations get a stack appearance at
    announcement in this Task (alternative: defer to a separate Task and move
    the sacrifice back to the end; that loses the transient state Feed the
    Cycle now observes). Once shipped, Command meanings and saved tokens
    become compatibility obligations — ship-review should confirm (3).

31. **Pass 26 activation shape (2026-12-02).** Taken headless, reversible:
    (a) The announced ability is found as the top stack object while the
    open announcement is `Announcement::Ability` (`Game::announced_ability`);
    `Operation::Activation`/`ActivatedTargeting` carry no stack id, since
    their borrowed feasibility probes have none. Only mana abilities can be
    activated meanwhile, and triggers wait for priority. (b) A source's {T}
    is paid when payment begins (`begin_payment`), before chosen
    sacrifices, so an animated Ravenous Amulet can tap and sacrifice
    itself; the source can no longer tap for mana inside its own window.
    (c) `attached` is read at announcement, not after costs. (d)
    `record_activation` runs at completion only while the source remains.
    (e) `FrameCompletion::Activated` names the stack ability by id; the
    effect-execution projection reads the same fields from the stack entry.
    Academy marks the native top entry and keeps the synthetic row only
    for older recordings.

32. **Pass 26b T7 (2026-12-02).** Taken headless, reversible: the pending
    division and payment no longer serialize targets, clauses, divisions or
    shares inside `spell`; the division's assigned shares are
    `DivideAmongTargets.target_shares`. Continuation and effect-execution
    projections write the same keys from the stack spell, so retained
    captures keep their meaning, but `pending_choice_digest` and state
    digests at a division or spell payment move (pass 27 rerecords). The
    retained-hidden-payment fixture now pays for a spell on the stack: a
    spell paid from hand or face-down exile is no longer a reachable state.
    `Operation::Activation` still carries its targets until payment
    completes; T7 covers spells only.

33. **Pass 27a T1/T6 shape (2026-12-02).** Taken headless, reversible:
    (a) A `WindowWitness` (`flow/mana/window.rs`) is one way of keeping
    what the components chosen after the window need: permanents that stay
    (sacrifice, forage Food) and counters that stay on creatures (any
    kinds; a mana ability removing one kind spends only what the hold
    leaves, `ManaCounterCost.others` first). A creature is "fragile" when
    one of its own mana abilities sacrifices it or removes its counters.
    (b) The pending payment's model holds the first witness whose mana is
    still payable, read again from the board at every model build; when
    none is payable it holds the first. (c) Window offers are the union
    over payable witnesses (first witness's order); mana-ability legality
    accepts any payable witness. (d) At most 32 witnesses per payment
    (`WITNESS_LIMIT`); real boards have one or two. (e) Mana abilities
    that sacrifice *other* permanents (Ashnod's Altar shape) are still not
    counted: `ManaActivation` has no such cost. (f) The Greatwurm route at
    priority asks the same witness question (`can_pay_mana_and_life_keeping`);
    its helped (convoke/delve) path keeps the plain count check.

34. **Pass 27b T2 shape (2026-12-02).** Taken headless, reversible:
    (a) Mana made in the window is never committed early; it stays in the
    pool until the spend after the window (`commit_produced_mana`,
    `cost_after_produced_unit` and `ManaProduction::Bonus.commit_start`
    deleted; mana-choice collapsing compares `(next_pool, cost)` for both
    announced and resolution payments). (b) After a production the window
    closes on its own only when spending the whole pool, plain mana only,
    pays exactly what is owed (`Game::advance_after_production`); with
    surplus, a rider or a waterbend cost the existing offers decide
    (`[PayCost]` alone still closes). This keeps every option the early
    commit offered (Carnelian Orb's kept unit). (c) Not done: moving
    convoke/improvise/delve/waterbend contributions after the window
    (601.2h). Help taps still pay a pip in the window, so
    `coupled_help_tap_enables_the_mana_for_a_colored_pip` is unchanged;
    reordering help is a separate decision with its own UX cost.
    (d) The payment instruction text now says mana waits in the pool;
    Academy choice-navigation fixtures need the refresh with pass 27's
    rerecord.
