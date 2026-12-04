# MTG-581 questions and assumptions

- **Cleave representation (Slice 1, reversible).** The plan's M1 named a new
  `PrintedCharacteristics::cleave: Option<CleaveDefinition>` field. CLAUDE.md
  says a cost is an `AdditionalCost` variant, never a new field, so cleave is
  `AdditionalCost::Cleave(ManaCost)` plus the cleaved text as
  `InsetSpell::Cleave`, cast as `SpellProfile::Cleaved`. Every existing
  profile path (offers, `spell_face`, stack face, copies, recorded spells)
  carries it with no cleave-specific branches beyond cost selection and the
  CR 118.9a refusals. Cost: a card can't have both cleave and an
  Adventure/Omen inset (no printed card does).
- **Spell-origin filter location (Slice 1, reversible).** The plan's M2 put
  `not_cast_from_owners_hand` on `CardPredicate`; it is a field of
  `TargetSpec::SpellMatching` beside `controller`, since both read the stack
  spell rather than the card, and predicate evaluators elsewhere
  (heuristic, layers) have no stack origin to read.
- **No archive fallback for `spell_profile` (Slice 1).** The archive schema
  digest hashes column names, dtypes and indices, not category sizes, so
  growing `spell_profile` to five codes leaves earlier v11 archives readable
  without a fallback layout.
- **Cleave label colors.** Offer labels print the cleave cost through
  `cost_label`, which orders colored pips WUBRG ("{X}{W}{R}" for Lantern
  Flare's printed "{X}{R}{W}").
- **Face-down record lives in `CastPermissions` (Slice 2, reversible).** The
  plan named `GameState::face_down_exile`; the record is
  `CastPermissions::face_down: Vec<FaceDownExile { object, viewer }>` so the
  inline `GameState` size is unchanged. Every face-down exile entry writes one
  (zones.rs); `is_face_down_in_exile` reads the record or a foretold/face-down
  grant, so grant-only engine fixtures keep their meaning. CLAUDE.md's "reads
  grants" note should mention the record at handoff. Foretell sets
  the owner as viewer; Flameshape keeps its conditional grant visibility. New
  verb `Effect::MayLookAtWhileExiled` ("you may look at that card for as long
  as it remains exiled"). Determinization's face-down exchange now rebinds
  these records and `exile_links` along with grants.
- **One printed set per transforming card (Slice 2).** `Game::printed_set`
  maps a back face to its front (`ContentPack::card_of_face`), so every
  linked ability printed on either face of a DFC shares exiles. Digests of
  games with back-face linked exiles change.
- **Per-source permission routes (Slice 2).** `PlayRoute::LibraryTopOnce(source)`
  (code 10) and `PlayRoute::ExiledWithSource(source)` (code 11) share the
  existing `spent_types` once-each-turn ledger with Muldrotha's route.
  `StaticAbility::PlayExiledWithSource(ExiledPlay)` carries the terms.
- **Cemetery triggers check the shared type as the trigger fires only.** Like
  Circle of Confinement, the "if it shares a card type" intervening-if is the
  trigger predicate; it is not rechecked on resolution (CR 603.4). Track as a
  follow-up if a counterexample matters.
- **Play route codes after syncing main.** Disturb already uses code 10 on
  main. Append LibraryTopOnce at 11 and ExiledWithSource at 12, and widen the
  action category to 13 entries. Cleaved remains spell profile 4.
- **Slice 3 found enchant-player Auras already on main.** `AttachmentTarget`,
  `PlayerSelector::EnchantedPlayer`, `can_enchant_player` (SBA 704.5m) and
  CR 303.4f player choice already exist (Sinner's Judgment, Radiant
  Restraints), so Slice 3 added only the scope
  `StaticScope::AttackingEnchantedPlayer`, the trigger recipient
  `DamageRecipientFilter::EnchantedPlayer`, `PlayerSelector::TriggeringController`
  ("that creature's controller", read through `ForPlayer`) and the spending
  reshape. The CR 303.4f put-uncast case for player Auras is covered by
  `radiant_restraints_returned_without_an_attachment_chooses_a_player`.
- **Spending is one enum (Slice 3).** `PlayGrant::any_mana: bool` became
  `spending: Option<ManaSpending { AnyColor, AnyType }>`; `Effect::GrantPlay`
  gained the same field. `ManaCost::pay_with_any_color` keeps {C} pips
  (CR 609.4b). Serialized grants with any-type spending now read
  `"spending":"AnyType"` instead of `"any_mana":true` (state digests for
  Azula/Tinybones grant games move). The viewer `any_mana` flag and column
  still mean any type; any-color spending shows through the permission's
  displayed cost, which is already the spent-as cost. No printed card has a
  {C} pip, so the {C} rule is a `ManaCost` unit test.
- **Player attachment columns (Slice 3).** The wire `attached_to` already
  carried the enchanted player's id, so no `attached_to_player` field was
  added; only the tensor lacked it. Appended `attached_to_me` /
  `attached_to_opponent` permanent flags with an archive fallback (pre-change
  schema `c990e2eb…`, read from main's extension at cf973bfd1, whose layout
  differs from this branch's base only in category sizes, which the digest
  does not hash).
- **Draw replacement without a proposed event (Slice 4, reversible).** The
  plan's `ProposedEvent::Draw` would have moved every draw onto event
  batches. Instead `ReplacementEffect::DrawInstead { who, effects }` is read
  per card by `Game::draw`, which stops before a replaced draw and hands back
  the replacement's frame (run as the source's controller) and the draws
  still owed. With several draw replacements the first in seat/zone order
  applies, without the affected player's CR 616.1 choice; only Eruth exists.
- **Kaya's doubling is a proposal-time multiplier (Slice 4, reversible).**
  `Modification::MultiplyTokens(n)` on a player multiplies a creation's count
  in `pending_event`, before printed token replacements. A replacement
  candidate needs a source object a player record lacks, and multiplying
  commutes with every token replacement in the engine, so the CR 616.1 order
  cannot change the result.
- **Extra-turn riders are a `during` program (Slice 5, reversible).** The
  plan's `ExtraTurn { damage_cant_be_prevented, lose_at_end_step }` flags
  became `Effect::TakeExtraTurn { during: Vec<Effect> }`: the instructions run
  from the spell's source as that turn's untap step begins
  (`TurnState::beginning`, consumed in `on_step_start`), so an end-of-turn
  record and a this-turn delayed trigger belong to that turn alone. Plain
  `TakeExtraTurn` callers use `Effect::take_extra_turn()`. Token streams of
  existing extra-turn cards gain the struct closer; the pinned pilot is the
  check. The pending turn's program is visible through the scheduled-turn
  continuation frame. State digests of games with pending extra turns move
  (`ExtraTurn` serializes as a struct).
- **"Damage can't be prevented" is a player record (Slice 5).**
  `Modification::DamageCantBePrevented` sits on its creator's player row
  (so it reaches shared effects) but means the whole game: prevention
  replacement candidates (`ReplacementEffect::prevents_damage`) and
  protection-from-everything are skipped while either player has it.
- **Number choice reuses `ChooseValue` (Slice 5).** No `Effect::ChooseNumber`
  or new decision: `EntryChoiceKind::Number { min, max }` rides
  `Decision::ChooseEntryValue`, the answer is `EntryChoice::Number`, read by
  `EffectValue::ChosenNumber`. A permanent never records a number, so the
  observation encoder writes no fact for one. `EachPlayerChooses` min/max are
  `EffectValue`s (token stream change for its two TLA cards).
- **Repeat passes are scopes (Slice 5).** Propagating every selection
  child's movement broke `destruction_count_survives_a_child_returning_one_of_the_destroyed_creatures`
  (a caller keeps its own "moved"). Instead `RepeatWhile` runs each pass as a
  child scope (`FrameCompletion::Pass`) and only a selection returning to a
  pass reports its movement (`FrameCompletion::Selection`).
- **Max hand size with no-maximum effects.** Any no-maximum effect or static
  wins over deltas regardless of timestamp (CR 402.2 has no ordering case in
  the catalog).
- **Slice 3 ABI pin.** `named_layout_matches_every_encoder_width` pinned
  `agent_permanents` at 64; Slice 3's appended columns make 66. Updated.
- **Exile-counter terms (Slice 6).** `StaticAbility::PlayExiledWithCounter(CounterExilePlay { counter, owner: Actor, own_turn_only, spending: Option<ManaSpending> })`
  uses Slice 3's `spending` enum rather than the plan's `any_mana` flag.
  `PlayRoute::ExileCounter` carries the terms, so the cast reads its
  spending from the route. Tinybones is `owner: Opponent, own_turn_only,
  spending: AnyType`; Grolnok `owner: You`.
- **Counter predicate is battlefield/LKI only (Slice 6).** `with_counter:
  Option<CounterKind>` matches permanents and their last known information;
  card-only (printing) matching still refuses it. Nothing needs exile
  counters through a predicate: Grolnok's permission reads
  `object_counters` directly. `EffectValue::CreaturesWithCounters` (Dai Li
  Agents) became `BattlefieldMatching` over the predicate and is retired.
- **Grant spell predicate is `spells` (Slice 6).** The plan's
  `GrantPlay::predicate` is `spells: Option<CardPredicate>` on both the
  effect and `PlayGrant`, checked per cast face with `matches_spell`; a land
  never passes it. Chandra's second +1 ("if it's red") filters the exiled
  card with `ObjectSelector::Matching` instead.
- **Attachment condition is `Condition::AttachedToYours { attachment, host }` (Slice 6).**
  The plan's `host: Scope` became "a host you control": the only reading
  any card needs.
- **Co-attacker is a trigger member (Slice 6).** An `AttackSize::Exact` per-object
  attack trigger emits `TriggerMember::AttackerWith(attacker, others)`; the
  others become the pending trigger's `remembered` when the effects read it,
  so Creepy Puppeteer selects from `Remembered`. Not tested: a creature put
  onto the battlefield attacking before resolution (it was never declared,
  so it is not in `others`).
- **`Paid(How::Exiled)` names the exiled card (Slice 6).** `select` follows
  an exile-cost payer to its exile successor (CR 400.7j), so
  `CreateTokenCopy { of: Paid(Exiled) }` copies the card Dollhouse's cost
  exiled. `BecomeCopy`'s own `Paid` reader is unchanged.

- **Slice 7 split.** Cards, directed tests and printing rows landed in this
  pass; the six stress recipes and the handoff checks (maturin, Python
  tests, fixture refresh, verify_plan receipt) are the next pass.
- **Printing rows by the script's rules (Slice 7).** `refresh_printings.py`
  needs the rebuilt extension; rows for the 17 new keys were computed from
  `/tmp/default-cards.jsonl.gz` with the script's booster set types and
  star bonus sheets (Thalia's `mul` printing → `mom`). Rerun the script at
  handoff and expect no diff.
- **Consuming Tide with one opponent (Slice 7).** "A card for each opponent
  who has more cards" is `If OpponentHasMoreCardsInHand: draw 1`, exact
  for two players; a multiplayer engine would need a per-opponent count.
- **"You may" with nothing to pay (Slice 7).** Stensia Uprising's optional
  sacrifice uses the established `OptionalPayment { Mana(default) }`
  idiom (Undead Butler): `Sacrifice { optional }` only applies to chosen
  permanents. Factored as `you_may` in vow.rs.
- **Red Human token.** `token.human_1_1_r` uses the first red 1/1 Human
  token printing (tavr), per the token id rule.

## Slice 7 handoff: printing refresh drift outside VOW (2026-12-03)
- `scripts/cards/refresh_printings.py /tmp/default-cards.jsonl.gz` changes no VOW, `dka.thalia_guardian_of_thraben` or `emn.splendid_reclamation` row. It does add ~57 `fra.*` rows and widen some `dom`/`mid`/`one`/`rav` rows that came in from main. Those rows belong to other sets' Tasks, so this branch leaves them out to avoid colliding with them. Assumption: the next printing refresh on main picks them up.

- **Concept review pass 1 (2026-12-03), taken headless — review at ship.**
  F1: Flameshape's conditioned look becomes a condition on the `FaceDownExile`
  record viewer rather than a renamed `PlayGrant` field. F2:
  `PlayExiledWithSource` loses its four terms (only Hauken's Insight uses it);
  re-add terms when a second card needs another combination.

- **Sync with Scene.** Academy fixtures on both sides use the same setups and
  Commands. Replay main's fixture inputs against the combined catalog and
  record conformance under `scene-vow-cleave-cemetery`, keeping main's receipts.

- **Pass 8 choices (2026-12-03), taken headless — review at ship.**
  F1: Flameshape's conditioned look is `MayLookAtWhileExiled { what,
  condition }` writing `FaceDownExile.condition`; `GrantPlay` keeps its
  `condition` for using the grant. The wire field
  `CastPermissionData.face_down` stays (published, `deny_unknown_fields`
  readers, learning-token extension) and is now derived: the grant's card
  is face down in exile per its record and the grant is not foretold, so
  existing token streams keep their values. F3: the Scene projection's
  exile permissions take the same `grant_permits_card` filter as the
  Observation, so Scene and v11 agree about Chandra's non-red cards.

## Card performance comparison

Used `d33f5d548`, the merge base with `origin/main` after the Scene sync,
as the reference for the branch regression check. Used the default curated
workloads for both revisions. The two example drivers and their curated
inputs have identical source at both commits.

For Dollhouse attribution, I used the existing 4/8/16 boards and the first
cold read at each `constructs` checkpoint for LLVM execution counts.
The read is shorter than the CPU sampler's 1 ms interval. Scoping counters
to that read excludes setup without enlarging the board or looping the workload.

### Sync with composed values

Use main's value evaluator for the merged catalog. Spell-cost pricing still
supplies Cemetery Prowler's cast-specific value, and By Invitation Only reads
the chosen number from its resolution frame. Rebuild generated fixtures from
main's recorded setups and Commands. Keep main's composed-value receipts as
recorded and use `scene-vow-cleave-cemetery-composed-values` for the merged
catalog.

For the Dollhouse performance pass, the comparison starts at the synced
commit `588583cda`. The pre-sync digest remains evidence for its original
catalog. Both whole-read measurements and catalog identities are in the plan.

For the post-sync review, use mainline parent `8e31d35e7` to measure the
cost of the card branch on curated decks. Use merge commit `588583cda`
to measure the cost of optimizing Dollhouse, since it contains both the
card and the composed value evaluator. The current head changes only tests
and scratch notes since that merge.

For the Dollhouse pass, key each controller's batch counts by the complete
`CardPredicate`, as activation discounts already do. This also shares other
source-independent `each_you_control` counts in the same power/toughness
modifier batch. The existing recursive `reads_source()` check covers nested
predicates. An entry projection or an independent debug rebuild scans afresh.

For the disjoint-batch pass, use the retained slice 1 release records and
probe binary as the baseline. The intervening commits changed tests and
notes. The Prowler comparison uses the same binary and the same three sizes
as Dollhouse, so both pricing and dependency selection get a behavior check.

### Compress pass

Keep one price on each visible card permission. Select the first permitted
spell in the engine's profile order and fall back to a permitted land with
no mana cost. Chandra exiling Twinmaw Stormbrood exercises the case where
only the Omen qualifies. Each legal cast still names its own profile.

### CI repair

The closed-deck privacy witness uses a three-card format with Lightning Bolt
as a lethal threat. The focused reproduction of the Linux timeout on
`235d7a072` spent its time enumerating coupled mana payments in native rollouts.
The restricted format keeps the privacy comparison between distinct true decks
and both belief samplers, and a below-draw score verifies a decisive rollout.
