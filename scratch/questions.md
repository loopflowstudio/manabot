# MTG-579 questions

- VOW ledger location: no VOW ledger existed (MTG-578 not landed). Created
  `.lf/wave/coverage/research/coverage-2026-12/sets/vow.jsonl` in the fdn.jsonl
  row shape. If MTG-578 lands its own ledger elsewhere, merge rows there.
- Disturb mechanism test placed in `managym/cards/tests/cards/vow.rs` (catalog
  cards) rather than `rules_tests`, per "test a CR example with the catalog
  cards it names".
- Slice 11: `Decision::AttachOnEntry` candidates are `Target`s, so an
  enchant-player Aura entering without a stated attachment offers the legal
  players (CR 303.4f) through the ordinary `ChooseTarget` player actions; no
  observation column changed. No catalog card reaches it, so the directed test
  strips Radiant Grace's "attached to target opponent".
- Slice 7 folded the three enters-tapped statics into
  `StaticAbility::EntersTapped { under: EntersUnder, predicate }`
  (`AnyPlayer`, `Opponent`, `EnchantedPlayer`; named after `Actor::AnyPlayer`
  rather than the plan's `Entering::Anyone`). Only `OpponentsEnterTapped`
  retires in `token_renames.rs`: `EnchantedPlayerEntersTapped` never reached
  `main`.
- Slice 2: `AttachmentTarget` lives in `state/src/game_object.rs` beside
  `Target`/`ExactIds` (plan said permanent.rs). It stores the seat as `u32` so
  `Permanent` stays within its 168-byte inline ceiling; a permanent
  attachment serializes exactly as the old `ObjectId`, so existing digests hold.
- Slice 11: `PermanentRestriction::CantAttackAlone` badge added (no short
  label; "Can't attack alone" fits like "Must attack").
- Slice 4: no new `PaymentCost::Exile { count }`: the existing
  `PaymentCost::ExileFromGraveyard { predicate, count }` (Kessig Wolfrider)
  already pays Fleeting Spirit's cost with reservation and batch exile.
- Slice 4: "attacking alone" counts attackers still in combat
  (`still_in_combat`): a departed attacker's row stays in `attack_targets`.
- Concept review Q2 (headless choice): an Aura attached to a player is drawn first in the enchanted player's support row, the slot beside their plate, with an "enchanting <player>" mark on the card. A separate slot inside the narrow plate column would need new layout; the first-row slot keeps the card's offers, preview and pile rules. Reversible; flagged for ship-review.
- Slice 7 (F4): the CR 508.1d case (a creature that must attack and can't attack alone, whose only possible partner is the last undeclared creature) has no catalog card. Build it with the first card that grants "attacks each combat" to another creature, with a directed test.
- Concept review Q1 (resolved): the enters-tapped fold left the pinned pilot unchanged, so no break or Task was needed.
- Card performance uses the synced merge base `1a9edbc7e` for the comparison. The original planning base predates the Blood and Vampire batch. On the Brine Comber board, vary Hallowed Haunting copies and hold the targeted creature, attached Auras and other listeners fixed so each size adds one cast trigger per additional Haunting.
- Engine measurement assumes one read-only layer pass is the useful lifetime for sharing Hallowed Haunting's creature recipients. Slice 8 tests that choice against the cold board and keeps the full scan as the debug reference.
- Sync with state-trigger capture replays both sides' identical Academy fixture
  commands on the combined engine. The `vow-disturb` conformance receipts bind
  the resulting catalog. Main's `state-triggers` receipts remain frozen.
- Slice 8 uses the post-sync pass start, `50595e8ec`, for both benchmark arms.
  The sync changed the Comber digests before the optimization. The earlier
  profile remains the evidence for choosing the recipient scan.
- Slice 9 treats the same effective controller, card type and count as the
  reusable question within an ability-layer batch. The first source uses the
  ordinary threshold evaluator, including its early stop.
- Slice 10 tests a single remembered threshold per batch. Interleaved
  controller, type or count changes evict the answer and use the ordinary
  evaluator. The four Comber boards measure how much reuse this retains.
- Compress keeps the 32-bit enchanted seat in the attachment enum so the
  permanent row retains its measured size and both host kinds keep their
  recorded identities.
- The post-Slice 12 performance comparison uses the PR merge base
  `88a57c219`. Its engine and content match the last synced main
  `caa8ecef3`. The Rallier control replaces only Militia Ralliers with
  Hill Giants, preserving the number of attackers and both forced attackers.
- The final compress pass keeps Aura entry offers in active-player order.
  The shared spell-target enumerator uses fixed seat order, so substituting
  it would change recorded choices when the other player is active.
- Publication sync uses main's `ControllersNextUntapStep` for both Chill of
  the Grave and Dreamshackle Geist. The active conformance receipts use
  `vow-training-disturb` for the combined catalog. The two batches' earlier
  evidence remains at the revisions that recorded it.
- The sync brought in a local main commit changing the ML Research Wave.
  The PR uses GitHub's main as its base and leaves those files at the base
  versions, so the design and workflow changes stay out of this card batch.
