# MTG-579 questions

- VOW ledger location: no VOW ledger existed (MTG-578 not landed). Created
  `.lf/wave/coverage/research/coverage-2026-12/sets/vow.jsonl` in the fdn.jsonl
  row shape. If MTG-578 lands its own ledger elsewhere, merge rows there.
- Disturb mechanism test placed in `managym/cards/tests/cards/vow.rs` (catalog
  cards) rather than `rules_tests`, per "test a CR example with the catalog
  cards it names".
- Slice 2: `Decision::AttachOnEntry` still offers only permanents. An Enchant
  player Aura put onto the battlefield without a stated attachment (no card in
  this cohort does that) is prevented and stays in its zone rather than
  choosing a player (CR 303.4f). Extending the decision to `Target::Player`
  candidates touches action encoding; left for a later Task.
- Slice 2: `StaticAbility::EnchantedPlayerEntersTapped` sits beside
  `EntersTapped` and `OpponentsEnterTapped`. Unifying the three into one
  "enters tapped under [whose] control" variant needs `token_renames.rs`
  entries; deferred to keep pinned-pilot drift at zero in this slice.
- Slice 2: `AttachmentTarget` lives in `state/src/game_object.rs` beside
  `Target`/`ExactIds` (plan said permanent.rs). It stores the seat as `u32` so
  `Permanent` stays within its 168-byte inline ceiling; a permanent
  attachment serializes exactly as the old `ObjectId`, so existing digests hold.
- Slice 4: Academy's `PermanentRestriction` projection (permanent_details.rs,
  protocol schemas, UI badges) does not list `CantAttackAlone`; the card's
  text box shows it. Adding a badge needs schema + UI edits; left out.
- Slice 4: no new `PaymentCost::Exile { count }`: the existing
  `PaymentCost::ExileFromGraveyard { predicate, count }` (Kessig Wolfrider)
  already pays Fleeting Spirit's cost with reservation and batch exile.
- Slice 4: "attacking alone" counts attackers still in combat
  (`still_in_combat`): a departed attacker's row stays in `attack_targets`.
- Concept review Q2 (headless choice): an Aura attached to a player is drawn beside that player's life/avatar area (Arena's placement) rather than as a labelled entry in their support row. Reversible; flagged for ship-review.
- Concept review Q1 (open): if folding the three enters-tapped statics moves the pinned pilot even with `token_renames.rs` entries, declare the break for one variant now, or keep three variants until the next declared-break window? Slice 7 keeps the variants and files a Task in that case.
