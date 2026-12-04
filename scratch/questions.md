# MTG-716 questions and assumptions

- **Life payment reuses the number choice (Slice 1, reversible).** The plan
  named `Effect::OptionalLifePaymentX` plus a new `Decision::ChooseLifePayment`.
  Necrodominance instead composes `Effect::ChooseValue { kind:
  EntryChoiceKind::LifeToPay, effects: [draw ChosenNumber] }`: the existing
  `ChooseEntryValue` decision already offers a `NameScope` of numbers in
  groups of at most 64, binds `EffectValue::ChosenNumber`, and has labels,
  Scene operands and continuation codes. `LifeToPay` sizes its scope from
  `Game::payable_life` (0 while life is 0 or less or can't change, so
  skip_trivial removes the prompt) and pays the chosen life as it binds.
  Cost: `EntryChoice::Number` is a `u8`, so a payment stops at 255 life, the
  same bound `ChoosePaymentX` puts on X. Widen `EntryChoice::Number` if a
  card needs more.
- **`GraveyardMover::OwnedBy(Actor)` (Slice 1).** The plan's
  `OwnedMatching { owner, include_tokens, predicate }` had two fields no card
  uses; Necrodominance's "a card or token ... your graveyard" is ownership
  alone (CR 400.3). Add a predicate when a card filters what it exiles.
- **Statics, not player modifications (Slice 1).** `StaticAbility::SkipStep`
  and `StaticAbility::SetMaxHandSize` follow the plan. `ControllerHas(Modification)`
  was the alternative; it has no timestamp in the layer board's player
  modifications, which the hand-size fold needs.
- **The observed `no_maximum_hand_size` flag** stays a records-only flag, now
  false when a later "maximum hand size is N" overrides the record. The
  policy reads Necrodominance's five through its static token.
