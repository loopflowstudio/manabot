# MTG-716 questions and assumptions

- **Life payment reuses the number choice (Slice 1, reversible).** The plan
  named `Effect::OptionalLifePaymentX` plus a new `Decision::ChooseLifePayment`.
  Necrodominance instead composes `Effect::ChooseValue { kind:
  EntryChoiceKind::LifeToPay, effects: [draw ChosenNumber] }`: the existing
  `ChooseEntryValue` decision already offers a `NameScope` of numbers in
  groups of at most 64, binds `EffectValue::ChosenNumber`, and has labels,
  Scene operands and continuation codes. `LifeToPay` sizes its scope from
  the chooser’s life budget (0 while life is 0 or less or can't change, so
  skip_trivial removes the prompt) and pays the chosen life as it binds.
  `EntryChoice::Number` is a `u32`, so every payable amount is offered.
- **`GraveyardMover::OwnedBy(Actor)` (Slice 1).** The plan's
  `OwnedMatching { owner, include_tokens, predicate }` had two fields no card
  uses; Necrodominance's "a card or token ... your graveyard" is ownership
  alone (CR 400.3). Add a predicate when a card filters what it exiles.
- **Statics, not player modifications (Slice 1).** `StaticAbility::SkipStep`
  and `StaticAbility::SetMaxHandSize` follow the plan. `ControllerHas(Modification)`
  was the alternative; it has no timestamp in the layer board's player
  modifications, which hand-size ordering needs.
- **The observed `no_maximum_hand_size` flag** stays a records-only flag, now
  false when a later "maximum hand size is N" overrides the record. The
  policy reads Necrodominance's five through its static token.
- **`StaticAbility::Vanishing(u8)` (Slice 2).** The plan's `Option<u8>` is a
  `u8`: bare vanishing is `Vanishing(0)`, which puts no entry counters on.
  Entry counters come from the entering face beside loyalty and lore in
  `battlefield_entry_replacements` (one set per instance, CR 702.63b), not a
  registered replacement, so a copy that gained vanishing enters with them.
- **One static-to-trigger expansion (Slice 2).** `StaticAbility::keyword_triggers`
  gives Ward's and Vanishing's triggers; `PrintedCharacteristics::add_static`,
  content-pack registration and layer `GrantStatic` all use it. Copy
  exception `GrantStatic` now adds Ward's trigger too (no catalog card grants
  Ward through a copy). Registration now adds one Ward trigger per Ward
  instance rather than the first only.
- **`GameEvent::LastCounterRemoved` covers every kind (Slice 2).** Emitted by
  `Game::change_counter_total` (effects, costs, counter replacements, damage
  to planeswalkers and battles). The SBA paths that annihilate +1/+1 and
  -1/-1 counters and empty a 0-loyalty walker still write counters directly
  and emit nothing; no card triggers on those kinds. Existing games now record
  this event when stun, loyalty or other counters run out, which can move the
  Engine Budget digest.
- **Copy exception observation (Slice 2).** `GrantStaticIfAbsent` projects as
  `Modification::GrantStatic` in fact rows, so a duplicate of a creature that
  already has vanishing still shows the exception's vanishing 3 while its
  copiable values keep the original's. Its LLM text adds "if the copied
  object has no such ability".
- **`TargetSpec::AbilityOrSpellMatching` (Slice 3).** The plan's
  `StackAbilityOrSpell { ability, spell: Option<CardPredicate> }` with a
  three-way `StackAbilityKind` is `AbilityOrSpellMatching { ability:
  StackAbilityKind, spell: CardPredicate }` with `Activated | Triggered`
  only: no card needs "no spells" or "activated or triggered" (that is
  `TargetSpec::Ability`). Named beside `SpellMatching`. Folding `Ability`,
  `SpellOrAbility` and `Spell` into it would churn pinned-pilot tokens.
- **Mind Twist's X text (Slice 3)** reads "target player discards the
  announced value of X cards at random", the wording every X spell's
  generated text uses.
- **Austere Command and exile-until effects (Slice 4).** Banishing Light's
  "until this enchantment leaves" exile ends as it leaves (CR 610.3c), so a
  creature it held returns mid-resolution and a later chosen bullet can
  destroy it; the directed test asserts that. An older "When ... leaves,
  return" trigger (Oblivion Ring) would return it only after the spell.
- **Eye of Ugin reveals explicitly (Slice 4)** with `Effect::Reveal` over
  `Selected` before the hand move, like Loyal Tutor; several older tutors to
  hand omit the reveal.
- **Stress states (Slice 4)** live in `examples/bench_states/spg.rs` beside
  `vow.rs`. Both use the harness to advance, settle and reach trigger
  checkpoints. The measured boards are:
  `necro-pay-life` sets life to 16N (64/128/256, the last offering
  amounts past 255); `consign-replicate` builds its stack from Sol Ring and N
  Swiftspear prowess triggers; `flesh-duplicate-vanishing` copies N opposing
  Gray Ogres; `mind-twist-necro` discards N of 2N + 1 cards;
  `splinter-twin-board` untaps the Ogre between N activations.
- **The cube research ledgers** (`crucible.jsonl`, `gaelaria.jsonl`) are a
  dated roadmap snapshot and keep `"definition": null` for Consign to Memory
  and Mind Twist; the cards are now defined.
- **Consign sampling.** The ordinary four-world searches finish in milliseconds.
  For CPU attribution, use 16 worlds and four rollouts on the same decisions
  and four-step horizon. Use the ordinary four-world replies for instruction
  counts and score digests.

- **Hand-size ordering.** Static abilities supply all exact hand-size settings
  in the current rule types. Only player effects at or after the latest static
  setting can affect cleanup. The implementation keeps that timestamp and scans
  those records directly.
