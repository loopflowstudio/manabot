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
