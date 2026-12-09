# Card definitions agent guide

## Authoring and catalog hygiene

- Define each card as one function in the set file of its *first* printing under `managym/cards/src/` (basics are `lea.*`).
- Put static abilities and spell costs in `StaticAbility` / `AlternativeCost` / `AdditionalCost` / `ManaPaymentAssist` (`PrintedCharacteristics.{alternative_costs, additional_costs, mana_assists}`, `StaticAbility::SpellsHave{Alternative, Assist}`), never ad-hoc fields; check cast keywords with `Condition::CastWithKeyword`, not `Condition::Kicked` ([spell costs](../../docs/engine.md#spell-costs)). New behavior needs a rules-type variant plus a directed test in `managym/cards/tests/cards/<set>.rs`.
- Unrelated cards must not move state hashes, Academy fixtures, conformance receipts, or tactics admissions. Run `uv run --extra dev python scripts/refresh_academy_fixtures.py` or `./scripts/record-conformance` (in place) only when `MATCH_STATE_HASH_VERSION`, rules behavior, or a referenced card changes.
- Use the first token printing's `scryfall_id` (`None` if unprinted).
- After adding cards, melds, or tokens, rebuild and run `uv run python scripts/refresh_card_fixture.py`. Fix mismatches against Oracle text; add to `scryfall_exceptions.json` only when Scryfall is wrong, citing evidence in `reason`. [Scryfall check](tests/cards/README.md#scryfall-printing-check)
- Keep printing metadata out of card definitions and digests; run `uv run python scripts/cards/refresh_printings.py` to update `printings/<set>.tsv`. Collations own booster membership for collated sets; keep `SHEETS` in `scripts/cards/limited_sheets.py` for uncollated sets only.
- Keep `managym/state/src/subtype.rs` aligned with CR 205.3m (not Scryfall); check creature types via `is_creature_type`.
- Test keyword-storage changes across word boundaries without widening frozen observations; non-evergreen keywords use fact rows.
- Support is definition (`DefinitionKind::Card`). Restrict sets via `world::set_cards`/`managym.set_cards`, never pack allowlists. Test status and known bugs never change eligibility (file bug Tasks).
- Test CR examples with the catalog cards they name (define missing cards alongside, or log missing mechanics in the CR ledger).

## Effects, triggers, and mana

- `Effect` is a verb over `ObjectSelector` and `EffectValue` — never `<Verb><Object>`, `<Verb>All`, or `<Verb>Value` variants. Use `ObjectClause` across `TargetSpec.objects`, battlefield-only `ObjectSelector::Chosen`, battlefield/public-zone `ObjectSelector::Each` (optionally narrowed by `BoundController`), and `EntryCopyScope::This`; keep targeting-only domains (`players`, `abilities: Option<AbilityTarget>`, `single_target`) and targeting restrictions (hexproof, shroud, protection from targeting, ward, CR 608.2b recheck) on targeting alone. Use `If` + `Condition::Moved` for "if you do"; flicker is two `Move`s over `Moved`; same-zone library `Move` with `library_end` reorders without a zone change, and `Effect::shuffle_and_place` handles shuffle with placement (CR 701.24b). `Counter` reads the exact spell or ability target; multi-object `Destroy` is one simultaneous event with pre-batch triggers.
- `TriggerCondition` is an event over `Actor`/`TriggerSubject` — never `<Actor><Event>` variants; counts, predicates, recipients, and batching are fields. `Whose` supplies owner/controller restrictions for object clauses, trigger subjects, static/entry scopes, [attachment and target conditions](../../docs/engine.md#conditions), and damage, graveyard, and connive replacements; build `DamageRecipient` through its constructors rather than `Matching` literals so player-only recipients stay canonical. Modal triggers use `TriggerProgram::Modes`, never an `Effect` variant. `TriggerProgram` serializes under the existing `effects` key.
- Use `PlayTerms`+`PlayScope` for static play permissions, `PlayDuration` for exact-object grants, [keyword constructors](../../docs/engine.md#play-permissions) for printed flashback/disturb/mayhem, and `Effect::MayCast(CastWindow)` for resolution casts.
- Build price adjustments with `CostModification`/`CostSubject` and spending limits with `ManaRestriction` (`CardPredicate::subtype(name)`); keep attack taxes and `StaticAbility::SpellsHave{Assist, Alternative}` outside `CostModification`. [Mana restrictions](../../docs/engine.md#mana-spending-restrictions)
- Wrap temporary restrictions/replacements in `Modification::Restriction` / `Modification::Replacement`; use `StaticAbility::PlayerHas` for player statics and nonempty predicates on filtered block restrictions ([continuous rules](../../docs/engine.md#continuous-restrictions-replacements-and-player-statics)).
- Fixed mana abilities on one card are **additive** (multiple produce all listed colors together); a choice/dual land needs one modal mana ability (verify by paying a real cost and checking remaining mana). Mana abilities with extra instructions list output first; untargeted rest (`mana_suffix`) runs once off the stack before output choice (CR 605.3b).

## Testing traps

- Constructed-position helpers must clear viewer-knowledge facts invalidated by direct injections (library reorders clear positional knowledge; hand removals clear hand minima).
- `five_color_setup` holds 4 copies per card; a 5th `force_permanent_on_battlefield` returns an existing copy. `force_permanent_on_battlefield` skips entry events/triggers and leaves creatures summoning-sick — use `enter_and_settle`/`play_and_settle`, or `clear_summoning_sickness` / `ready=true`.
- With exact untapped lands, manual payment auto-finishes after its last choice; calling `pay_rest` then overruns into next priority.
- Finish native spending decisions in funded fixtures before passing priority or inspecting cast spells; call `spend_colorless` to preserve colors in `five_color_setup`.
- Drive a resolving spell/ability to test zone moves with mandatory choices (e.g., meld pair ordering); the resolution frame retains the move until committed.
