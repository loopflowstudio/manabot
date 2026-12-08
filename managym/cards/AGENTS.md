# Card definitions agent guide

## Authoring and catalog hygiene

- Define each card as one function in the set file of its *first* printing under `managym/cards/src/` (basics are `lea.*`).
- Static abilities and additional costs are variants of `StaticAbility`/`AdditionalCost`, never new `PrintedCharacteristics` fields; new behavior is a rules-type variant plus a directed test in `managym/cards/tests/cards/<set>.rs`.
- Adding unrelated cards leaves match state hashes, Academy fixtures, conformance receipts, and tactics admissions unchanged. Run `uv run --extra dev python scripts/refresh_academy_fixtures.py` or `./scripts/record-conformance` (in place, never suffixed copies) only when `MATCH_STATE_HASH_VERSION`, rules behavior, or a referenced card changes.
- Set a token's `scryfall_id` to its first token printing (`None` only if unprinted).
- After adding cards, meld results, or printed tokens, rebuild and run `uv run python scripts/refresh_card_fixture.py`. Fix mismatches against printed cards and Oracle text; add to `scryfall_exceptions.json` only when Scryfall is demonstrably wrong, citing evidence in `reason`. [Scryfall check](tests/cards/README.md#scryfall-printing-check)
- Keep printing metadata outside card definitions and digests. After adding cards, rebuild and run `uv run python scripts/cards/refresh_printings.py <default-cards.jsonl.gz>` to update `printings/<set>.tsv`. Collations own booster membership for collated sets. Keep `SHEETS` in `scripts/cards/limited_sheets.py` for uncollated sets only (by set code or release date).
- Keep `managym/state/src/subtype.rs` aligned with CR 205.3m (not Scryfall's broader catalog); check creature types via `is_creature_type`, never by excluding other subtypes.
- Test keyword-storage changes across word boundaries without widening frozen observations; non-evergreen keywords use fact rows.
- Support is definition (world pool = all non-fixture `DefinitionKind::Card`). Restrict sets via `world::set_cards`/`managym.set_cards`, never per-pack allowlists. Test status and known rules bugs never change a card's eligibility (file bug Tasks).
- Test CR examples with the catalog cards they name (define missing cards alongside the test, or log a missing mechanic in the CR example ledger).

## Effects, triggers, and mana

- `Effect` is a verb over `ObjectSelector` and `EffectValue` — never `<Verb><Object>`, `<Verb>All`, or `<Verb>Value` variants. Use `ObjectClause` across `TargetSpec.objects`, battlefield-only `ObjectSelector::Chosen`, battlefield/public-zone `ObjectSelector::Each` (optionally narrowed by `BoundController`), and `EntryCopyScope::This`; keep targeting-only domains (`players`, `abilities: Option<AbilityTarget>`, `single_target`) and targeting restrictions (hexproof, shroud, protection from targeting, ward, CR 608.2b recheck) on targeting alone. Use `If` + `Condition::Moved` for "if you do"; flicker is two `Move`s over `Moved`; same-zone library `Move` with `library_end` reorders without a zone change, and `Effect::shuffle_and_place` handles shuffle with placement (CR 701.24b). `Counter` reads the exact spell or ability target; multi-object `Destroy` is one simultaneous event with pre-batch triggers.
- `TriggerCondition` is an event over `Actor`/`TriggerSubject` — never `<Actor><Event>` variants; counts, predicates, recipients, and batching are fields. `Whose` supplies owner/controller restrictions for object clauses, trigger subjects, static/entry scopes, `Condition::AttachedTo`/`TargetMatches`, and damage, graveyard, and connive replacements; build `DamageRecipient` through its constructors rather than `Matching` literals so player-only recipients stay canonical. Modal triggers use `TriggerProgram::Modes`, never an `Effect` variant. `TriggerProgram` serializes under the existing `effects` key.
- Author `Condition` checks through the canonical forms: `AttachedTo` (`attached_matches`), `Compare` over `EffectValue::TurnHistory` (`this_turn_at_least` / `turn_history_at_least`), `PermanentEnteredThisTurn(predicate)` / `AttackedThisTurn(predicate)` (`attacked_this_turn()`), and `TargetMatches { whose, another, predicate }` (`target_matches` / `target_controlled_by`) ([conditions](../../docs/engine.md#conditions)).
- Use `PlayTerms` with `PlayScope` for static play permissions and `PlayDuration` for exact-object grants. Keep printed play keywords named and use `Effect::MayCast(CastWindow)` for casts during resolution.
- Build price adjustments with `CostModification` and `CostSubject`. Build mana-spending restrictions with `ManaRestriction`, using `CardPredicate::subtype(name)` for a single subtype. Keep attack taxes and granted payment keywords outside `CostModification`. [Engine rules guide](../../docs/engine.md#mana-spending-restrictions)
- Wrap temporary restrictions/replacements in `Modification::Restriction` / `Modification::Replacement`; use `StaticAbility::PlayerHas` for player statics and nonempty predicates on filtered block restrictions ([continuous rules](../../docs/engine.md#continuous-restrictions-replacements-and-player-statics)).
- Fixed mana abilities on one card are **additive** (multiple produce all listed colors together); a choice/dual land needs one modal mana ability (verify by paying a real cost and checking remaining mana). Mana abilities with extra instructions list output first; untargeted rest (`mana_suffix`) runs once off the stack before output choice (CR 605.3b).

## Testing traps

- Constructed-position helpers must clear viewer-knowledge facts invalidated by direct injections (library reorders clear positional knowledge; hand removals clear hand minima).
- `five_color_setup` holds 4 copies per card; a 5th `force_permanent_on_battlefield` returns an existing copy. `force_permanent_on_battlefield` skips entry events/triggers and leaves creatures summoning-sick — use `enter_and_settle`/`play_and_settle`, or `clear_summoning_sickness` / `ready=true`.
- With exact untapped lands, manual payment auto-finishes after its last choice; calling `pay_rest` then overruns into next priority.
- Finish native spending decisions in funded fixtures before passing priority or inspecting cast spells; call `spend_colorless` to preserve colors in `five_color_setup`.
- Drive a resolving spell/ability to test zone moves with mandatory choices (e.g., meld pair ordering); the resolution frame retains the move until committed.
