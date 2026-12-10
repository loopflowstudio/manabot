# Card definitions agent guide

## Authoring and catalog hygiene

- Author cards in `managym/cards/data/<set>.json` (first printing, sorted by `key`; basics `lea.*`), tokens in `data/tokens.json` (omit `scryfall_id` if unprinted), emblems in `data/emblems.json`, and meld results in `data/meld_results.json` ([JSON shape](../../docs/engine.md#cards-as-programs)). `build.rs` validates into `OUT_DIR/cards.bin`; run `MANAGYM_CARDS_FORMAT=write cargo test -p managym-cards --test catalog` from `managym/` to format.
- Put static abilities and spell costs in `StaticAbility` / `AlternativeCost` / `AdditionalCost` / `ManaPaymentAssist` (`{alternative_costs, additional_costs, mana_assists}`, `StaticAbility::SpellsHave{Alternative, Assist}`), never ad-hoc fields; check cast keywords with `Condition::CastWithKeyword`, not `Condition::Kicked` ([spell costs](../../docs/engine.md#spell-costs)). New behavior needs a rules-type variant plus a directed test in `managym/cards/tests/cards/<set>.rs`.
- Unrelated cards must not move state hashes, Academy fixtures, conformance receipts, or tactics admissions. Run `scripts/refresh_academy_fixtures.py` or `./scripts/record-conformance` (in place) only when `MATCH_STATE_HASH_VERSION`, rules, or a referenced card changes.
- After adding cards/melds/tokens, rebuild and run `scripts/refresh_card_fixture.py`. Fix mismatches against Oracle text; add `scryfall_exceptions.json` entries only when Scryfall is wrong, citing evidence in `reason`. [Scryfall check](tests/cards/README.md#scryfall-printing-check)
- Keep printing metadata out of definitions; run `scripts/cards/refresh_printings.py` for `printings/<set>.tsv`. Collations own booster membership for collated sets; keep `SHEETS` in `scripts/cards/limited_sheets.py` for uncollated sets only.
- Keep `managym/state/src/subtype.rs` aligned with CR 205.3m (not Scryfall); check creature types via `is_creature_type`.
- Test keyword-storage changes across word boundaries without widening frozen observations; non-evergreen keywords use fact rows.
- Support is definition (`DefinitionKind::Card`). Restrict sets via `world::set_cards`/`managym.set_cards`, never pack allowlists. Test status and known bugs never change eligibility (file bug Tasks).
- Test CR examples with the catalog cards they name (define missing cards alongside, or log missing mechanics in the CR ledger).

## Effects, triggers, and mana

- `Effect` is a verb over `ObjectSelector`/`EffectValue` — never `<Verb><Object>`, `<Verb>All`, or `<Verb>Value`. Share `ObjectClause` across `TargetSpec.objects`, battlefield-only `Chosen`, battlefield/public-zone `Each` (optional `BoundController`), and `EntryCopyScope::This`; keep `players`, `abilities`, `single_target` and targeting restrictions (hexproof/shroud/protection/ward, CR 608.2b) on targeting alone. Use `If` + `Condition::Moved` for "if you do"; flicker is two `Move`s over `Moved`; library `Move` with `library_end` reorders; `ShuffleAndPlace` shuffles and places (CR 701.24b). `Counter` reads exact spell/ability targets; multi-object `Destroy` is one batch with pre-batch triggers.
- `TriggerCondition` is an event over `Actor`/`TriggerSubject` — never `<Actor><Event>` variants; counts, predicates, recipients, and batching are fields. `Whose` supplies owner/controller restrictions for object clauses, trigger subjects, static/entry scopes, [attachment and target conditions](../../docs/engine.md#conditions), and damage, graveyard, and connive replacements. A gated ability ("as long as ..., has 'Whenever...'") is a `StaticAbility::Continuous` `GrantTriggered`; an event-time condition ("attacks while saddled") is `TriggerCondition::While`. CR 700.2 modes are `Program::Modes`, never an `Effect`; resolution-time picks are `Effect::ChooseOne`.
- Use `PlayTerms`+`PlayScope` for static play permissions, `PlayDuration` for object grants, `StaticAbility::PlayPermission` with `keyword` + graveyard `terms` ([play permissions](../../docs/engine.md#play-permissions)) for printed flashback/disturb/mayhem, and `Effect::MayCast(CastWindow)` for resolution casts.
- Build price adjustments with `CostModification`/`CostSubject` and spending limits with `ManaRestriction` (`subtype` predicate field); keep attack taxes and `StaticAbility::SpellsHave{Assist, Alternative}` outside `CostModification`. [Mana restrictions](../../docs/engine.md#mana-spending-restrictions)
- Wrap temporary restrictions/replacements in `Modification::Restriction` / `Modification::Replacement`; use `StaticAbility::PlayerHas` for player statics and nonempty predicates on filtered block restrictions ([continuous rules](../../docs/engine.md#continuous-restrictions-replacements-and-player-statics)).
- Fixed mana abilities on one card are **additive** (multiple produce all listed colors); a choice/dual land needs one `Effect::ChooseOne` mana ability (verify by paying a real cost). Mana abilities with extra instructions list output first; untargeted rest (`mana_suffix`) runs once off the stack before output choice (CR 605.3b).

## Testing traps

- Constructed-position helpers must clear viewer-knowledge facts invalidated by direct injections (library reorders clear positional knowledge; hand removals clear hand minima).
- `five_color_setup` holds 4 copies per card; a 5th `force_permanent_on_battlefield` returns an existing copy. `force_permanent_on_battlefield` skips entry events/triggers and leaves creatures summoning-sick — use `enter_and_settle`/`play_and_settle`, or `clear_summoning_sickness` / `ready=true`.
- With exact untapped lands, manual payment auto-finishes after its last choice; calling `pay_rest` then overruns into next priority.
- Finish native spending decisions in funded fixtures before passing priority or inspecting cast spells; call `spend_colorless` to preserve colors in `five_color_setup`.
- Drive a resolving spell/ability to test zone moves with mandatory choices (e.g., meld pair ordering); the resolution frame retains the move until committed.
