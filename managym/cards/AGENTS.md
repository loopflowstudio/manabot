# Card agent guide

### Card definitions

Each card is one function in the set file of its first printing under
`managym/cards/src/` (the `managym-cards` crate; keys `<set>.<card>`; basics
are `lea.*`), returning the engine's own `CardDefinition` written in its rules
types (`Effect`, `Ability`, `StaticAbility`, `AdditionalCost`, `TargetSpec`,
`TriggerCondition`, …), which live in the `managym-state` crate
(`managym/state/`) and are re-exported as `managym::state`. Set crates compile the first-printing
files in place. `managym-cards` collects their definitions and exports
`managym_card_sets() -> CardSets`. The engine's `ContentPack` uses this
provider for cards, tokens, emblems, meld results and printing lookups. The thin top crate (`managym`,
`managym/src/extension.rs`) links `managym-engine` and `managym-cards`.
Keywords are `Keyword` variants held in a `Keywords` set (`Keywords::of(&[Keyword::Flying])`);
counters are `CounterKind` entries stored sparsely on the permanent.
That value is the only card representation: there is no authoring language,
compiler, IR or card JSON. What cards and tokens share (name, cost, types,
colors, keywords, abilities, costs, text, power/toughness) is one
`PrintedCharacteristics`, the object as printed before any continuous effect;
`Game::characteristics(id)` is the layered view computed from it. A
`CardDefinition` is `key`, a required `scryfall_id` (the Scryfall card id of
the printing in its set file) and `printed`; a transforming card's back face is
another `PrintedCharacteristics` on it. A static ability or additional cost is
a variant of `StaticAbility` or `AdditionalCost`, never a new field. Add the
function to its set file's `cards()`. New behavior is a new rules-type variant
(with a directed test in `managym/cards/tests/cards/<set>.rs`), never
card-specific logic. Rebuild the extension after card changes. A new definition
shifts the name-ordered definition ids. Refresh Academy fixtures with
`uv run --extra dev python scripts/refresh_academy_fixtures.py`. The script
replays each recorded offer and checks its label before writing the new digests.

Tokens are not cards (CR 108.2, 111.1). Each is a `TokenDefinition` (`key`,
an optional `scryfall_id` and `printed`) in `managym/cards/src/tokens.rs`,
listed in its `tokens()` and registered by `ContentPack` under keys of the
form `token.<name>`. Effects create tokens by key (`Effect::create_tokens("token.spirit", 1)`),
never by printed name, so two tokens may share a name (a plain 1/1 Spirit
beside TLA's `token.spirit`); give each its own descriptive key. A definition's
identity is its key, never its printed name: a deck entry names the one
eligible card of that name whatever tokens share it, and the learning catalog
binds manifest rows by key (`catalog_tokens()["keys"]`), using names for rows
with no key. A token's
`scryfall_id` is the id of its first token printing, or `None` only for a token
with no printing (Lita's Zeppelin). Deck admission, the world pool and card
support never accept a token. Each catalog row has an `ObjectDefinition`
with identity, `printed` and runtime object kind, plus a `DefinitionKind`
and `fixture` flag recorded by `ContentPack` at registration. Read the
catalog classification from those fields. Copy effects copy `printed`,
which excludes identity and object kind.
The cards crate's `tests/cards/scryfall.rs`
checks id shape, uniqueness and token keys offline; `tests/cards/check_scryfall.py`
checks face structure and printed fields (name, type line, mana cost, colors,
P/T, loyalty, defense) for non-fixture cards, meld results and tokens with an id
against exact Scryfall printings (paced live API or `--bulk` Default Cards
`.jsonl.gz`), never in CI
([Scryfall printing check](tests/cards/README.md#scryfall-printing-check)).

Set lookups combine each authored printing with the Scryfall reprints in
`managym/cards/src/reprints.tsv`. Limited booster lookups read `boosters.tsv`.
In `scripts/cards/limited_sheets.py`, use Scryfall's booster flags for the
main set. Use `WHOLE_SET_BOOSTERS` for an unflagged set only after verifying
that every card appears in its boosters. Select bonus sheets by set code,
release date (FRA Special Guests), or printing-ID fixture (TLE Source Material
and Foundations Special Guests). Keep printing metadata outside card definitions
and their digests. After adding cards, rebuild the extension and run
`uv run python scripts/cards/refresh_printings.py <default-cards.jsonl.gz>` with
a [Scryfall Default Cards download](https://scryfall.com/docs/api/bulk-data).

Subtypes stay printed names; `managym/state/src/subtype.rs` is the one CR 205.3
table of their categories. Its creature list follows CR 205.3m, including legal
choices absent from the installed cards. Use the rules list for updates;
Scryfall’s creature-type catalog also includes names outside that list.
Add a new subtype there (the cards crate's
`every_authored_subtype_has_a_category` fails otherwise), and read creature
types through `is_creature_type`, never by excluding other subtypes.

Declare a parameterless keyword once in the rules enum's `keywords!` declaration
and use `Keywords::of`. Storage grows with the vocabulary; append variants to
preserve present-keyword serialization order and values. When changing storage,
test membership, union, removal and copy independence across word boundaries
without inventing mechanics, widening frozen observations or regenerating
evidence to hide a regression. A new mechanic still needs behavior, learning
tokens and every shared observation path; non-evergreen kinds use fact rows.

Learning tokens derive from the same definitions (`cards/tokens.rs`,
`managym.catalog_tokens`), so a new variant reaches the policy without a
vocabulary edit. A registered token key uses the Rust field `token` and
serializes as `token_name`, which the catalog encoder joins to the token's
definition row. Every mechanic must be observable in both the observation
tensor and the tokens: extend the exhaustive guards in
`managym/cards/tests/cards/observability.rs` (keywords, permanent and player status, `Effect`,
`TriggerCondition`, `Ability`, `StaticAbility`, `AdditionalCost`) and give the
mechanic a directed test there. Static and cost rows name a real card and its
behavior test in `tests/cards/<set>.rs`, which the guard checks.

Support is definition: the world pool is every defined card from every set.
Retained `Decklist` records include the diagnostics of their original admission.
For explicit current-world re-admission, parse `Decklist(record.source,
record.filename)` before admitting; passing the retained record keeps its old
issues. Preserve the original record and source bytes as evidence.
Deck entry requires a registered `DefinitionKind::Card` with `fixture == false`.
Restrict to a set with `world::set_cards` /
`managym.set_cards`, never with per-pack membership lists. Tests never qualify
or gate a card. Known rules bugs never
block previously playable cards from play; track those defects as bug
Tasks. Test a Comprehensive Rules example with the catalog cards it names.
Define a missing card alongside the test. If it needs a whole new keyword
mechanic, record that mechanic against the example in the ledger. A test about one card goes in
`managym/cards/tests/cards/<set>.rs`, the set file of that card; engine rules
stay in `managym/tests/rules/`, and shared scenario helpers live in
`managym/tests/support/`. Keep decklists separate from behavior. Constructed
position helpers discard facts their injections can invalidate: direct library
reorders clear positional knowledge, and removing hand cards clears hand
minima. Ordinary rules moves update facts through the engine hooks. Viewer-knowledge writes use
`TrackedState`'s narrow accessors: they do not invalidate layered-characteristic
or mana caches. Keep long printed text in
a local `text_box` binding so rustfmt can format the definition.
`Mana::parse` reads production such as `"WU"`. `ManaCost::parse` reads printed costs such as `"{W}{U}"`.
The default pack registers every definition in name order (`cards/content_pack.rs`).
Card tests in `managym/cards/tests/cards/<set>.rs` run under the root named
for the set's crate. Card and rules tests share `managym-test-support`, which
depends only on the engine. In `managym/tests/support/`, `game.rs` builds
scenarios, `play.rs` drives them, `inspect.rs` reads them and `cards.rs`
holds shared card assertions. [Card rebuild measurements](../../docs/benchmarks/card-rebuild.md)

`five_color_setup` decks hold four copies of each listed
name; a fifth `force_permanent_on_battlefield` of that name returns an existing
copy, so list another card when a test needs more. `inspect::keywords` reads
the layered characteristics, including static grants. `force_permanent_on_battlefield` places
a permanent without an entry event (no triggers or turn history); `enter_and_settle` and
`play_and_settle` enter through the zone move.

A forced creature starts summoning-sick. For a constructed position that
needs an immediately available attacker or tap source, use
`clear_summoning_sickness` or native `scenario_force_battlefield(..., ready=true)`. With exactly enough untapped lands a
manual payment finishes itself after its last object choice; calling `pay_rest`
then overruns into the next priority. Read a new card's printing with `curl`
from `api.scryfall.com` (the framework Python has no CA bundle), two seconds
apart on `cards/search`, and append its row to
`managym/tests/fixtures/scryfall_cards.json` with the fixture's eight fields.
Append the text: the fixture repeats some names, so loading and re-dumping
the JSON silently drops rows.

Funded fixtures must finish native spending decisions before passing priority
or inspecting a newly cast spell. Call `spend_colorless` explicitly to preserve
the colors in `five_color_setup`; tests of color, restriction, rider or expiry
choices select their intended native offer.

Drive a resolving spell or ability to test a zone move with a mandatory
choice, such as ordering a departing meld pair. Its resolution frame retains
the move until the choice commits.

### Effects and abilities

An `Effect` is a verb over an `ObjectSelector` (`This`, `Target(spec)`,
`Triggering`, `Attached`, `CreatedThisWay`, `Grantor`, `Moved`, `You`,
`Chosen { predicate, except }`, `Each { of: Scope, predicate, except,
max_mana_value }`), never a `<Verb><Object>` or `<Verb>All` variant:
`PutCounters { on }`, `Sacrifice { what }`, `Move { what, to }`, `Tap { what }`,
`Destroy { what }`, `DealDamage { amount, what }`, `ApplyContinuous { affected }`.
"Each creature" is the verb over `Each`; "all other" is `except: Target`;
"another" is `except: This`. One resolver, `Game::select`, names the objects
(last known information for `This` after the source leaves); `Chosen` suspends
the instruction on `Decision::ChooseObject` for any verb ("tap a creature you
control"); a verb that depends on which object it hit is an `If` composition,
and "if you do" is `Condition::Moved` over the frame's latest `Move` or
`Sacrifice`. Flicker is two `Move`s, the second over `Moved`. A `Move` to the
library a card is already in, with a stated `library_end`, reorders it without a
zone change; "then shuffle and put that card on top" is one
`Effect::shuffle_and_place` (CR 701.24b). Amounts are
`EffectValue` (`Fixed(n)` or read at resolution); a verb never has a
`<Verb>Value` twin. Use the constructors (`Effect::exile`, `return_to_hand`,
`put_counters`, `destroy`, `deal_damage`, `gain_life`, `discard`,
`create_tokens`, `add_mana`, `sacrifice_this`, `may_sacrifice`, `if_you_do`,
`ObjectSelector::each_you_control`, `chosen`) in card code and write the full
`Effect::Move { .. }` literal only for `under`, `with_counter`, `linked` or
`entry_modifications` (CR 611.2e effects the entrant has as it enters).
`Counter` reads the clause's exact stack target, which can be a spell or an
ability. `Destroy` over several objects is one simultaneous event with
pre-batch trigger sources.

A `TriggerCondition` is "whenever X does Y": an event over its actor, never an
`<Actor><Event>` variant. A player actor is an `Actor` (`You`, `Opponent`,
`AnyPlayer`): `Casts { who, predicate, nth }`, `Draws { who, nth }`,
`BeginningOf { step, whose }`, `Performs { who, any_of }` for keyword actions
(search, scry, surveil, the four bends) and `PutIntoGraveyard { whose,
predicate }`, `PutsCountersOn { who, kind, subject }`. An object actor is a
`TriggerSubject` (`This`, `Attached`, or `Matching { whose, predicate, another }`).
`Whose` supplies the owner and controller restrictions shared by target clauses
and battlefield scopes. Card code uses `you_control`, `another_you_control`,
`any`, and `another`, as in
`Dies { subject }`, `Sacrificed { subject }`,
`Attacks { subject, per, attackers }` ("alone" and "with at least one other"
are `AttackSize`) and `DealsCombatDamage { subject, to, per }`. Counts,
predicates, recipients and once-per-object versus once-per-batch ("one or
more") are fields of the event, never names. The player who acted (or, for a
step, the active player; for a graveyard, its owner) is "that player",
`PlayerSelector::TriggeringPlayer`. `ActiveIf`, `OnceEachTurn`, `FromZone`,
`InGraveyard`, `WasCast` and `WhileSourceAttacking` wrap any event. Ability
descriptions and learning tokens come from one template per event that fills
in the actor and parameters, so a new actor or count needs no new variant,
text or token. Card code writes the common forms with
`TriggerCondition::casts(who, predicate)`, `beginning_of(step, whose)` and
`attacks(subject, per)`. `Ability::Triggered`, `Effect::CreateDelayedTrigger`
and `Effect::WhenYouDo` carry `program: TriggerProgram`
(`TriggerProgram::Effects(Vec<Effect>)` or `TriggerProgram::Modes(Modes)`).
Author modal triggers with `TriggerProgram::Modes`, never as an `Effect`
variant; `TriggerProgram` fields serialize under the existing `effects` key so
non-modal catalog tokens stay unchanged.

Activated abilities that function from hand or graveyard set
`ActivatedAbilityDefinition.zone` (landcycling included); they are offered as
`Action::ActivateCardAbility`. An ability's index is its position in
`activated_abilities`.

Play-from-another-zone permissions share `PlayTerms` (`managym/state/src/permission.rs`):
non-keyword statics use `StaticAbility::PlayPermission(Arc<StaticPlay>)` with a
required `PlayScope`, while exact-object grants use `Effect::GrantPlay` or
`Effect::ExileLinked` with a required `PlayDuration`. Keep printed
`StaticAbility::Flashback`, `StaticAbility::Disturb` and `StaticAbility::Foretell`
authored by keyword name (`StaticAbility::play_permission()` expands `Flashback`
and `Disturb` for evaluation). Use `PlayTerms::flashback(PlayCost::OwnManaCost)`
for a grant of flashback at the spell's mana cost. Keep resolution-time casts on
`Effect::MayCast(CastWindow)` sharing `LeaveStack`. Maximum hand size changes
use `Modification::MaxHandSize(MaxHandSize::{Set, Adjust, Unlimited})`, authored
on permanents via `StaticAbility::ControllerHas` and on effects via continuous
player records rather than separate static or modification variants.

Build cost modifiers with `CostModification::{increase, reduce,
reduce_with_floor, alternative, loyalty}`
(`managym/state/src/cost_modification.rs`). Use `CostSubject::spells(predicate)`,
`activated(source)` or `equip()` for battlefield statics. Set restrictions
with `.who(actor)`, `.when(condition)` and `.if_targets(target)`.
Add a modifier to `statics` with `.into()`. Use
`CostModification::reduce(CostSubject::This, amount)` for a spell's own
reduction. Put an activated ability's own
reduction in `ActivatedAbilityDefinition::cost_modifications` with
`CostSubject::This`. Gate first-equip alternatives with a `.when(condition)`
that reads `TurnCount::EquipActivations`.
Keep CR 601.2h mana spending (`StaticAbility::SpendAnyManaToCast`,
`PlayTerms.spending`), CR 508.1d attack taxes (`StaticAbility::AttackTax`),
granted payment keywords (`StaticAbility::SpellsHave`) and
`ActivationRestrictions::power_up` outside `CostModification`. The catalog
`definitions` test rejects subject/target/change combinations the CR 601.2f
pricing fold does not evaluate.

Unconditional static "can't block" abilities use
`StaticAbility::restriction(scope, Restriction::CantBlock)` (or
`StaticRestriction` when `unless` is set); duration-limited "can't block" uses
`Effect::ApplyContinuous` (`Effect::until_end_of_turn(..., Modification::CantBlock)`);
attacker- or blocker-filtered restrictions use
`StaticAbility::BlockRestriction(BlockRestriction::CantBlock(predicate))` or
`BlockRestriction::CantBeBlockedBy(predicate)` with a nonempty `CardPredicate`
(enforced by `every_block_restriction_has_a_nonempty_predicate` in
`managym/cards/tests/cards/definitions.rs`).

Fixed mana abilities on a card are additive: multiple fixed productions
produce all listed colors together. A land that produces one chosen color uses
one activated modal mana ability, not multiple fixed mana abilities. Verify each
choice by paying a real cost and checking the remaining mana. A mana ability
with other instructions ("Add {G}{G}. You gain 2 life.") lists its output first;
the untargeted rest (`ActivatedAbilityDefinition::mana_suffix`) runs once, off
the stack, as the source's frame before the output choice (CR 605.3b).
