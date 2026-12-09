# Fold 1-card player statics onto StaticAbility::PlayerHas

## Outcome & demo
Six player-scoped one-card `StaticAbility` variants become `Modification` variants carried by
`StaticAbility::PlayerHas { who, modification, condition }`, read through the same
`player_has` / `static_player_rules` / `player_modifications` path as CantGainLife etc. (precedent: bc07f06155).
`PlayerPlayRules` loses `reuse_exhaust`, `extra_power_up`, `reveals_opponents_hands`, `pay_life_for_mana`;
`LayerStaticKinds.spell_spending` goes too.

| StaticAbility (retired)        | Modification (new)                 | Reader after |
|--------------------------------|------------------------------------|--------------|
| FirstCoinFlipWins              | FirstCoinFlipWins                  | `player_has` in `flip_coin` |
| ReuseExhaustOnceEachTurn       | ReuseExhaustOnceEachTurn           | `player_has` in `exhaust_reuse_available` |
| ExtraPowerUpActivation         | ExtraPowerUpActivation             | `static_player_rules` count (stacks, as now) |
| OpponentsRevealHands           | SeesOpponentsHands                 | `player_has` in `reveals_opponent_hand`; visibility pre-scan also matches PlayerHas of it |
| PayLifeForMana{color}          | PayLifeForMana(Color)              | OR of colors over the player's rules (`life_payment_colors`, cost_modification) |
| SpendAnyManaToCast(predicate)  | SpendAnyManaToCast(CardPredicate)  | iterate player rules, predicate asked with `Asker::Source(rule.source)` |

Demo (headless): `cargo test -p managym -p managym-cards` (foreground, `CARGO_BUILD_JOBS=2`; split by crate),
`uv run python scripts/public_api.py check`, `uv run python scripts/check_loopflow_workflows.py` untouched.
Edgar (coin flip), Elvish Refueler (exhaust), power-up cards, Zur's/PayLife cards, Spend-any-mana cards keep their
existing card tests green with no fixture edits.

## Source of truth & affected surfaces
- `state/src/card.rs` StaticAbility (delete 6 variants), `state/src/effect.rs` Modification (+6; `find_amount`,
  layer mapping, `map_amount`-style mirrors), `agent/observation.rs` (`MODIFICATION_NAMES` 82→88, match arms),
  `agent/record_vocabulary.rs` omit list / witnesses, `agent/ability_description.rs` (text for each),
  `manabot/semantic/text_observation.py` names.
- Engine: `flow/statics.rs` (play_rules fields, `apply_play_static`, `may_have_visibility_statics`, static_kinds note),
  `flow/mana.rs`, `flow/cost_modification.rs`, `flow/resolution.rs`, `flow/layers.rs` and
  `flow/functioning_abilities.rs` / `flow/mana/profile.rs` exhaustive matches (arms deleted; PlayerHas already covered),
  `flow/history_reads.rs` strings unchanged (Modification variants keep the same names).
- Cards: ~17 construction sites in `cards/src/{akh,c19,dft,dgm,fin,m12,msh,spm,tla,tmt,usg,vow}.rs` →
  `StaticAbility::controller_has(Modification::…)`; tests: `observability.rs` witnesses (22 refs), `definitions.rs`, `msh.rs`.
- Absent state: no rule ⇒ false/0/empty — identical to today.
- New capability gained for free: these rules can also come from `Effect::ApplyContinuous`; not exercised by cards, no new tests beyond one parity test.

## Boundaries & security
Hot paths: `static_player_rules`/`player_has` scan a per-seat Vec (typically 0–2 entries); `reveals_opponent_hand`
and life-payment reads are per-observation, same order of cost as the bool/u8 field they replace. Check
`Engine Budget` locally only if `bench_steps` is cheap; otherwise rely on CI. No auth/secrets/untrusted input;
no security review needed.
Compatibility: statics are not in MatchStateHash v54 (hash covers state fields, not static names) — expect no digest change;
confirm by running the hash/digest tests unmodified. Learned-vocabulary: add `token_renames.rs` entries
`StaticAbility::X → Modification::X` (Variant, plus `/StaticAbility::X` Structure for the two payload variants),
so older checkpoints load. Frozen v11 observation untouched (no new columns; Modification names are rows).

## What goes
The six StaticAbility variants and their arms everywhere; `PlayerPlayRules` fields above; `spell_spending` flag;
`has_functioning_static` closures that matched them. No shims.
Passed over (kept as StaticAbility): LookAtLibraryTop, RevealLibraryTop (feed the visibility cache's tri-state
`LibraryTopAccess`), ActivateAbilitiesAsThoughHaste and station rules (per-source predicate lists consumed as
object-scoped, not player rules), HasChosenCreatureType/HasChosenBasicLandType, BeginOnBattlefield, AnyNumberInDeck
(self-scoped, not player flags).

## Passes
1. One pass, whole: add Modification variants + vocabulary/description/observation mirrors; switch readers; convert cards;
   delete variants & fields; token_renames; run `cargo test` per crate, observability/vocabulary coverage tests, `public_api.py check`.
   Riskiest bit first: the visibility pre-scan (`may_have_visibility_statics`) and the `SpendAnyManaToCast` predicate asker;
   a parity test `player_rule_statics_and_records_drive_the_same_checks` gets the new no-payload rules added.

## Concept review (plan pass)
Plan verified against tree: fields/flags exist as listed; no conceptual change. Clarification: `reuse_exhaust`/`extra_power_up` in `state/src/permanent.rs` (activation limits) are the derived per-activation view and stay; only `PlayerPlayRules` fields are removed. Decision: advance.
- docs/engine.md updated to Modification::{PayLifeForMana,SpendAnyManaToCast}; managym/README.md mentions are bare names, unchanged.
