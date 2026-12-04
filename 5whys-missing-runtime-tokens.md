# 5 Whys: `EntryChoice::Number` unregistered in v11 runtime program vocabulary

## Incident summary

- **What failed:** `fra_vow_curriculum/fra-vow@40902` (commit `0ee614d7ffec`, 50/50 FRA + VOW self-play on `rp-pro6000-s8-5c12f36fe9e7`) exited with status 1 during update 1 rollout collection (`$0.09` spent, 1 of 6 attempts used).
- **Exact error:** `manabot/policy/prepare.py:764` (`plan.native.prepare(...)`) raised:
  ```text
  ValueError: policy received a program token outside the vocabulary; missing keys: (1, 0x6317e6a4), (3, 0x08c00736)
  ```
- **Who/what it affected:** Any v11 policy rollout or evaluation on a deck containing `By Invitation Only` (`vow.by_invitation_only`, `EntryChoiceKind::Number { min: 0, max: 13 }`) or `Necrodominance` (`mh3` / FRA SPG, `EntryChoiceKind::LifeToPay`) whenever `Effect::ChooseValue` suspends on a follow-up decision (such as choosing creatures to sacrifice) after storing `EntryChoice::Number(n)` in `EffectFrame.chosen_value`.
- **Current status:** **Open** — an auto-mode `engine` Task is being spun up to land the fix and exhaustive runtime-vocabulary guards on `main`; `fra-vow@40902` will resume/relaunch once fixed (and `curriculum-s2-vow` will need the fix before Stage 2 runs VOW decks). `curriculum-s1-fdn@40902` (FDN only) is unaffected and running at `u27`.

## Evidence and exact token decode

`managym/src/cards/tokens.rs:129` computes `name_value(s)` as `u32::from_le_bytes(blake3(s)[..4]) & 0x7fff_ffff`:

- `(TokenKind::Variant = 3, 0x08c00736)` = `name_value("EntryChoice::Number")`
- `(TokenKind::Structure = 1, 0x6317e6a4)` = `name_value("/EntryChoice::Number")`

## Causal chain

1. **Why did v11 policy preparation reject the observation on update 1?**
   When `By Invitation Only` (`managym/cards/src/vow.rs:7570-7590`) resolves `Effect::ChooseValue { kind: EntryChoiceKind::Number { min: 0, max: 13 }, effects: [each_player_sacrifices(...)] }`, `managym/src/flow/decision.rs:3079` stores `EntryChoice::Number(n)` in `frame.chosen_value`, then suspends to ask each player which creatures to sacrifice. While suspended, `managym/src/agent/effect_execution.rs:1874-1876` calls `out.field("chosen resolution value", choice.as_ref())`, which emits `Variant("EntryChoice::Number")`, `Integer(n)`, and `Structure("/EntryChoice::Number")`. Those two non-numeric tokens were absent from `PROGRAM_VOCABULARY`, so `managym/src/policy_input/admission.rs:337` rejected the batch.

2. **Why were `EntryChoice::Number` and `/EntryChoice::Number` absent from `PROGRAM_VOCABULARY`?**
   `managym/src/agent/record_vocabulary.rs:358-361` registers runtime-only enum variants from a hand-maintained string slice:
   ```rust
   ("EntryChoice", &["Color", "CreatureType", "CardName", "Opponent"][..]),
   ```
   When commit `d6d668c2f` (MTG-716) added `EntryChoice::Number(u32)` to `managym/state/src/permanent.rs:264`, that hand-maintained list in `record_vocabulary.rs` was not updated.

3. **Why didn't `TokenWriter::into_rules_tokens`'s built-in debug panic catch it during `cargo test` in CI?**
   `managym/src/cards/tokens.rs:371-383` already checks every `rules_tokens` output against `missing_program_tokens` under `#[cfg(debug_assertions)]` and panics if any token is unregistered. However, `by_invitation_only_sacrifices_the_chosen_number` (`managym/cards/tests/cards/vow.rs:8357-8383`) steps the game directly via `play::resolve_top`, `play::choose_entry_value`, and `settle` without ever constructing `Observation::new(&game, [])` at the intermediate sacrifice decision. Because `Observation::new` was never called while `frame.chosen_value` held `EntryChoice::Number`, `effect_execution` and `TokenWriter::into_rules_tokens` never executed on that state in CI.

4. **Why didn't `record_vocabulary.rs` or `observability.rs` catch the unregistered variant statically?**
   - `managym/src/agent/record_vocabulary.rs:525-645` (`runtime_only_programs_have_catalog_tokens`) checks a manual, non-exhaustive list of hand-constructed runtime values. It did not construct `EntryChoice` at all, and none of its enum checks use a compiler-checked exhaustive `match`, so adding a variant to a runtime-serialized enum compiles cleanly and leaves the test green.
   - `managym/cards/tests/cards/observability.rs:2696-2729` (`every_effect_variant_reaches_the_learning_tokens`) exhaustively tests printed `Effect` variants (which serialize `EntryChoiceKind::Number`), not runtime state types like `EntryChoice::Number` that only appear inside `EffectFrame`, `ZoneEntry`, or `Payment` during execution.

## Sibling audit performed during investigation

Audited every enum listed in `managym/src/agent/record_vocabulary.rs:268-377` against the live `catalog_tokens() ∪ runtime_tokens()` vocabulary and traced every `rules_tokens` / `TokenWriter` call site across `managym/src/`:

- **Confirmed live bug:** `EntryChoice::Number` (`Variant` + closing `Structure`) — serialized unconditionally at `effect_execution.rs:1875` and `effect_execution.rs:1174`.
- **Verified handled safely (not serialized directly):**
  - `CastChoices.route` (`PlayRoute` variants like `Disturb`, `LibraryTopOnce`, `ExiledWithSource`): stripped via `route: None` at `effect_execution.rs:890` before serializing `CastChoices`.
  - `EventBinding::Moved` and `EventBinding::Exploit`: matched explicitly at `effect_execution.rs:1427-1462` instead of hitting the fallback `self.field("bind result", binding)`.
  - `CostComponent` variants in `project_pending_payment`: only `CostComponent::DiscardMatching` is passed directly to `out.field("discard cost", cost)` (`effect_execution.rs:1633`), and `DiscardMatching` is registered.
- **Unexplored branches to cover in the fix Task:**
  - `observation.rs:3042` (`rules_tokens(cost, ...)`), `observation.rs:760,800,823,1670`, `continuation.rs:296,725`, and `observation_encoder.rs:1297,1312` should be audited and covered by exhaustive runtime-type witness tests in `record_vocabulary.rs` so no other `rules_tokens` caller can emit an unregistered variant or struct field.

## Prevention proposals (sized to the failure)

1. **Make runtime-vocabulary coverage compiler-enforced (primary fix, in-scope for the fix Task):**
   - In `managym/src/agent/record_vocabulary.rs`, replace manual string-only checks with exhaustive witness helpers backed by compiler-checked `match` statements for every enum serialized into `rules_tokens` (starting with `EntryChoice`, `EventBinding`, `SpellProfile`, `LibraryEnd`, `ManaExpiry`, `SpendPredicate`, `CostComponent`, `How`, `Toward`, `EventCause`, `Bending`, `DamageTransform`, `ZoneType`, and the runtime structs `CastChoices`, `CounterProvenance`, `ManaSpent`, `PlayGrantExtension`).
   - Any future PR adding a variant to one of those enums will fail to compile `record_vocabulary`'s tests until the variant is either registered in `register_runtime_tokens` or explicitly marked as projected without direct serialization.
   - **How to tell it worked:** Adding a dummy variant to `EntryChoice` fails `cargo test` at compile time before running a single game.
2. **Add a regression observation test for `By Invitation Only` and `Necrodominance` (in-scope for the fix Task):**
   - Call `Observation::new(&game, [])` + `InputRows::read(...)` at the suspended post-`ChooseValue` decision in debug tests so the exact failing path is exercised end-to-end.
3. **Optional follow-up proposal (not yet approved):** Add a fast set-level debug observation smoke test (e.g., 10–20 seeded heuristic games per newly completed set exercising `Observation::new` + `InputRows::read` at every decision) or check `Observation::new` on card tests that add new `Decision` / `EffectFrame` fields, so `TokenWriter::into_rules_tokens`'s existing debug assertion runs on live intermediate states of every new set before GPU launch.

## Next useful action

Note path: `.lf/scratch/5whys-missing-runtime-tokens.md`.
Spin up an auto-mode `engine` Task (`graph: code`) to register `EntryChoice::Number`, add compiler-enforced exhaustive runtime-vocabulary witness tests across all `rules_tokens` types in `record_vocabulary.rs`, and add suspended-decision observation regressions for `By Invitation Only` and `Necrodominance`. Once landed (or synced), relaunch `fra-vow@40902` and advance curriculum Stage 2.
