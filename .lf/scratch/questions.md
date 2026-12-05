# MTG-625 decisions and assumptions

Headless kickoff choices (reversible, recorded for ship-review):

1. **`TriggerProgram` enum on `Ability::Triggered` (instead of a second `Ability::ModalTriggered` variant or parallel `effects` + `modes` fields).**
   - Passed over: (a) adding `Ability::ModalTriggered` alongside `Ability::Triggered` (would duplicate `condition`/`intervening_if` across every match arm and still require `TriggerProgram` for `CreateDelayedTrigger`, `WhenYouDo`, `DelayedEffects`, and inline triggers); (b) adding an `Option<Modes>` beside `effects: Vec<Effect>` (would allow both to be populated at once).
   - Chosen: one `TriggerProgram { Effects(Vec<Effect>), Modes(Modes) }` enum used across `Ability::Triggered`, `Effect::CreateDelayedTrigger`, `Effect::WhenYouDo`, `DelayedEffects`, `PendingTrigger`, and `TriggeredAbilityOnStack`, with `Effect::TriggerModes` deleted completely.

2. **Unified `TriggerRuleBody { intervening_if, program }` for projected trigger programs and `Ability::Triggered` catalog observations.**
   - Passed over: keeping `TriggerRule::shown` returning `Cow<[Effect]>` by wrapping `intervening_if` into `Effect::If { condition, then, otherwise: [] }` (incompatible with removing `Effect::TriggerModes` for unchosen modal triggers, and diverged from catalog observations).
   - Chosen: project waiting/stacked/delayed/Scene trigger programs as `TriggerRuleBody`, sharing the exact `intervening_if` + `TriggerProgram` fields and tokens with catalog observations. Already-resolving `EffectFrame.program` remains `Vec<Effect>` because `intervening_if` and modes have already settled by resolution start (CR 603.4, 700.2b).

3. **Token rename mapping and pinned v11 pilot update.**
   - Map `Effect::TriggerModes` → `TriggerProgram::Modes` and `/Effect::TriggerModes` → `/TriggerProgram::Modes` in `managym/src/cards/token_renames.rs` so existing checkpoints preserve learned vectors.
   - Because `Badgermole Cub` (played by seat 1 in `tests/fixtures/pinned_pilot/v11/game.json`) has a printed triggered ability and creates earthbend delayed triggers, moving `Ability::Triggered` and `DelayedEffects` to `TriggerProgram`/`TriggerRuleBody` is expected to shift the pinned pilot's probabilities; if `test_pinned_pilot.py` reports a probability diff after token renames bind cleanly, re-record `game.json` with `uv run python scripts/pinned_pilot.py record --reason "..."` without changing weights.

4. **Resolution-count key uses `TriggerResolutionKey::Printed(ObjectId, CardDefId, usize) | Acquired(ObjectId, GrantClock)`.**
   - Passed over: keying acquired triggers by `(ObjectId, inherited_from, ability_index)` (would still collide when Koh switches away from and back to the same card via a new Layer-6 effect, or when a continuous `GrantTriggered` has `inherited_from: None`).
   - Chosen: reuse `GrantClock { grant: GrantKey, ability_index }` (the exact key already used by `used_trigger_grants` for once-each-turn acquired triggers), keeping printed canonical-turn serialization unchanged and emitting acquired entries in an optional `acquired_ability_resolutions` field.

5. **Neutral wording for unknown-timing / reflexive triggers.**
   - Passed over: `"<Name> — triggered ability: <program>"` (duplicates colons on chosen modal reflexive triggers like Cemetery Desecrator).
   - Chosen: `"<Name> — <program>"` (or `"<Name> — if <cond>: <program>"` when an intervening-if is present), reserving `"delayed ability"` exclusively for `TriggerEvent::Delayed`.

6. **Departed spell copy data carried on `PendingTrigger`, `TriggeredAbilityOnStack`, and `EffectFrame`.**
   - Attaching `Option<Arc<CopiableSpell>>` in `zones.rs` when a spell leaves the stack preserves CR 608.2h final targets/choices (unlike capturing at cast time before retargeting) and lets `Decision::OrderSpellCopies` read `suspended.frame.departed_spell` without adding a field to `Decision::OrderSpellCopies`.

## Plan concept review (supersedes parts of 1–6 above)

- **Choice 2/3 narrowed:** the serialized key stays `effects` and `TriggerProgram::Effects` serializes as the bare list, so only modal triggers and intervening-if projections change tokens. Passed over: a derived `program` / `TriggerProgram::Effects` shape, which adds three untrained names to every triggered ability in the catalog.
- **Choice 4 replaced:** `AbilityKey { source, set: AbilitySet, index }` keys both per-turn maps. Passed over: `TriggerResolutionKey` for resolutions only, which left `MayOnceEachTurn` on a printed key for inherited triggers and duplicated `AbilitySet`.
- **Choice 5 renamed:** the neutral-wording case is `TriggerEvent::Reflexive` (CR 603.12), not an absent event. The brief's phrase is "when trigger timing is unknown"; every current producer of that case is reflexive. Assumption: no producer exists whose timing is genuinely unknown.
- **Choice 6 narrowed:** departed spell data lives on waiting and stacked triggers only, as the brief words it; the frame reads its stack object.
- **Carriers:** `inline: Option<Box<InlineTrigger>>` replaces `inline_effects`, `intervening_if` and the proposed `event`. Canonical digests of waiting/stacked inline triggers move (already expected from the rename).

**Open, for ship-review:** if the pinned v11 pilot still moves, is a re-record covered by the brief's "account for hashed token names, and run the pinned v11 pilot"? Assumed yes when the reason quotes a modal or intervening-if token diff; any other diff is a bug to fix, not record.


## Implementation pass 1

- Keep the canonical `inline_effects` wire key and its printed-trigger
  `null` even though the Rust field is now `inline`. This preserves printed
  trigger snapshot bytes. Inline occurrences now encode the carried event and
  rule body under that existing key.
- Carry explicit event kinds now, including the cast condition on the
  temporary inline cast path. Pass 2 switches `YouCastThis` to its printed
  slot and audits donor and count readers.
- Pass start `df885a257c3685a77d980975d23512aa4acd3722`. Directed
  nextest selection across CR 603, catalog, observability, FDN, VOW and TLA
  passed 36 tests (5.58 seconds including the warm build). The Face Yourself
  witness separately verifies that waiting and stacked frames carry the
  intervening condition and the suspended frame carries only the effects.
- Comparing the checkout's pre-pass extension with the rebuilt dev extension
  found identical rules and program token spans for all 1,990 non-modal
  catalog definitions. Exactly the 26 modal definitions changed. The
  checkpoint binding and pinned v11 pilot files passed 22 tests in 22.64
  seconds, with no re-record or weight changes.
- `uv run --no-sync python scripts/verify_plan.py run --base df885a257c3685a77d980975d23512aa4acd3722`
  passed on code commit `7c1f53f029` in 94.118 seconds. Receipt
  `.cache/verify-plan.json` records 3,085 Rust tests (including all selected
  card targets, conformance, state hashing and the bench state fixtures) and
  eight passing Python files (297 tests). Engine Budget and the frozen
  semantic replay checks remain in Pass 4.

## Implementation pass 2

- Use Hei Bai with Firebender Ascension for the nonzero-slot witness. The
  attack trigger is slot 1, takes a real stack copy, and suspends on a
  sacrifice selection. Appa's existing modal test checks that its placing
  frame joins the donor even before a mode has been chosen.
- Keep the printed `ability` slot and once-each-turn offer JSON unchanged.
  The source, face and grant already sit beside the slot on a canonical
  resolution frame. Acquired turn counts have optional fields of their own.
- A state occurrence must keep its condition event when the test swaps its
  instructions. Olivia's fixture now replaces only the program, so it
  proves that the same granted state trigger stays live through suspension.
- Pass start `3c8926f26b2a2711c8d6abd1f59426f95d917d85`. Directed nextest
  checks passed 17 Koh/Leveler/Ty Lee card cases, six resolution and loop
  cases, and the corrected Olivia case. The verifier also passed the added
  Appa placement assertions.
- `uv run --no-sync python scripts/verify_plan.py run --base 3c8926f26b2a2711c8d6abd1f59426f95d917d85`
  passed on `2aa116568b` in 191.983 seconds. The receipt covers 3,047 Rust
  tests and eight Python files (297 passing tests). Checkpoint binding and
  pinned v11 passed 22 tests on the rebuilt extension in 8.51 seconds, with
  no re-record. Engine Budget, the frozen semantic replay audit and Academy
  checks remain for Pass 4.

## Implementation pass 3

- Treat nested effect scopes as part of their originating resolution when
  finding its stack entry. An unrelated cost or replacement procedure does
  not read a caller's snapshot. The copy must match the exact spell in the
  trigger's context.
- Use a constructed departure in Mirrorwing Dragon's ordering fixture so
  its existing command and snapshot branches exercise the departed path.
  The separate Ward + Teach by Example fixture still counters a real spell,
  checks Sundial drops only its fork's copy, and verifies Forest payments
  group after the original mana source untaps. The native ownership test
  covers detached placement, ability copies, countering and reflexive
  transfer. Fourteen directed debug tests passed, and the added Mirrorwing
  stack/resolution projection assertion passed separately.
- Pass start `d30c2108bb2593cddd5e0f27b3294ab5ac4ce2ea`.
  `uv run --no-sync python scripts/verify_plan.py run --base d30c2108bb2593cddd5e0f27b3294ab5ac4ce2ea`
  passed on `66cb1564eb` in 289.265 seconds. The receipt covers 3,048 Rust
  and 297 Python tests and an atomic dev extension rebuild. See
  `.cache/verify-plan.json` and `.cache/mtg-625-pass3-verify.log`.
- Pass 4 still needs Engine Budget (`managym/perf/baseline.json`), frozen
  semantic replays (`managym/tests/semantic_conformance_tests.rs`), Academy
  fixtures (`scripts/refresh_academy_fixtures.py`), and final API and pilot
  checks. Copy choices now affect the canonical digest through the owning
  trigger rather than ordinary spell history. No evidence was re-recorded.

## Sync with main

- Keep the MTG-625 plan, questions and concept review at the checkout's shared
  scratch paths. The incoming MTG-240 versions describe a different task and
  remain in `61d16faed1`; its Layer 6 implementation merges independently.

## Implementation pass 4

- Pass start `c657a3ccc700ce931ccca33a0aa74dd80960b358`. Record new
  `trigger-identity` receipts and leave their predecessors intact. The
  semantic catalog, state and trace hashes moved, with the same 14 case
  outcomes and 2,810 command count (4.64 seconds to build and record).
  The 174 authored Commands, offers, events, terminal board and winner
  are exact matches. Live, headless and persisted replay preserve their
  observations and agree across 1,050 viewer comparisons.
- Refresh Academy opening fixture digests using their existing Commands.
  Preserve the retained navigation frames, including their original session
  IDs, because the only regenerated frame differences were the fresh
  session IDs and the frame hashes tied to those IDs.
- `uv run --no-sync python scripts/verify_plan.py run --base c657a3ccc700ce931ccca33a0aa74dd80960b358`
  passed in 81.194 seconds (436 Rust tests, including all 23 semantic
  conformance tests, plus 235 Python tests and an atomic dev extension
  rebuild). See `.cache/verify-plan.json` and `.cache/mtg-625-pass4-verify.log`.
- Academy navigation, trigger-order reconnect, opening demos, authored
  replay and shared effects passed 49 tests in 28.19 seconds. Checkpoint
  binding, pinned v11 and the API contract passed 38 tests in 11.22 seconds.
  `scripts/public_api.py check`, formatting, the Python bindings check and
  `cargo check -p managym-cards` passed. There is no pilot re-record.
- On the synced branch, 36 directed debug tests passed in 63.63 seconds
  including the build (0.486 seconds of tests). This covers canonical
  hashing, definition and token observability, Koh, Cityscape Leveler,
  Mirrorwing, and Ward with Teach by Example. The catalog sources are
  unchanged since Pass 1's non-modal byte comparison.
- `cargo check --locked --example bench_search --example bench_steps`
  passed in 11.60 seconds. Verify paired timing and digest parity in the
  PR's Engine Budget check. Leave `managym/perf/baseline.json` unchanged
  until the comparable candidate artifact gives a reason to move it.

## Built concept review (`fde094b1c2`)

- All four plan-review targets hold. Two new targets replace them: fold
  `used_trigger_grants` into `ability_triggers_this_turn`, and leave one
  type named `AbilityKey`.
- Assumption: re-recording the branch's own `trigger-identity` receipts is
  covered if the fold moves a digest, because they were first recorded on
  this branch and nothing consumes them yet. Commands and outcomes must
  not change.
- XMage and Forge were read from source for the per-turn limit key; both
  keep one store for printed and gained triggers. Phase was not checked.
- Left for a person at ship-review: renaming the `inline_effects` wire key.

## Implementation pass 5

- The trigger-use key retains the exact printed face. Linked exile still
  normalizes that face to its owning card, as before. Both use the same
  acquired grant identity.
- Pass start `89db3d3c79412af2cf6e4ee9b9f52ed8d89599de`.
  `uv run --no-sync python scripts/verify_plan.py run --base 89db3d3c79412af2cf6e4ee9b9f52ed8d89599de`
  passed on `1c6a280e81` in 189.128 seconds (3,055 Rust tests, 276 Python
  tests and an atomic dev extension rebuild). See `.cache/verify-plan.json`
  and `.cache/mtg-625-pass5-verify.log`.
- Directed rules, hash and frozen semantic replay checks passed 63 tests
  (4.15 seconds), and the Koh, Cityscape Leveler, Ward, limited attack grant
  and card observability checks passed 141 (1.94 seconds). All 14 semantic
  replay traces retain their exact hashes. Six coverage key tests and
  `cargo check --locked -p managym-cards` passed. The published API still
  matches `tests/public_api.json`.
- Checkpoint binding and the pinned v11 pilot passed 22 tests in 8.60 seconds.
  Academy navigation, trigger-order reconnect and authored live/headless/replay
  parity passed 18 tests in 21.87 seconds. All four checked launch demos reached
  their recorded prompts and state digests. No fixtures, Commands, outcomes
  or checkpoints were re-recorded. Paired timings and digests remain for
  the PR's Engine Budget check.

## Second built concept review (`5782535514`)

- Both targets hold; decision is advance. Four directed fold tests passed
  here (0.064 seconds). Phase was read from source this time: one
  `triggers_fired_this_turn` set, granted triggers indexed past printed ones.
- Still for a person at ship-review: renaming the `inline_effects` wire key.

## Compress

- Keep the existing event variants and their serialized names. The captured
  event owns its condition and a rule view borrows it. Both use `TriggerEvent`.
- Event and state triggers build their pending occurrence from the same
  source snapshot and slot. Waiting frames expose a single mode only after
  placement has finalized that choice.
- The final two-job nextest build passed all 74 selected Rust tests. It
  covered CR 603, match-state hashing, Koh, Cityscape Leveler, Ward,
  Olivia's suspended state trigger, selected modes and departed spell copies.

## Publish sync

- Keep this Task's plan and review pages at the shared scratch paths for the
  next Graph step. The incoming Final Fantasy notes remain on main at
  `7ecaa35f17`.
- Re-record only this branch's proposed `trigger-identity` witnesses on the
  combined catalog. The Final Fantasy receipts on main remain frozen. Comparing
  to those receipts found no changes to the 14 semantic cases' 2,810 commands,
  outcomes or 15 Phase rows, or to the authored match's 174 Commands, offers,
  events, terminal board and winner. Live, headless and persisted replay
  agreed across 1,050 viewer comparisons. The navigation frames and recorded
  demo Commands were retained.
- The merged code passed 263 directed Rust checks, including the Final
  Fantasy cohort, and 66 Python checks including Academy, checkpoint binding,
  pinned v11 and the public API contract. Engine Budget stays on the PR check.

## Ship review (headless, pass 1)

- Built `.lf/scratch/ship-review.page.html` and compiled `.lf/scratch/ship-review.html`
  against `a918ff82d4` (PR #802). All 21 CI and Release packages checks on PR #802
  passed (`47572346499`, `47572346488`), including `Engine Budget`.
- Engine Budget diagnosis: all four digests match `142f2748d` identically (zero
  trajectory shift, `managym/perf/baseline.json` stays unchanged). Against
  `142f2748d`, `bench_search` total is +3.13% and worst reply +3.31% (directionally
  better than merge base `7ecaa35f17`'s +4.99% / +3.74% in run `47564300009`), and
  `bench_steps` is -5.18% (vs base's -3.05%, still well inside the 10% budget).
- Filed 0 new Tasks: dropped the speculative grant-key mismatch (verified unreachable
  in `layers.rs`), generic delayed wording (outside brief), provenance-enum refactor,
  and non-catalog trigger-event tokens (pilot decision). Kept the `inline_effects`
  wire key unchanged per the serialized-key spelling rule and left it as Open
  Question 1 on `ship-review.page.html`. Decision: advance to `deliver`.

- Reflect scoped the local concurrency limits to manual engine QA. The diff
  verifier already sequences its commands and supplies the requested limits.

## Land sync

- Keep MTG-625's plan, decisions, review pages and tour at the shared scratch
  paths. MTG-601's versions remain in the incoming commit `bc31efaaa8`.
  Keep the cleanly merged announced-target changes from that commit.
- On `6c5e6527ea`, keep the same MTG-625 scratch paths. MTG-631's plan and
  review remain in that incoming commit. Keep both QA recipes and combine
  the trigger provenance and chooser-visible focus imports.
- Use a single active semantic receipt for the combined tree. Retire the
  branch-only semantic receipt and preserve main's `pending-ability-focus`
  receipt unchanged. All 14 cases retain their 2,810 commands, outcomes and
  MTG-625 terminal hashes. Only `elemental-163` changes trace hash.
- The authored Academy authority and parity receipts still verify unchanged.
  Both retained Retarget frame orders passed against the rebuilt extension.
