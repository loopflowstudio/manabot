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
