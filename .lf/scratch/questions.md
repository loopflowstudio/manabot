# MTG-683 open questions and assumptions

- **No new `effect_execution` token for `FrameCompletion::Ability` (reversible, made for review).**
  Taken: match `FrameCompletion::Priority | FrameCompletion::Ability(_) => {}` in
  `managym/src/agent/effect_execution.rs` (and `_ => {}` in
  `managym/src/scene/execution.rs`). Raw `PublicId` must not enter learning tokens,
  and the resolving ability is already visible in `Observation.stack_objects`,
  `Observation.continuation`, and `Scene`.
  Alternative passed over: emit `("return", "finish ability")` into `effect_execution`,
  adding a new hashed string to `record_vocabulary.rs` and `token_renames.rs`.

- **Keep `MATCH_STATE_HASH_VERSION = 41` (reversible, made for review).**
  Taken: delete the optional `resolving_state_trigger` field (`skip_serializing_if = "Option::is_none"`)
  and add `FrameCompletion::Ability(PublicId)` without bumping `MATCH_STATE_HASH_VERSION`
  (matching PR #724's addition of `resolving_state_trigger` at version 41). States outside
  suspended ability resolution keep identical exact replay digests; states suspended during
  ability resolution change specifically because `stack_objects` retains the resolving ability
  and `suspended_decision.frame.completion` is `Ability(id)`.
  Alternative passed over: bump `MATCH_STATE_HASH_VERSION` to `42` and re-record every
  semantic conformance receipt, authored-match receipt, and Academy opening fixture.

- **Keep `ActivatedAbilityOnStack::effects` as `Vec<Effect>` initially (reversible, measured in Pass 1).**
  Taken: borrow `&StackObject` directly in `resolve_top_of_stack` (eliminating `SpellOnStack::clone()`,
  `TriggeredAbilityOnStack::clone()`, and `Box<TriggeredAbilityOnStack>` for state triggers)
  and clone only `effects` (+ non-empty `paid`) for activated abilities.
  Alternative held in reserve: wrap `ActivatedAbilityOnStack::effects` in `Arc<[Effect]>`
  only if Pass 1 paired release measurements (`bench_steps`, `bench_search`, `bench_footprint`)
  show activated-ability cloning or suspended-ability `GameState::clone()` regressing costs.

- **Engine Budget baseline and pinned v11 pilot updates (pending Pass 1 measurement).**
  Any moved Engine Budget digest, timing change, or pinned-pilot decision discovered in
  Pass 1 will be brought back with paired same-host measurements for a decision at `ship-review`.
