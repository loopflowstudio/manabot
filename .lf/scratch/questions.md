# MTG-683 open questions and assumptions

All three concept-review questions were answered headless with the review's recommendation; each is reversible and marked for `ship-review` in the plan.

- **Q1 → 1a: emit `"finish ability"` plus a `Target::StackAbility` reference from `effect_execution` and Scene.**
  Adds one hashed name (`effect_execution.rs`, `cards/token_renames.rs`). Passed over: no token (1b), where the frame doesn't say which stack row is resolving. If Pass 1 shows the pinned v11 pilot moves, bring the diff to a person (1c) instead of re-recording.

- **Q2 → 2a: keep `MATCH_STATE_HASH_VERSION = 41` and reword its comment.**
  The encoding is byte-identical for every state that never held `resolving_state_trigger`. Passed over: bumping to 42 and re-recording every receipt and fixture.

- **Q3 → 3a: clone the resolving ability first, then measure.**
  Add an abilities-only borrow only if the paired measurement is outside the 10% budget. Removing the spell clone is separate `engine-performance` work. Passed over: borrowing for all three variants.

- **Engine Budget baseline / pinned v11 pilot (pending Pass 1).** If any digest, timing or pilot decision moves, bring it to `ship-review` with paired same-host evidence.
