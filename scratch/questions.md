# Open questions

1. **Stack on MTG-578 (PR #718) or wait for merge?** Taken: sync `main` if #718 has merged by Pass 1, else `lf sync MTG-578` (reversible with `lf sync main`). Passed over: printed-only on main (leaves Olivia unproven, conflicts in `check_state_triggers`).
2. **If the `TriggerIndex.kinds` guard measures over the Engine Budget:** taken: conservative permanent-only board hint that falls through to the index, no parity assertion. Passed over: making the index build cheaper first.
