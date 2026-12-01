# MTG-584 open choices (headless; all marked in plan.md for ship-review)

1. `facts` default and `tla_trophy` budget `2048` (vs `1024`/`4096`). Reversible.
2. Stack default stays `32` (review Q1(a)). Raising it later is the
   irreversible-once-shipped choice: it requires `max_stack_objects` to stop
   omitting 32 on dump first, so omission keeps one meaning. Not done here.
3. Is 11 stack stops in 439,498 games an accepted tail until `tla-v3`?
   Six are `Homunculus Horde`, which any fixed stride eventually loses to.
4. Reader rule lives in `manabot/env/observation.py` (internal) rather than
   native `accepts_layout` (see Deferred findings: actions role).
5. A deal widens the encoder across its two seats. Deals share the vector when
   their resulting layouts and capture settings agree, keeping the encoder ABI
   in each retained game accurate through backfill.
6. Evaluation budget (concept review Q1): encode every checkpoint at current
   default row budgets? Recommended (a) separate Task, new tournaments only.
   Changes frozen controls' scored positions, so not folded in here.
7. Warm-start metadata (concept review Q2): built as (a) in `f1a613bd5`, Torch's
   behavior on both backends. Checkpoint readers use the published critic units and bindings.
   A fresh self-play learner publishes its own critic units and match binding.
8. Self-play loads teachers and warm starts through one checkpoint loader.
   The role selects the path and identifies admission errors. Teacher-specific
   distillation checks stay with the teacher.
9. QA found `manabot sim` and the scalar evaluation child (`sim/native_game.py`)
   refusing a 2048-fact checkpoint against a 512-fact one ("different observation
   ABIs", exact-shape equality). Both now use `shared_space` (one reader rule,
   larger row budgets). The scalar child is now also strict on `action_overflow`
   and `decision_memory_include_own`, which shapes never compared; a pair that
   differed there was already refused by the vector path. `card_evaluation._entrants`
   still compares shapes: its runtime fingerprint is checked against each
   registration, so widening there needs its own look (no current caller mixes
   generations there). Publication review also moved direct scalar checkpoint
   encoding to the deal's row budgets, matching the recorded layout. Single
   checkpoint deals use their recorded budget. Checkpoint-guided search keeps
   its registered policy configuration.
