# MTG-609 open choices

Taken headlessly from the concept reviews' recommendations; see `scratch/plan.md` Decisions.

## Irreversible once shipped (need a person at ship-review)

1. **One published `ModelConfig.explicit_joins` field** instead of three flags.
2. **`ContinuationFrame.effect_execution_reference_positions`** on the published
   `managym` stub and every new capture. Alternative: wait for a release that
   can add a reference `TokenKind`.
3. **`ContinuationFrame.asks` / `relations.asks`** name and codes (0 not asking,
   1 asking, 2 spell mode, 3 triggered mode), append-only once shipped.

## Reversible, taken as recommended

4. References resolve through kind-10 rows on the host; only `facts.is_reference`
   is appended (not engine-written `reference`/`reference_definition`).
5. Archive header records per-table column counts so 0.3.1 archives keep loading
   (alternative: archives bound to their writing revision).
6. Pre-`asks` captures read the all-frames mean under the flag, documented
   (alternative: refuse by capture revision).
7. Programs add to their frame only, not also the player row.
8. New structural columns are host-only readings (no width change for default models).
9. Nonlinear residual `parent_projection` MLP.
10. `ModelConfig()` selects the installed catalog. Explicitly passing
    `world=None` keeps the legacy identity-embedding model available through
    0.3.x. The saved-config reader still treats an omitted flag as legacy.
11. The packed reader schedules acyclic forward parent references. The game
    and JSON capture reader still require parent-first frames. Preparation
    emits a decision-frame array only when a batch has a frame-owned question.
