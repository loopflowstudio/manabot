# MTG-227 decisions

- Keep the serialized per-permanent flag. A separate list would duplicate object tracking and change the digest layout. Phase also uses a flag. It retains lethal candidates across replacement choices because it rediscovers them. Managym binds the candidates before any death event runs.
- A check expires the record on all live permanents, including phased-out permanents and lands that have stopped being creatures. Only an actual clear calls `note_write()`. Neither layers nor trigger indexes read this field.
- Hold the record across the legend choice. Consume it after choosing the batch's deaths so another check cannot reapply it if the grantor of indestructible dies. Clearing history alone leaves the check stable, as with `drew_when_empty`.
- Keep the positive-marked-damage condition when inlining the destruction rule. The batch already holds the permanent and its characteristics. Using those values directly preserves the old predicate even for constructed state.
- Use Zetalpa's printed indestructible for the repeat-hit and legend fixtures. The damaged legend is distinguishable from the undamaged copy. The in-crate test retains access to the private progress result.
- Replace the ignored CR 608 audit with the active CR 704 regression. It preserves the survive-after-keyword-loss assertion and deals damage through real casts.

- In the sync onto main, keep the root scratch files scoped to MTG-227. MTG-767's scratch files remain in its main commit, with its card changes and conformance receipts carried into the merge.
