# MTG-227 decisions

- Keep the serialized per-permanent flag. A separate list would duplicate object tracking and change the digest layout. Phase also uses a flag. It retains lethal candidates across replacement choices because it rediscovers them. Managym binds the candidates before any death event runs.
- A check expires the record on all live permanents, including phased-out permanents and lands that have stopped being creatures. Only an actual clear calls `note_write()`. Neither layers nor trigger indexes read this field.
- Hold the record across the legend choice. Consume it after choosing the batch's deaths so another check cannot reapply it if the grantor of indestructible dies. Clearing history alone leaves the check stable, as with `drew_when_empty`.
- Keep the positive-marked-damage condition when inlining the destruction rule. The batch already holds the permanent and its characteristics. Using those values directly preserves the old predicate even for constructed state.
- Use Zetalpa's printed indestructible for the repeat-hit and legend fixtures. The damaged legend is distinguishable from the undamaged copy. The in-crate test retains access to the private progress result.
- Replace the ignored CR 608 audit with the active CR 704 regression. It preserves the survive-after-keyword-loss assertion and deals damage through real casts.

- In the sync onto main, keep the root scratch files scoped to MTG-227. MTG-767's scratch files remain in its main commit, with its card changes and conformance receipts carried into the merge.

## MTG-740 design choices

Use a three-ply tree, an eight-Command tail, normalized entropy 0.5 and four direct duels. Use the retained opponent policy prior as the likelihood of an observed action so forward belief weights are defined before bottom-up mirror backups. Restrict strength conclusions to the tested frozen checkpoint. The MTG-720 filter and calibrated widths require upstream evidence.

## MTG-740 calibration placement

Keep calibration in the registered owned mini-r2 pool when the worker is occupied. Etude 0.5.3 enforces the USD 15 ceiling with its stored experiment limit. The server requires an explicit records source. The first submission used an empty local records directory after both the server and the experiment’s R2 prefix showed zero runs.

Use the available second slot on the shared L4 for the registered paired CUDA timing. The Mac worker finished the first four-leg block before Etude rejected its table, and the Mac retry is queued behind other studies. Bound the CUDA timing job to one hour. The Etude quote for that window was USD 0.34 under the cumulative USD 15 ceiling. Choose the confirmation placement using admitted timing rows before scoring fresh deals.

Set the shared L4 calibration's per-run maximum to USD 0.50 for the quoted USD 0.34 window. Requesting the entire balance let a rounding change in the launcher's prior cost block admission.

## 2026-12-05 confirmation capacity

Three of 128 confirmation blocks failed on the w64 checkpoint's 512-fact observation capacity. Raising capacity has no supported evaluator path and would change the frozen input contract, so the panel was reported as incomplete and descriptive, with no relaunch (about USD 2.3 and 3.5 hours). If a capacity override is accepted (Task 89f710), rerunning confirmation on a new source would complete the panel.

## MTG-740 sync onto main

Keep the mirror-study tour at the root for this branch review. Main's MTG-227
tour remains in `8bfe753c6d`, and its plan and decisions are carried into
this merge. The earlier MTG-767 tour and decisions remain in `0fc6299d80`.
Keep the incomplete confirmation as descriptive evidence without rerunning
the frozen study.
