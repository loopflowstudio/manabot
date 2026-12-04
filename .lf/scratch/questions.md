# MTG-725 open questions

- **`MEDIUM` cap sizing (reversible).** Taken: `44 h / $6.00 / 8` (exact 2× of
  `22 h / $3.00 / 4`). Alternative: `40 h / $5.50 / 6`.
- **Equal-updates endpoint against shorter frozen cohorts (reversible).** Taken:
  `equal_update_target` reads the highest shared update (`u400` / `u2000`).
  Alternative: mark equal-updates missing when the control ends early.
- **Keep `tla-v3` for the 4,000-step schedule (hard to undo once `tla-v3`
  control pins exist).** Taken: keep the version, dated ledger amendment.
  Alternative: bump to `tla-v4`. For `ship-review`. Note: MTG-655's 2,000-step
  TLA+FDN champion is also titled `tla-v3` but never used the standing `settings()`.
- **Equal-time endpoint release (changes a documented rule for future trials).**
  Taken: read once the candidate is past the control end. Alternative: wait for
  run end (~13 h later on L4). For `ship-review`.

- **`tla-v3` cohort owner (outward).** Recommended: steer MTG-662 to also pin
  the `tla-v3` `MEDIUM` cohort. Alternative: a separate Task. For `ship-review`.

- The evaluator uses Etude’s saved checkpoint order for the last save at each
  update, including saves on a continuation.
- Draft publication uses `gh pr create --draft` with the installed Loopflow
  version. Its `lf publish` command marks PRs ready.

# MTG-671 open questions

- **CR 601.2g/h payment order (needs a person).** The engine offers one interleaved
  payment decision and withholds a delve exile until a graveyard-reading mana ability
  is tapped. Following the rules' order (activate mana abilities, then pay) would remove
  delve-vs-mana coupling but changes the payment action space, replay digests and
  Academy's payment panel. Taken: leave as is (2a). Alternative: file a Task to study it.
- **One read set vs. direct/characteristic split (reversible).** Taken: one read set;
  Teval + Theorix runs a ≤ generic+1 state coupled search. Revisit if `bench_steps` shows it.

- The shared read slice uses a graveyard-and-exile revision so an exile-only
  zone move refreshes a layer that counts exiled cards.
- The catalog guard checks registered definitions and their inset spells.
  Catalog registration supplies the back faces, meld results, tokens and emblems.
- The ten-Forest regression treats 155 visited states as an upper bound so a
  cheaper search can pass. Its payable and unpayable controls cover legality.
- The classifier returns `None` for settled statics. A retained static may
  have an empty read set, so the catalog guard still checks it.

## MTG-685 sync

Main retains the shared scratch paths for MTG-671. The MTG-685 plan and tour
are archived in `.lf/scratch/mtg-685-review` alongside its earlier reviews.

## MTG-716 sync

Consign uses the composable target clause from main. Its ability branch adds
an optional kind restriction, so clauses that accept either ability kind keep
their existing serialized form.

## MTG-703 sync

The Academy fixtures use main's recorded commands, which match the Hobbit
branch's commands. The combined catalog gets new conformance receipts under
`hob-batch-1-target-clauses`. The main-side receipts remain as frozen evidence.

## MTG-716 and MTG-703 sync

Mind Twist selects X cards from the targeted hand and discards them as a
batch through the random selection path used by Curse-Marring Demon and
Getaway Barrel. The Academy openings retain main's Commands, which match
the FRA branch's Commands. The active receipts use the combined catalog.
The FRA review notes are archived in `.lf/scratch/mtg-716-review`.

## MTG-697 recurrence trial

The tracked `scratch/plan.md` holds the Scene plan. Chunk recurrence during
learning only, where the trace showed the backward cost. Collection can use
the existing packed GRU in both trial arms.

## MTG-697 attention trial

Pass 7c in `scratch/plan.md` compares explicit log-count bias and direct
packing of the same FlashAttention coordinates. Both candidates failed
their policy parity gates. Pass 8 uses the measured L4 preparation results.

## MTG-697 preparation promotion

Use chunk-wide readings for every packed Scene execution chunk. At w160l8
with 64 rows, both preparation phases improved and the two active-time
blocks disagreed. Keep that active-time result inconclusive and use one
preparer for all workloads. The combined preparation timers do not isolate
native packing cost, so defer a Rust packing trial.

## MTG-697 parity follow-up

RunPod had no L4 capacity and Colab refused a new assignment. Etude quoted a
free slot on an existing three-slot Colab L4. The check compares scores and
can share the GPU because it does not measure speed. Keep the probe declaration
at its exact source revision and the review order in the Task's existing
`scratch/tour.yaml`.

## MTG-582 sync

The Academy openings use main's recorded Commands, which match the VOW branch's
Commands. The Hobbit and VOW receipts use the suffix `hob-batch-1-vow-commons`.
The branch keeps its VOW plan and tour in `scratch/`.

The MTG-582 compress pass keeps the existing JSON shapes for searches and
library looks. It uses the Serde attributes on each selection domain. The
VOW reading order and handoff record stay with its plan under `scratch/`.

The FRA sync uses the shared benchmark advance helper and keeps both catalog
fixtures' entries. The refreshed receipts use the suffix
`fra-special-guests-hob-batch-1-vow-commons`.

## MTG-697 sync onto `cae2b0cf2e`

The Scene plan, review, questions and tour stay at the active `scratch/`
paths. The incoming MTG-582 versions are recorded in the main commit.

## MTG-697 critic attribution

Use the shared Colab L4 for the fixed-row checks because placement
does not affect the timing comparison. Select Opt and its offered
payment through the native decision frame to keep the fixture independent
of text rendering. Use the merged engine tree for the fixture. The
pre-sync failure remains available at its frozen revision.

## MTG-697 deterministic block control

Set the cuBLAS workspace in the diagnostic subprocess and keep the ordinary
fused-Adam gate in its own process with the recipe environment. Reuse the
shared L4 slot for numerical attribution. The compile follow-up changes
only the compiled CUDA BF16 gradient tolerance.
