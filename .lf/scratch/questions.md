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
