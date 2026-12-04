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

## MTG-696 evaluator recovery

The Mini reboot cleared the launch checkout in /tmp. Resume the original deal
schedule from the clean launch commit in ~/src/manabot-mtg696-eval on mini-heart,
using one Metal worker and the existing Etude records in R2. The retained Mini
track directory and R2 still contain the pre-reboot results.

The first resumed worker peaked at 10.4 GiB while a second experiment used
10.4 GiB on the 16 GiB Mini. Etude saved the pass on SIGTERM. Limit reusable
MLX buffers in this experiment's Metal worker to 128 MiB for the remaining
deals. The allocator setting lives in the evaluation venv, outside the tracked source.

Use Etude’s latest completed record per deal for the reported score. Preserve
the original and later scores together for the 216 two-epoch endpoint deals
repeated before abandoned local records were recovered (Etude Task a3689f).
