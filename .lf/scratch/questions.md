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

## MTG-669 execution choices

- Compare decision throughput within each training seed. Seed 66901 uses Colab L4, and the requested seed 66902 placement uses the existing shared RTX PRO 6000 Blackwell rental. Record the actual concurrent load and launcher cost for each.
- On the shared 16 GiB Mini, use one Etude evaluation worker, one four-leg deal per assignment, and a 128 MiB MLX buffer cache. Keep the declared deals, opponents, replay checks, and calibration precision.
- Use one fifth attempt for scalar seed 66901 to carry its u393 rolling save through u400 within the original dollar cap. After both Blackwell workers stopped, resume seed 66902 together on Colab G4. Keep the launcher costs and the cross-device timing visible.
- Following Etude's overrun on seed 66902, use an existing positively priced L4 for the final seven seed 66901 scalar updates only if the launcher's quote fits the remaining run allowance. Preserve other experiments' allocations.
