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

## MTG-597 assumptions and choices

- **Record location (reversible).** Place `targets.tsv`, `targets/<list>.tsv`, and `review.jsonl` directly under `.lf/wave/coverage/`, leaving `.lf/wave/coverage/research/coverage-2026-12/` byte-for-byte frozen so `verify_roadmap.py` keeps passing.
- **Single paper Arena target list (reversible).** Represent Stage 3 membership as one `targets/arena.tsv` (~15.8k rows) rather than 195 per-bucket files; compute the newest-first per-set Arena bucket breakdown in `report` from Scryfall bulk data.
- **Special Guests and bonus sheets as first-class target lists (reversible).** List `*-spg` and bonus sheets (`fin-fca`, `tla-tle`, `eoe-eos`, `spm-mar`, `msh-mar`, `sos-soa`, `tmt-pza`, `trk-sds`) directly in `targets.tsv` beside their host sets so Limited obligations never disappear from ownership or counts; keep `refresh_printings.py`'s `boosters.tsv` index set unchanged so unflagged sets stay outside `Limited.of_boosters`.
- **Defect linkage (reversible).** Combine optional `defects: ["MTG-<n>"]` in `review.jsonl` with `#[ignore = "MTG-<n>: ..."]` in `managym/cards/tests/cards/<set>.rs`, treating linked IDs as open offline and reconciling open/closed status when `--tasks-json` or `--check-open-tasks` is supplied.
- **MTG-428 in `fdn.jsonl`.** `Demonic Pact` (`ori.demonic_pact`) and `Maze's End` (`dgm.mazes_end`) are already `"status": "implemented"` in `.lf/wave/coverage/research/standard-2026-11/sets/fdn.jsonl` (from commit `10217a2f0`), with stale `"confidence": "full-text planning review; runtime behavior unverified"`. Refresh those two `confidence` fields to `"native card fixtures passed"` and confirm both as admitted + verified during `fdn` reconciliation.

