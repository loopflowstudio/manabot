# MTG-240 decisions and assumptions

Headless kickoff choices (reversible, recorded for ship-review):

1. **Repair the two residual Layer 6 keyword timestamp defects and add full regression/parity coverage rather than closing MTG-240 as superseded by MTG-244.**
   - Commit `423dd2fcde` (MTG-244) already deleted `statics.rs::keywords_with` / `recorded_keywords_with` and moved Layer 6 into `managym/src/flow/layers.rs`, so the original `Indefinite LoseKeywords` / `Indefinite AddKeywords` / `EndOfTurn LoseKeywords` ordering bug in `statics.rs` is already gone.
   - Probing `layers.rs` still found two real Layer 6 keyword timestamp defects: (a) `GrantStatic` re-attachment tie-breaks on `NodeKey` (which starts with the grantor's `PermanentId` slot), flipping CR 613.7a relative order when `grantor_slot < host_slot`; and (b) entry keyword counters fall back to `p.timestamp` instead of `p.id`, jumping forward if an Aura/Equipment re-attaches. Furthermore, no test covers the MTG-240 `LoseKeywords` counterexample across cleanup or verifies cross-observation parity.
   - Alternative passed over: adding tests only with no `layers.rs` changes. That would leave the CR 613.7a slot-order bug live on real cards (`Colossus Hammer` + `Rune of Flight`).

2. **Add a second timestamp (`acquired: PublicId`, named in decision 5) to private `layers.rs` node/seed structs rather than changing `NodeKey` layout.**
   - `coverage_static_source` (`layers.rs:473`) decodes `NodeKey`'s leading `[source, slot, ..]` elements to attribute printed statics. Keeping `NodeKey` intact and adding a 4-byte `acquired` preserves coverage attribution, zero-allocation inline `NodeKey`, and `GameState` size ceilings.
   - Alternative passed over: prefixing `NodeKey` with creation timestamp. That would force `NodeKey::Heap` allocations on ordinary seed statics and complicate `coverage_static_source`.

3. **Keep entry keyword counters out of `Permanent::keyword_counter_timestamps` and fall back to `p.id` in `layers.rs:1783`.**
   - `PermanentData.keyword_counter_timestamps` emits `FactKind::KeywordCounterTimestamp` rows in v11. Keeping entry counters implicit (using `p.id`, which is already the immutable entry timestamp serialized as `PermanentData.id`) avoids changing observation fact counts for existing cards that enter with keyword counters while fixing re-attachment timestamp drift.
   - Alternative passed over: populating `keyword_counter_timestamps` in `ZoneEntry::permanent`. Reversible if an explicit entry-counter fact row is ever wanted.

4. **Exercise Python cross-observation parity with real catalog cards (`Colossus Hammer`, `Rune of Flight`, `Emerald Charm`) rather than adding a Python test-only `apply_continuous` binding.**
   - Keeps `managym/__init__.pyi` and `tests/public_api.json` untouched on the `0.3.x` patch line while testing static loss, intervening grant, EOT `LoseKeywords(Flying)`, and cleanup end-to-end across `Observation`, v11 `observation_arrays`, `capture_text_decision`, and `experience_projection`.
   - Alternative passed over: exposing a private binding or fixture helper on `managym._managym`. Unnecessary when real catalog cards construct the exact Layer 6 sequence cleanly.

## Plan review (concept-review, headless)

5. **The second sort key is named `acquired`, not `relative_timestamp`.** It is when the object got the ability, the fact `GrantKey.timestamp` already carries for granted triggers. Private to `layers.rs`; reversible.
6. **Copied statics that ignore re-attachment are a named defect with a `Copy Artifact` + `Colossus Hammer` test.** The kickoff plan changed line 1729 to `max(copy, p.timestamp)` without listing or testing it. If the directed test is green on the base commit, the change is dropped.
7. **The entry keyword-counter fix stays as one token though no catalog card reaches it.** Recording the timestamp at `attach` (so v11 can rank it) waits for a card that needs it.
8. **A grant older than its host applies before the host's printed statics.** CR 613.7a leaves that tie open; Phase and Forge give no precedent. Reversible by flipping one comparison.

## Sync with main

Keep the four conflicting scratch files scoped to MTG-240. The MTG-228 versions remain in main at `0ceae02f9d`. Its Earthbend regressions and shared QA notes merge unchanged.

## Implementation probes

- Battlefield permanent rows are append-only. The card regression starts with a normal cast of Rune of Flight, then permutes the Rune and Hammer rows and the reverse object index without changing their timestamps or attachments. The fixture fails on the base at the flying assertion after re-equip.
- Copy Artifact and copies with no duration change the object definition directly, so the Copy Artifact probe passed on the base. A fixture spell with an end-of-turn `Effect::BecomeCopy` makes a live layer-1 record and fails the same flying assertion on the base. Keep the copied-static repair for that case and leave the copy record's own timestamp unchanged.
- Keep both sort keys in a single private `EffectTimestamp`. Applying an effect still passes only its effective timestamp to `NodeContext` and `GrantKey`.

## Python parity

- Keep the single-use Hammer/Rune/Charm scenario beside its test and reuse the
  command and turn helpers from `tests/fixtures/representation.py`. Editing the
  shared fixture made the diff verifier select unrelated Rust and Python suites.
- Wind Drake has printed flying, so the fixture witnesses Hammer removing it
  and Rune restoring it before Charm resolves. A saved Forest land play on each
  seat holds a live decision at both checkpoints with native skipping enabled.
- The experience wire keeps the effect on the affected permanent, not in a new
  shared field. Check the payload and timestamp there and the shared header,
  keyword detail and exact target join in v11.
- The dev CPython 3.13 build and atomic install took 85.60 s. The scoped verifier
  (`run --base 77c69976d4f110d84d37ceb26ec976c6b0c5da10`) passed all 13 shared
  transport tests in 1.79 s (2.986 s with warm build and install). The public API
  check passed in 11.059 s. Ruff and `git diff --check` also passed.

## Granted-static review correction

- Start `e4584c1763c708ec59225d4ef4795a8ace1af719`. Use Goldvein Pick as the
  temporary copy: it stays Equipment without removing flying, and the +1/+1
  verifies the copy is active and still attached. Resolve the real Rune and
  Emerald Charm, and use a fixture spell for the temporary copy record.
- On the pass base, the exact regression failed at the flying assertion after
  the copy resolved (42.16 s build, 0.03 s test). Changing `GrantStatic` to read
  the host's own `Permanent.timestamp` made `cargo test --test rules_tests
  cr_613_7` pass 7 tests (6.60 s build, 0.08 s tests). `cargo test -p managym-cards
  --test h_l khm::cr_613_7a_rune` passed both reattachment tests (37.42 s build,
  0.03 s tests). Rust format and whitespace checks passed.
- The pass-base verifier preview selects 17 card roots, whole rules and
  conformance binaries, vector tests, and four Python files. The full `run`
  would exceed the narrow implement scope, so no pass receipt was written.
  Leave those checks, the release build, and Engine Budget to CI.

## Compression

- Definition-derived statics on one permanent share the source seed's timestamp.
  Granted statics, counters, emblems and resolved records keep their timestamps
  on their dynamic nodes. No ordering or cache key changed.
- Both temporary-copy tests resolve the same fixture spell, selecting the
  subject and original by name. Both Rune slot orders still use the real
  Hammer equip activation.
- `cargo check -p managym-cards` passed. One debug nextest build with
  `CARGO_BUILD_JOBS=2` passed 11 tests with the filter
  `test(cr_613_7) | test(scene_shows_intervening_flying_grant) | test(cr_613_keyword_predicate_dependency)`.
  The three affected Python projection tests passed on the rebuilt dev
  extension in 1.51 s.

## Publication review

- `lf sync --manual` found no conflicts. The branch and `origin/main` share
  base `0ceae02f9dfd257fbf1172bfbbb8853ce7c01e18`. Review edits only narrow
  the QA claims and clarify the engine guide.
- `uv run --no-sync python scripts/verify_plan.py run --base origin/main`
  passed in 250.369 s. It ran 370 rules, 2,562 card, 3 catalog conformance,
  62 observation, 40 vector, and 289 Python tests on a rebuilt dev extension.
- The focused frozen replay and Scene filter passed 18 tests. The full
  `uv run --no-sync python scripts/verify_plan.py rust-suite` run passed
  3,913 tests with one skipped. The 54 additional Python world binding,
  pinned pilot, Elemental, Academy choice, and authored-match parity tests
  passed. The public API snapshot, Ruff, Rust format, and whitespace checks
  passed.
- The recorded captures for the 200 paired QA games match byte-for-byte.
  That is evidence for the sampled decks. Directed Rust fixtures still
  witness the reversed slots, live copies and implicit entry counter.
- Release `bench_states --sizes 4,8,16 --layers characteristics attachments
  diverse-statics mixed venom-team` matched the base on the closing digest and
  all 54 work rows. The largest measured peak RSS was 44 MiB. The comparison
  excludes wall time because the host was busy. Engine Budget remains a CI
  check and the committed baseline is unchanged.

## Ship review (headless)

- PR #797 (`8efcee3491`) passed CI including `Engine Budget` (run `47557522938`,
  job `145791119476`, artifact `15948474466`): `steps throughput` 29,108.8/s
  vs 30,005.8/s (−2.99%), `search total` 74.906 s vs 71.964 s (+4.09%),
  `search worst reply` 1.753 s vs 1.709 s (+2.57%) against reference
  `142f2748d`, with all four digests identical. Comparing merge base
  `0ceae02f9d`'s own CI run (`47551997277`, −2.83% steps / +4.16% search total /
  +2.41% worst reply vs `142f2748d`) shows the offset predates this PR; net
  delta from `layers.rs` is ~0.0% (within runner noise).
- Bundled all three deferred timestamp-renewal findings (CR 613.7f/g face
  changes and transforms, v11 entry keyword counter timestamp preservation on
  renewal, and `CopyData` `unwrap_or(permanent.id)` alignment) into one
  follow-up Task `b8dfab` in wave `engine` (pending Linear sync).
- Updated `.lf/scratch/tour.yaml` (`at: 8efcee349167bae65e08933c4c992440dd2e2aaa`)
  and compiled `.lf/scratch/ship-review.html`. Decision: advance.
