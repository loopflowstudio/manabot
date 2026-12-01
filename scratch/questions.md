# Assumptions & reversible choices (MTG-586 kickoff)

Headless kickoff — reversible choices taken and recorded for review:

1. **In-place set paths via `#[path]`:** Kept `managym/cards/src/<set>.rs` and `managym/cards/tests/cards/<set>.rs` at their current paths rather than moving ~270 files into sub-crate directories. Proved `maturin sdist` + unpacked locked build, cross-worktree `sccache` hits, and `cargo fmt --all -- --check` all succeed with `#[path]`. Reversible if pure per-crate directory trees are preferred after open VOW/FRA Tasks land.
2. **15 set crates (9 standalone + 6 alphabetical buckets) + `tokens` + `common`:** Isolated all large/active sets (`tla`, `fdn`, `fra`, `sos`, `tle`, `hob`, `tdm`, `fin`, `vow`) and grouped the remaining 127 small sets into 6 balanced alphabetical crates (1.9k–3.7k lines each) rather than creating 136 crates (excessive CI link time) or pre-splitting tiny 38–221 line future sets (`msh`, `spm`, `tmt`, `ecl`, `eoe`, `dft`). `lea.rs` stays in `h_l` (2.5k lines) so the Ancestral Recall benchmark measures a real bucket rather than an isolated 577-line set. Reversible by moving one line between crate manifests with zero file moves.
3. **Incremental profile scope:** Kept `incremental = false` on all set crates, `tokens`, `common`, `test-support`, and the 4-line top `managym` crate so fresh worktrees hit shared `sccache` for every untouched set crate (`tla`, `fdn`, etc.), retaining `incremental = true` only on `managym-cards` (the 250-line aggregator + its split test binaries). Pass 3 will benchmark `managym-cards` incremental on vs off to confirm the default.
4. **`managym-test-support` crate on `managym-engine`:** Promoted `managym/tests/support/` to a workspace crate depending only on `managym-engine` (never `managym`), with `Scenario::snapshot`/`restore` and shared card-test helpers behind a `fixtures` feature, so card edits never recompile 3,100 lines of test helpers.

# Concept review (2026-12-01) choices taken headlessly

5. **One check command:** guidance teaches `cargo check -p managym-cards`; no doc names a set crate (review Q1 a).
6. **Lightning Bolt printed characteristics** owned by `managym-cards-shared`; `lea.rs` and `sos.rs` both read it (Q2 a). `common` renamed `shared`.
7. **`enters_prepared` stays in `managym-cards-shared`** (Q3 b) to avoid 35 call-site rewrites while FRA PRs #670/#673 are open; moving it to `managym-state` as `PrintedCharacteristics::prepared` is deferred. Alternative: do it now.
8. **No `vow` test root** until the first VOW test file lands (16 test roots, not 17).
9. **Q4 open:** any edit shape beyond one-card / multi-set / state-edit for the benchmark? None added.

# Pass 3 measurement choices

10. The three-file edit touches LEA, GTC and SOS. The baseline filters its one test binary to all modules mounted by the three split roots, and each cohort checks that the same number of tests passed. Comparing listings caught one extra baseline `pjou::` test selected by `jou::`. After excluding that suffix collision, all 202 names matched.
11. The VOW trial runs the shared printing-index test. This revision has no VOW-specific test root.
12. The rules-type trial changes a comment beside `CardType` to invalidate Cargo's state dependency without changing game behavior. The workspace build comparison measures cold build and link time and allocated debug target space.
13. Workspace and directed seed builds use separate targets. Reusing the workspace artifacts locally skipped cache entries required by the scoped package selection in a fresh worktree. The timed cohorts use the corrected cache seed.

# Built-code concept review (2026-12-01) choices taken headlessly

14. Test-root rule fixed as "the root named after the set crate that compiles the set file", checked by the catalog guard (review Q1 a).
15. The 1 MB `docs/benchmarks/card-rebuild-per-set.json` stays committed beside the MTG-585 receipt (review Q2 a); alternative: publish to the artifact store.
16. `enters_prepared` move to `managym-state` waits for FRA PRs #670/#673 (review Q3 a); only a doc comment now.

17. This pass keeps the measured crate layout and uses the existing 69-trial receipt to check the benchmark refactor. A one-crate Cargo workspace exercises the repaired size measurement.
