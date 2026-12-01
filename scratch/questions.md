# MTG-585 assumptions and follow-ups

## Machine `sccache.json` inventory for `manabot`

- Observed on 2026-12-01: `~/.cargo/config.toml` points at Loopflow's pinned `sccache` (`ca81ec2a2566efc623692741440d99c710268841`) with `SCCACHE_CONF=/Users/jack/.cache/loopflow/sccache.json`, but `~/.cache/loopflow/sccache.json` currently lists only `/Users/jack/src/loopflow*` worktrees and zero `/Users/jack/src/manabot*` worktrees (`manabot` also has no `post-checkout` hook yet).
- Assumption for MTG-585: `scripts/bench_card_rebuild.py` uses a private `SCCACHE_CONF` / `SCCACHE_DIR` / `SCCACHE_SERVER_UDS` listing its cohort worktrees (matching `~/src/loopflow/scripts/benchmarks/crate-rebuild/`) rather than mutating `~/.cache/loopflow/sccache.json`. Registering `manabot` worktrees globally and adding target seeding belongs to a follow-up build-speed Task (mirroring LOO-922).

## Design choices marked for review in `scratch/plan.md`

Concept review 2026-12-01 recommendations taken headless (see plan "Design"):
1. `CardSets` in `managym-state`, single `#[no_mangle] managym_card_sets` in `managym-cards` (no build.rs/`#[used]` pins; Linux link unproven until first ubuntu CI run, fallback `-Wl,-u`).
2. Engine package manifest at `managym/src/Cargo.toml`, `lib.rs` unchanged (fallback: `managym/engine/` with `#[path]` mounts).
3. Top crate root at `managym/extension.rs` (name chosen headless).
4. Pass 3 compares three incremental arms (off / whole profile / cards+top only), decided after the data.

## Comparison base after sync

Pass 2 compares against `bde0e6578`, the synced Task base. The earlier
`9187912ab` predates ten Foundations Special Guest implementations and their
tests. The synced base keeps those workload changes in both measurement arms.

## Extension target in source distributions

Maturin archived `extension.rs` but stripped the `[lib]` table from the staged
manifest. Cargo then selected the engine's `src/lib.rs` for the top crate.
Keeping the same Cargo definition as an inline table preserved the extension
target through `uv build --sdist` and `cargo check --locked` on the unpacked
archive. [Maturin's target pruning](https://github.com/PyO3/maturin/blob/v1.14.1/src/source_distribution/cargo_toml_rewrite.rs#L606-L685)

The old test-directory exclusion also dropped two `managym/src/` files. Wheel
exclusions now target the integration test directories, and release validation
checks that every engine Rust source in the source distribution is in each wheel.

## Paired benchmark setup

The two arms have separate caches. Both seed the unedited directed test and
ordinary build before timing. The ordinary build uses a different feature
set from the test, so each measured worktree also runs an untimed build
before its third edit. That times rebuilding a card in an existing dev
target. Each cohort uses its own three text changes, shared by the two arms,
so the previous cohort's edited artifacts do not make a later edit a hit.

## Test profile default

The default assumes card authors run successive edits in the same target.
The directed Ancestral Recall measurements cover one edited string on macOS.
Ubuntu linkage and the cost across the full debug suite remain for CI.

## Built-seam concept review (2026-12-01), taken headless

Q1a content pack sole `CardSets` reader; Q2a `melded_faces`; Q3a keep
incremental test profile; Q4 keep `managym/extension.rs`. Alternatives in plan
"Pass 4".

## Seam concept review after Pass 4 (2026-12-01), taken headless

- Q1a renames `melded_faces` to `meld_results`. Q1b would keep the field name
  and correct the citation. CR 713.5c defines the combined face's
  characteristics, and CR 713.2g names Ragnarok. CR 713.8 governs a melded
  permanent leaving the battlefield.
  [Comprehensive Rules, 2026-11-06](https://media.wizards.com/2026/downloads/MagicCompRules%2020261106.txt)
- Q2a makes setups read `world_pool()`. Q2b would keep the catalog's
  separate eligibility filter for authored setups.
- Q3a leaves pack-recorded definition kinds for a separate Task.

## Card-edit documentation

The card-test README owns the worked command and expected Cargo output.
The development and engine guides keep a runnable example and link there.

## Large set files after QA (2026-12-01)

QA measured one-string edits from a clean incremental baseline: the
`managym-cards` library took 1.0 s for `lea.rs` and 17.8 s for `tla.rs`
(11,585 lines), about its non-incremental cost. Splitting `tla.rs` (and
`fdn.rs`) into modules would let incremental compilation reuse the rest of
the set. That changes the one-set-file layout in `CLAUDE.md`, so it is a
separate Task, not part of MTG-585.

## Ship review replies (2026-12-01)

On the meld-result finding (Q3 / f3): "File a task and run it on auto?"

On sccache registration (Q2 / f2), replying to the note that real worktrees are not registered with the shared sccache: "When you land this lease handle this"

Ship review answers (page): "(1) Bench examples lost blake3: Fix here (2) Register manabot worktrees with the shared sccache: Fix here (3) Meld results and fixtures inferred from an empty key plus a Scryfall id: File Task" then "otherwise lg2m ship it"

## Headless ship-review decision pass 1

Measure TLA's remaining single-edit cost after MTG-586 separates builds and
tests by set. Decide whether to split the TLA set file itself from that
measurement. The current QA run measured 19.4 s end to end, so the remaining
cost matters, but the existing Task already owns the next measurement.
