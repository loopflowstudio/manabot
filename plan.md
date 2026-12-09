# Plan: mana-solver known_heavy ceilings (Task 4eb127)

## Outcome & demo
Fewer solver calls/states on the heavy mana states, with byte-identical gameplay/search digests, and
`managym/perf/stress_states.json` `known_heavy` shrunk to what is still genuinely heavy.

Demo (all `CARGO_BUILD_JOBS=2`, sequential, from repo root; binary built with
`cd managym && cargo build --release --features benchmark --example bench_states`):

    uv run --no-sync python scripts/stress_states.py --artifact .lf/scratch/after
    # compare .lf/scratch/base/summary.json (captured at 229871abdf): every state's `digest` equal;
    # work.calls/states/boards/coupled_forks and instructions_retired lower on the five heavy states.

Plus uninstrumented release `bench_steps` / `bench_search` before/after with exact-digest compare
(`/usr/bin/time -l` retired instructions), and `cargo nextest run --profile ci --ignore-default-filter -j 2`
for `flow::mana` tests.

## Baseline facts (probed, from .lf/scratch/base/summary.json)
The steer's list is partly stale; current `main` already folds candidates (229871abdf).

| state | peak work now | ceiling in known_heavy | instrs |
|---|---|---|---|
| fin_kicker_land_sacrifice | boards 168, coupled_forks 0 (default ceiling 30000/20000) | boards 100000, coupled_forks 100000 | 0.91G |
| counted-tap | calls 48926, states 34430 (cell `counted-tap[16]/cast-choice/search`), max_plan_calls 95 | 100000 / 100000 | 3.79G |
| float-origins | calls 31972, max_plan_calls 8282 | calls 100000, max_plan_calls 20000 | 2.93G |
| diverse-mana | calls 28481, max_plan_calls 1979 | calls 100000 | 1.36G |
| mixed-pools | calls 12518 (under default 20000) | calls 50000 | 1.31G |

Consequences:
- fin_kicker_land_sacrifice and mixed-pools are already under the default ceilings: drop both entries
  now (pure config win, no engine change needed). fin_kicker has no remaining CoupledPayment forks in
  its own cell, so there is nothing left to dedupe there; the other `coupled_forks` peaks
  (fin_casting `fca-mana` 6857, hob_history 3040, core 1503) are under the 30000 default.
- counted-tap is the one real target (3.8G instrs, 34k states vs 20k default); float-origins and
  diverse-mana are secondary and tightened to their measured peak plus headroom (or the default if
  prune work brings them under).

## Source of truth & affected surfaces
- Solver: `managym/src/flow/mana.rs` (planner `plan` ~L3017, counted choices ~L3251/6001, counted
  activation payable ~L6276), `mana/matcher.rs` (`CountedTaps`, `counted_choices`,
  `counted_taps_suffice`), `mana/coupled.rs` (`CoupledSearch`, `CoupledMemoKey`).
- Counters come from `bench_states` (`calls`, `states`, `max_plan_calls`, `boards`, `coupled_forks`);
  gate is `scripts/stress_states.py` against `managym/perf/stress_states.json`.
- Digests (bench_states per-state `digest`, bench_steps/bench_search) are the semantic oracle; frozen v11
  layout untouched. No observation/encoding changes.
- Absent known_heavy entry means the default `ceilings` apply (stress_states.py L411).

## Passes
1. **Probe first (could kill the plan).** Add temporary counters (not committed) to attribute
   counted-tap's 48.9k calls: per caller, and distinct vs repeated (state-signature, query) pairs, where
   signature = tapped/untapped set of counted-tap candidates + pool + saved-caller list. If repeats are
   <~2x, abandon dedupe for counted-tap and only prune (pass 2b). Record result in the commit message.
2. **Dedupe.** Mechanism: key repeated probes by an exact canonical key and reuse the answer within one
   plan/search, in the style of `CoupledMemoKey` and the 229871abdf hashed-key candidate fold:
   (a) `CoupledPayment` board-legality probes keyed by (board signature restricted to sources, cost,
   obligations) so equivalent forks answer once; (b) counted-tap planner states: collapse
   interchangeable counted-tap candidates (same ability, same tapped/summoning-sick status, same
   saved-output role; `mana/interchangeable.rs` already models this) and stop expanding states after a
   single use is funded. Prefer reshaping existing memo/interchangeable types over a new cache; memo
   lifetime is one plan call, so no cross-step invalidation design is needed (the bench note says
   cross-step sharing needs one; that stays out of scope).
   Exactness test: for each pruned shape, a unit test in `mana/tests.rs` asserting identical
   payable/plan result vs the unpruned search on small boards (counted-tap with N Healers, one
   tapped/sick).
3. **Measure and tighten.** Rebuild, rerun stress_states (digest equal, counters down), bench_steps and
   bench_search before/after exact-digest, then edit `stress_states.json`: delete fin_kicker and
   mixed-pools; lower remaining ceilings to measured peak rounded up ~25%; drop entries that fall under
   the defaults. Also refresh the `counted-tap` / `diverse-mana` description strings in
   `bench_states.rs` if they stop being true.

## What goes
- `known_heavy` entries `fin_kicker_land_sacrifice` and `mixed-pools` (and any others that reach the
  defaults); stale "residual" wording in bench_states descriptions that the change resolves.
- Temporary probe counters: never committed.
- Excluded: cross-step answer cache, any digest-changing pruning, v11/Observation changes, new
  ceiling keys.

## Boundaries
No auth/secrets/untrusted input: no security review. Run builds/benches sequentially, `CARGO_BUILD_JOBS=2`,
one process at a time (about 64 MiB RSS per state; no GPU, no load generators).

## Assumptions (headless)
- Treated the steer's fin_kicker/mixed-pools premise as stale given the measured baseline; tightening
  them is done regardless of engine changes.
- If pass 1 shows counted-tap repeats are not dedupable exactly, the deliverable is the ceiling
  tightening plus a note in the `counted-tap` description; no speculative pruning.

## Review targets (concept-review, plan pass)
- Commit 1 deletes `known_heavy` entries `fin_kicker_land_sacrifice` and `mixed-pools`; `scripts/stress_states.py` still passes on both.
- Pass 1 probe starts from the existing "counted tap scans stop once a single use is funded" behavior (bench_states description); only repeats beyond it count. Repeats <~2x => ceilings-only deliverable.
- Any pruning keeps every bench_states `digest` byte-identical, with a `mana/tests.rs` exactness test.
- Remaining `known_heavy` ceilings = measured peak +25%; `counted-tap`/`diverse-mana` descriptions match the new measurements.

## Docs (write-docs pass, 2026-12-09)
No user-facing docs change: this is solver perf plus config. `docs/development.md` L1185-1188 already
states the ceiling rule (override only when a state exceeds half a default; value = smallest 1/2/5×10^n
at least 2× measured peak; absent entry = default). Open question for implement: pass 3 says "peak +25%",
which conflicts with that documented rule. Assumption: follow the documented rule (2× peak, 1/2/5 steps).

## Implement progress
- Pass 0 done (commit "Drop the fin_kicker_land_sacrifice stress override..."): removed `fin_kicker_land_sacrifice` from `known_heavy`.
- Decision: `mixed-pools` stays (peak calls 12518 > half of default 20000, so docs/development.md rule keeps a 50000 override; 2x-peak 1/2/5 values for counted-tap/float-origins/diverse-mana already equal the current ceilings). Ceilings only shrink if the engine pass lowers peaks below those thresholds; revisit `mixed-pools` the same way.
- Next pass (probe, pass 1): `PaymentQuery` (mana.rs ~L1909) has no Hash; temp-instrument `counted_choices` (~L3251) and `payable`/`activation_payment_possible` callers with a hashed (pool, obligations, reservations, counted candidates+selected, source tapped state) signature, run `bench_states` counted-tap with a release build (CARGO_BUILD_JOBS=2), report distinct vs total calls. <2x repeats => stop, ceilings already at the doc rule, update the counted-tap description only. Do not commit probe code.
- Pass 1 (probe) done, nothing committed: hashed signature (sources Debug, pool, obligations, policy, counted candidates/count/selected, reservations, pin) at `Model::payable` entry on counted-tap (whole bench run up to the search cell's first ~10k queries): total=10000, distinct=493 => ~20x repeats, above the 2x bar, so dedupe is worth building. Note `payable` entries (~10-14k) are far fewer than reported `calls` (48.9k), so `calls` counts planner-level steps, not payable queries; repeats may span plan steps/rollouts (exact-identical sources tapped state), i.e. a cross-step cache would be needed. Not yet known whether repeats fall within one `plan` call. Next pass: extend probe to tag a plan-call id (reset on `plan` entry) to split within-plan vs cross-plan repeats; if mostly within-plan, add a per-plan memo of `payable` keyed by that signature (needs hash/Eq on PaymentQuery parts: Obligation has Hash; ManaSource only Eq, Mana unknown) and mana/tests.rs exactness test; if cross-plan, memo on the model with sources-tapped-state key or stop at ceilings-only.
- Pass 2 (read-only, nothing committed): code reading before extending the probe. `Model::plan` -> `cached_plan` -> indexed_plan / direct / `cached_search`; `cached_search` already hits a per-fork `PaymentCache` FIFO (mana.rs ~L1862, keyed by sources+life+pool+obligations+policy) that survives across plan calls, so exact cross-plan repeats of full searches are already absorbed. Remaining uncached work is the `payable` index path (`with_supply(... index.payable(pool, demand, reservations, counted))`, ~L3200) and the counted-activation `model.witness` path (~L3374, begin_plan at L3374/3424). So the probe's 20x repeats at `payable` entry are mostly answers the matcher recomputes. Next probe: add thread_local plan-id counter bumped in `Model::plan` (L3017) and the two begin_plan sites at L3374/L3424, log (plan-id, signature) and count within-plan vs cross-plan repeats; if within-plan dominates, memoize `payable` in a per-plan HashMap keyed by the signature (needs Hash/Eq on ManaSource/Mana); if cross-plan, extend PaymentCache with a payable-answer entry keyed the same way. Stress gate still not run after pass 0.

## Pass 4 result (probe run)
Temp probe on `payable` entry (hash of pool/obligations/reservations/pin/sources Arc ptr), counted-tap[16] search: ~10k+ payable calls, ~3.3k distinct sigs (~3x repeat) but only ~95 repeats within the same plan; the rest are cross-plan. Per-plan memo would save ~1%. Cross-plan answer cache needs a sound source-state key and a cache invalidation design (out of scope per plan). Decision: stop; deliverable = pass 0 ceiling removal (fin_kicker); remaining known_heavy entries already match docs rule (2x peak, 1/2/5). Probe reverted, tree clean.
