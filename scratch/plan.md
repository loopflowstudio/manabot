# Plan: Context engineering — split root `AGENTS.md`, refresh `manabot/RESEARCH.md`, and add `experiments/ledger.tsv` (MTG-692)

## User-visible outcome

- **No truncated root instructions.** Every agent session (Antigravity, Claude Code, Codex) reads the entire root `AGENTS.md` (`CLAUDE.md -> AGENTS.md`) without truncation, staying at ~12–15 KB (hard CI ceiling 18,000 B; scoped guides 23,000 B, both below Antigravity's measured 23,970 B single-file truncation limit).
- **Subsystem rules moved, not rewritten.** Every line of the 81,698 B root `AGENTS.md` lands, verbatim, in exactly one guide: root or a directory-scoped `AGENTS.md` (`managym/`, `managym/cards/`, `manabot/`, `manabot/training/`, `manabot/eval/`, `academy/`, `managym/academy/` pointer, `experiments/`), each with a sibling `CLAUDE.md -> AGENTS.md` symlink.
- **The routing table is the mechanism.** Root `AGENTS.md` opens with instructions of the form "Before reading or changing files under `managym/cards/`, read `managym/cards/AGENTS.md`." Tasks start agents at the root, and only Claude Code loads a subdirectory guide on file touch; Codex and Antigravity read root-down to the start directory. Each domain skill names its guide in one line so a Graph step reads it before it plans.
- **Anti-bloat guardrail.** `.lf/skills/reflect.md` routes new rules to the deepest guide holding the code they constrain, and `tests/infra/test_context_docs.py` enforces the root ceiling, scoped-file hygiene budget, symlinks, and that the routing table names every scoped guide and every named guide exists (CI `python_unit`).
- **Current research program.** `manabot/RESEARCH.md` says what the program is trying to learn, what it knows (citing ledger ids) and what is open, and names the standing recipe only by link (`manabot/recipes/tla_trophy.md`, `docs/experiments.md#the-standing-tla-recipe`) instead of copying its settings, so `tla-v4` changes one file. Every heading anchor linked from other docs stays.
- **Scannable experiment ledger & clear experiment goals.** `experiments/ledger.tsv` has one row per tested lever stating where it stands now (edited when a later experiment changes that), replacing `experiments/README.md#index`. `.lf/skills/experiment-{design,report,review}.md`, `.lf/skills/experiment-measure.md`, `docs/experiments.md`, and `manabot/RESEARCH.md` state the two high-level goals of experiments directly—(1) produce knowledge captured in the ledger + report that informs future experiments, and (2) move the current recipe forward by integrating verified positive results into the default rather than leaving wins in follow-up sections—with no mandatory follow-up Task gates.

## Done when

Derived from `.lf/wave/infra/GOAL.md` and the brief, as amended by the concept review (choices marked for review below):

1. Root `AGENTS.md` ≤ 18,000 B and each scoped `AGENTS.md` ≤ 23,000 B, below the measured single-file truncation limit. Split a scoped guide by directory when it nears its limit. Every `AGENTS.md` has an intact sibling `CLAUDE.md -> AGENTS.md` symlink. A one-off comparison shows every non-blank line of the base root `AGENTS.md` (commit 7b115505f) in exactly one new guide, allowing relative link target fixes.
2. Root opens with the routing table as instructions; the test asserts it names every scoped guide and each named guide exists. `card-implement`, `engine-implement`, `experiment-*` and `academy-implement` each name their guide in one line.
3. Editing any `AGENTS.md`, `CLAUDE.md`, `experiments/ledger.tsv`, or `manabot/RESEARCH.md` selects only `python_unit` in CI and routes in `scripts/verify_plan.py` to `tests/infra/test_context_docs.py`. The guides, aliases and ledger are excluded from staged release archives in `scripts/release/prepare.py`.
4. `experiments/ledger.tsv` passes schema and report-path validation, holds tested levers from the old index plus levers from reports since 2026-11-14 (including CUDA Graphs `reduce-overhead`, persistent `rayon-core` pool, double-buffered overlap, `exp-10` value gate, `torch.compile`, `exact-quota`, `bf16-8x20`), and `## Index` with its sub-tables is deleted from `experiments/README.md`.
5. `.lf/skills/experiment-{design,report,review,measure}.md`, `.lf/skills/reflect.md`, `docs/experiments.md`, and `experiments/README.md` state the two experiment goals and the ledger; `scripts/check_loopflow_workflows.py` passes.
6. `manabot/RESEARCH.md` links (not copies) the standing recipe and retains `#what-we-know`, `#earlier-the-search-era`, `#durable-progress`, `#how-we-measure`, `#skill-rating-contract`.

## Review targets

The post-pass-4 concept review (`scratch/concept-review.html`, 2026-12-03) found all five pass-4 targets met: 1,134/1,134 base lines once at HEAD (five link-target edits), 18,000 B / 23,000 B limits enforced and documented, 83 ledger rows with no measurement or milestone promoted, `<sha>:path` gone, `manabot/RESEARCH.md` routed. Its one Fix-here finding (a promoted lever with a measured cost must say what it bought) is applied in the realign step: `etude-execution` and `eval-etude-workers` effect cells now lead with the adoption reason from their reports (durable resume under `etude train`; every evaluation in Etude's worker pool, per `docs/evaluation.md#etude-evaluation`), and `docs/experiments.md` states the rule (commit `b9adc80cc`; `verify_plan.py --base HEAD~1 run` passed 4 tests in 0.11 s). No open targets remain; the next step is release.

## Design decisions

### 1. Harness discovery (measured / documented)
- **Antigravity**: root `AGENTS.md` (81,698 B) was injected with `<truncated 57728 bytes>` — ~24,000 B single-file limit. Reads ancestors of the start directory.
- **Codex**: reads `AGENTS.md` from the repo root down to its start directory, combined cap 32,768 B; never on file touch (from its docs; not run here).
- **Claude Code**: root `CLAUDE.md`, plus subdirectory `CLAUDE.md` loaded lazily on file touch.
- **Use served**: Loopflow Tasks start every agent at the repository root with a Graph skill. So the root is the only auto-loaded guide for Codex/Antigravity, and the routing instruction plus the skill's one-line pointer are what deliver scoped rules.
- **Decision (for review; concept-review finding 1, question 1a)**: drop the ancestor-chain budget and move text verbatim. *Passed over*: keeping the 32,768 B chain cap as insurance — it alone forced a 40–50% rewrite of the engine and card rules (the densest in the file) and makes the open PRs that edit root hard to rebase. Known gap kept as a note: Codex started inside `managym/cards/` gets root + engine + cards ≈ 47 KB and loses the cards tail; nobody starts sessions there.

### 2. Scoped guide ownership (a rule lives in the deepest directory holding the code it constrains)

Line numbers refer to base `AGENTS.md` at 7b115505f.

| Guide | Owns |
| --- | --- |
| `AGENTS.md` (root, ~13.2 KB today unedited + routing table) | Commit rule (L1), routing table, Naming/package boundaries/published API (L3–90), Style & Loopflow (L137–156), `## Commands` (L526–569, Rust rebuild details may move to `managym/` leaving a pointer — `AGENTS.md#commands` is linked from `docs/development.md`, `managym/README.md`, `managym/cards/tests/cards/README.md`), Forced decisions (L630–639), host safety / no-load / test caps (L640–685) |
| `managym/AGENTS.md` (20,118 B verbatim; no compression) | Rust build/PyO3 `setattr` (L144–145, L547–566), nextest/Engine Budget/`size_of` (L719–752), Decision ownership & grouped decisions & snapshots & schema (L570–629), objects/zones/layers (L911–988), native observation/v11/facts/naming/capacity errors (L427–525, L686–702) |
| `managym/cards/AGENTS.md` (13.9 KB) | Card definitions, tokens, Scryfall, subtypes, keywords, learning tokens/observability, support/admission, `Effect`/`TriggerCondition` DSL, abilities, card fixtures (L764–910, L990–1050) |
| `manabot/AGENTS.md` | Python structure & docs, backends, `Prepared`/`ObservationBatch`, row limits/prefetch, jagged CUDA attention (L244–317), Functions and objects (L318–381), typing (L382–401), checkpoint contracts/readings (L402–426, L454–475), arena/artifact testing commands (L713–718) |
| `manabot/training/AGENTS.md` (new per finding 2) | Explicit saved configs & run records (from L157–243), Decision-memory rows & `_VECTOR_READS` (L1051–1070, 1.2 KB), Etude training records (L1071–1106, 2.0 KB) |
| `manabot/eval/AGENTS.md` (new per finding 2) | Etude card evaluation: workers, `PolicyCache`, card tables (L1107–1202, 6.4 KB), Offline inference reports (L1203–1209), launched source / `etude continue` (L1211–1225) where it concerns eval workers |
| `academy/AGENTS.md` | Academy's shared decision surface (L91–136), Vite/Playwright rules (L753–763) |
| `managym/academy/AGENTS.md` | 4-line pointer to `academy/AGENTS.md` |
| `experiments/AGENTS.md` | Two experiment goals, ledger use, local smoke, `tla_frontier`/`validate_training_model`, eval precision, per-seed curves, exploratory vs finding / USD25 cap (rest of L157–243), frozen experiment tests & `experiments/data/` publish (L703–712), how Etude discovers and seats an experiment file |

*Passed over*: folding training/eval rules into `manabot/AGENTS.md` (~28 KB); leaving them in `experiments/AGENTS.md`, where an agent editing `manabot/eval/card_query.py` never gets routed.

The README explains how a part works; the guide holds constraints an agent would otherwise break — say that once in root.

### 3. CI selection, verify-plan, release (checked)
- `.github/ci/select-tests.sh`: select `python_unit` for guides, aliases, `experiments/ledger.tsv` and `manabot/RESEARCH.md` before package globs. Cover in `tests/infra/test_ci_selection.py`.
- `scripts/verify_plan.py`: route the same paths to `tests/infra/test_context_docs.py`. Cover in `tests/infra/test_verify_plan.py`.
- `scripts/release/prepare.py`: skip `AGENTS.md`/`CLAUDE.md`; assert absence in `tests/infra/test_release.py`.

### 4. Anchors and open-PR overlap
- Keep `AGENTS.md#commands` and the five `manabot/RESEARCH.md` anchors; the test asserts they exist.
- Update `.lf/skills/academy-implement.md:6` and `docs/development.md:270` pointers.
- Open PRs #727, #723, #722, #715, #712, #711, #672, #536 edit root `AGENTS.md`; verbatim moves keep their paragraphs recognisable for rebasing. Open PRs touch `.lf/skills/card-review.md` (#725), `default.md` (#715), `ml-*` (#711), `qa.md` (#536): leave those files alone, so `card-review` gets no pointer in this Task.

### 5. Experiment ledger (for review; concept-review finding 3, questions 2a/3a)
- Steer (brief owner): no mandatory follow-up Task gates. State two goals directly: (1) produce knowledge, captured in the ledger + report, that informs future experiments; (2) move the current recipe forward — completing an experiment with a verified win means integrating it into the default.
- `experiments/ledger.tsv`, append-at-bottom, columns: `date`, `id`, `area`, `verdict`, `lever`, `effect`, `report`.
  - A row is a **lever with its current standing**; when a later experiment changes it, edit the row and move `report` (git keeps history). Multi-arm reports give one row per lever.
  - `area`: `perf`, `training`, `arch`, `eval`, `belief`, `engine`.
  - `verdict`: `promoted`, `kept` (switch), `rejected`, `inconclusive`, `deferred` (measured win not yet in default) — the vocabulary `docs/experiments.md` already teaches. No `exploratory`/`unrun`: exploratory is a run class, and an unrun protocol taught nothing.
  - A `rejected`/`inconclusive` effect names its regime (width, precision, hardware, stage); cost folds into `effect` where it matters. The test requires non-empty cells; the skills state the regime rule.
  - `report`: `experiments/reports/...` path or open `PR #<n>`. The PR landing the report replaces its PR references with the path.
  - *Passed over*: a `commit` column (brief listed it; reports already name commits/run IDs, and hand-copied SHAs are the column most likely wrong); a `followup_task` column (dropped per steer); keeping `experiments/README.md#index` beside the ledger (two records of one idea). Seed from the already-reviewed index rows plus reports since 2026-11-14 rather than re-deriving all 121 reports.
- Say "experiment ledger" vs "recipe promotion history" (`manabot/recipes/tla_trophy.md` keeps its rejected-screens column).

## Exclusions

- No edits to frozen evidence (`experiments/reports/`, `protocols/`, `regimes/`, `data.manifest.json`), to `.lf/skills/{card-review,default,qa,ml-implement,ml-review}.md`, or to runtime Python/Rust.
- No mandatory follow-up Task gates.
- What goes: relocated sections leave root (no duplicates); `experiments/README.md#index`; RESEARCH.md's Allies/Lessons `batched_baseline.py` "now" prose and any copied recipe settings.

## Passes

### Pre-implementation docs (written in `write-docs`)
- [docs/experiments.md](../docs/experiments.md): states the two experiment goals, adds `## Experiment ledger` with schema/query example, and distinguishes "experiment ledger" (`experiments/ledger.tsv`) from "recipe promotion history" (`manabot/recipes/tla_trophy.md`).
- [experiments/README.md](../experiments/README.md): states the two experiment goals, adds `## Experiment ledger`, and deletes `## Index` (Pass 2 reads the pre-deletion index from base commit `7b115505fe:experiments/README.md`).
- [docs/development.md](../docs/development.md): documents directory-scoped `AGENTS.md` guides and `CLAUDE.md` symlinks, updates the arena-suite pointer to `manabot/AGENTS.md`, documents `tests/infra/test_context_docs.py` / `verify_plan.py` / release exclusion, and updates the CI selection table.

### Pass 1 — Complete

`cfa0a0c43` moved all 1,134 nonblank source lines verbatim, `b7da0ae8b` fixed relocated links and brought the engine guide to 17,863 B, and `a47990471` wired the guides into skills, verification and release staging. Root is 12,517 B. `uv run --no-sync python scripts/verify_plan.py run --base 4baad2c24f6329bee48fe024bea7891b2075f579` passed 287 tests in 92.108 s with no extension build. Workflow validation compiled all seven repository graphs. Live harness discovery and full CI are deferred.

### Pass 2 — Complete

`3999fb2bd` seeded 97 levers in `experiments/ledger.tsv`, checked the schema and live report paths, and wired the experiment and performance workflows into the ledger. `uv run --no-sync python scripts/verify_plan.py run --base 107acc709ca1f6d2cee788718fa08b19adb22b33` passed four tests in 0.506 s without an extension build. Workflow validation compiled seven graphs in 0.83 s using the running Graph's cached `lf` build `9e35958c5` from `~/.lf/bin/`; the older app CLI cannot resolve the current graph definitions.

### Pass 3 — Complete

`22447acfb` refreshed `manabot/RESEARCH.md` around the TLA and FDN program,
linked the standing recipe, and used dated receipts for the cost baselines.
The link check resolved 24 ledger IDs, 20 local links and all five incoming
anchors. The original pass-scoped verifier
(`uv run --no-sync python scripts/verify_plan.py run --base 44462faa87c8a772d5a90a1cd7b861391db5679f`)
classified both changed Markdown files as docs-only.

Across the four infrastructure test files below, 280 tests passed in the
201.82 s run and eight fixtures needed Maturin beside the test interpreter.
Those eight passed in 23.76 s after installing locked Maturin 1.14.1 beside
CPython 3.13 in a temporary uv environment. The workflow validator compiled
seven graphs in 2.58 s with cached Loopflow 0.16.0 build `03907e431`. The removed
experiment index has no incoming links. Full CI and live harness discovery
remain deferred.

### Pass 4 — Complete

`5a9f29de9` restored all 1,134 base guide lines at their original multiplicities after normalizing five relative link fixes, set the limits to 18,000 B for root (12,517 B) and 23,000 B for scoped guides (largest 20,116 B), reduced the ledger to 83 tested levers, and wired research edits to their anchor check.

The pass-scoped verifier with `--base ea30873e961a67a168121b2cda8c8def5462804c`
passed 245 tests in 136.628 s without an extension build. Release staging tests
added 43 passes in 2.23 s. The workflow validator compiled all seven graphs in
0.86 s. The targeted guard checks rejected both guide limits plus one byte,
invalid and missing report paths, and a renamed research heading. The research
page's 23 ledger IDs and 20 local links resolved. Review order is in
`scratch/tour.yaml`. Full CI and live harness discovery remain deferred.

### Realign after pass 4

Applied concept-review finding 1 (questions 2a) to `experiments/ledger.tsv` rows 40 and 57 and the effect rule in `docs/experiments.md`. Accepted question 1a: Claude Code holds a scoped guide twice once it follows the routing line (~5,000 tokens for the engine guide); the root keeps one harness-neutral instruction.

## Acceptance check and demo

The compress pass (`47221fa57`) verified the guide routes, aliases, size limits,
linked headings and ledger with five passing context tests. All 18 edited
Markdown link occurrences resolved, including the five direct rebuild links.

```bash
uv run --no-default-groups --group play-runtime --extra dev pytest \
  tests/infra/test_context_docs.py tests/infra/test_ci_selection.py \
  tests/infra/test_verify_plan.py tests/infra/test_release.py -q
uv run --no-project --with pydantic python scripts/check_loopflow_workflows.py
wc -c AGENTS.md */AGENTS.md */*/AGENTS.md
rg -n "\t(rejected|deferred)\t" experiments/ledger.tsv | head -n 15
```

## Deferred findings

- Review note A (Drop): `exp-03-distillation` and `teacher0-joint-value` stay `deferred`; their effect cells name the July task (question 3 → 3a).
- Review note B (Drop): the two goals restated in ten files stays, per the brief's direction to state them directly.
- Review note C (Drop): three skills writing the ledger follows the Graphs.
- Review note E: root-start QA verified routing in Codex and Claude Code. Antigravity discovery remains unchecked because no CLI was available (question 5).

- Post-pass-4 note B (publish check, not blocking): five ledger rows cite open PRs #691, #692 and #693. At publish, if any has merged, swap its `PR #n` for the report path; the test checks only reference shape.
- Post-pass-4 note A (Drop, question 1a): double-loading of guides under Claude Code is accepted.
- Post-pass-4 note C (Drop): promoted rows from retired worlds keep their old-task wording.
- Post-pass-4 note E (Drop): "set ledger" in card skills and "experiment ledger" do not collide.
- Concept-review note 5 (Drop): `managym/academy/AGENTS.md` pointer and one test file holding both guide budgets and ledger schema are fine at this size.
- Codex started inside `managym/cards/` exceeds its 32 KB combined cap (Drop: not the served use; revisit only if such sessions become common — open question 4).

## MTG-703 card performance · 2026-12-04

**Route to `optimize`.** Doubling the number of lands chosen from 8 to 16 multiplied retired instructions by 2.41 for Through the Forest Gate and 3.47 for Settle the Wreckage. Limit `engine-measure` to the sequence of `land-1` through `land-N` on those two boards, including the final pick that puts the lands onto the battlefield. The individual exile and land-entry steps grew approximately linearly. The aggregate result includes the cost of presenting each successive legal choice. Whether any of that cost is avoidable remains open. Shared costs confirmed on pre-existing workloads belong to `engine-performance`.

### Curated benchmarks

Apple M4 Max, 128 GiB, rustc 1.98.1. Base `9b7f9d32d` is the merge base with `origin/main`. Candidate engine `1f2ffdee7`. Both used the workspace default members and identical benchmark sources, built with `cargo build --locked --release --manifest-path managym/Cargo.toml --example bench_steps --example bench_search`. Each executable ran once under `/usr/bin/time -l` on the same host.

| Benchmark | Base retired instructions | Candidate retired instructions | Change | Matching behavior digest |
|---|---:|---:|---:|---|
| `bench_steps`, 512 games | 36,919,219,807 | 36,493,289,257 | −1.15% | `14376018159429316568` over 117,146 decisions, zero capped games |
| `bench_search`, 40 decisions per seed | 655,990,918,882 | 650,524,111,730 | −0.83% | Seeds 1, 2, 3 respectively: `10922039126271956452`, `8584956419611041454`, `2451713630975542384` |

Search also matched all three full BLAKE3 score digests, every action count, 8,640 / 7,360 / 6,784 simulations and zero cap hits. The one-game and one-search-decision probes peaked below 34 MiB RSS. Both full benchmarks peaked below 35 MiB. The constructed run peaked at 41 MiB; the local runs were budgeted below 1 GiB.

### New-card boards

Each cell gives retired instructions in thousands, rounded to the nearest thousand. A local measurement build read macOS `proc_pid_rusage` (`ri_instructions`) immediately around each measured operation. Step cells are the median of the harness's three samples. Land totals sum those medians over every pick. The pile row sums the fork-and-determinize batches for all five splits of the same four cards, including both empty-pile cases.

| Board and measured operation | Size 4 | Size 8 | Size 16 | Card boundary |
|---|---:|---:|---:|---:|
| Forest Gate, all land picks plus entry, two landfall observers | 2,322 | 5,505 | 13,287 | 17,572 at 20 |
| Last Light, open library search with N distinct Dragons | 476 | 482 | 492 | Six hand Dragons offered after declining the library |
| Getaway Barrel, reveal, random creature and random bottom | 189 | 207 | — | 229 at 13 |
| Part in Friendship, reveal to depth N and random bottom in a 50-card library | 246 | 271 | 315 | 478 at 50 |
| Riddles in the Dark, N opponent worlds per split | 2,632 | 5,215 | 10,404 | Four cards, five splits |
| Settle the Wreckage, exile N attacking creatures including tokens | 483 | 768 | 1,342 | |
| Settle the Wreckage, all N basic-land picks plus tapped entry, two landfall observers | 1,916 | 6,046 | 20,996 | |
| Orcrist, choose Advisor and create N Treasures beside Fateful Discovery and Ravenhill Flock | 245 | 406 | 749 | |

The committed harness reproduces the land-selection growth with allocation calls. Sum `allocations` over the `land-*` rows. Forest Gate used 1,414 / 3,179 / 7,192 calls and Settle used 1,102 / 2,471 / 5,686 at 4 / 8 / 16. The final land pick examined 10 / 18 / 34 trigger sources on each board.

```sh
cargo run --release --features benchmark --example bench_states --manifest-path managym/Cargo.toml -- \
  forest-gate last-light getaway-barrel part-in-friendship riddles-piles settle-wreckage orcrist-treasures \
  --layers step:resolve,step:choice --allocations
```

The default-size step digest was `1e7555ef41165e625e7a3297be6f9c034db259415dd716bb98e5c6a1653e2fec`. Running Forest Gate alone at 20 gave `d0ef00fbc4c89ed3b243227d53288ba3252686ac62038fcb9b7933c1e139708f`. Friendship alone at 50 gave `864e7727b4c242178ea6b3233fa1562f13eec19564c98c3821ae356d67fccdba`. The instruction and allocation runs agreed on all three digests. All seven recipes also completed every default layer, including vector stepping and search, with digest `d44727a3f3b68ba6ff5771e69c3a7e58bb300ef1307165cf66fd6111963f7036`.

## MTG-703 engine profile · 2026-12-04

Two bounded improvements are worth testing. Forest Gate repeatedly rebuilds one viewer’s library visibility within an observation. Settle repeatedly encodes the same departed creatures across successive observations. At 16 lands the final pick, including all land entries and landfall observers, accounted for 1.03M of Forest Gate’s 13.29M instructions and 1.00M of Settle’s 21.00M.

### Release comparison

The engine and both curated examples are identical to the versions measured above at `1f2ffdee7`. The wall and user CPU times come from the same `/usr/bin/time -l` runs against branch base `9b7f9d32d`.

| Uninstrumented release | Base wall | Candidate wall | Base user CPU | Candidate user CPU | Retired instructions, candidate vs. base |
|---|---:|---:|---:|---:|---:|
| `bench_steps` | 5.80 s | 9.78 s | 2.67 s | 2.60 s | −1.15% |
| `bench_search` | 63.53 s | 91.33 s | 42.82 s | 42.23 s | −0.83% |

Contention limits the wall-time comparison. All behavior digests match, including the three full search score digests. The comparison supports a finding about instructions on this Mac. CI measures wall time against its own reference on one runner.

### Land-pick attribution

At `0fc333af0`, each board ran once under macOS `sample` at 1 ms with the harness’s ordinary three samples, sizes 4, 8 and 16, and layer `step:choice`. Of stacks rooted at the measured `bench_states::run → Env::step`, 3/3 on Forest Gate reached `project_decision → Projection::object_ids → visible_reference → VisibleObjects::library`. On Settle, 5/6 reached `project_frame → Projection::lki`. The other sample was in observation construction. Setup, fork and digest stacks were excluded. These small counts locate the paths. Scoped counters below establish how often they execute.

A temporary release build counted calls only inside each measured operation and read `proc_pid_rusage().ri_instructions` around the sampled regions. Rows below sum the median of three runs of each land pick, including the final pick. The region readings include probe overhead and nested reads. The preceding card-performance table supplies the comparable whole-step totals.

| Work over the complete sequence | 4 lands | 8 lands | 16 lands |
|---|---:|---:|---:|
| Forest Gate, calls to `VisibleObjects::library` | 80 | 198 | 482 |
| Forest Gate, instructions inside those calls | 1.83M | 4.60M | 11.57M |
| Settle, encodings of `"last known characteristics"` | 12 | 56 | 240 |
| Settle, instructions inside those encodings | 0.63M | 2.94M | 12.60M |

Forest Gate’s inspected pool stays at twenty. Its projection alone requests twenty library references after each nonfinal pick. The existing Genesis Wave control also rebuilt visible lists 37 times on its first size-16 pick. Settle pays for exactly N × (N − 1) characteristic encodings. The Fumigate/Panda control recorded zero such encodings on its size-16 resolution and next choice. The two HOB boards reproduced the original allocation counts at every size. Timing, allocation and scoped-counter runs produced the same digest for this command.

```sh
cargo run --locked --release --features benchmark --example bench_states \
  --manifest-path managym/Cargo.toml -- forest-gate settle-wreckage --layers step:choice
# 630a79cb5ecb761515890cf47c10894f97bf85e58b1ba385e8a9da26be77f462
```

### Forest Gate measurements

Pass base `115679bde`, same M4 Max and release configuration as the profile. Each row sums all land picks through simultaneous entry. Instructions are the sum of per-pick medians from three samples. Allocation calls were counted separately.

| Lands | Instructions before | Instructions after | Allocation calls before | Allocation calls after |
|---:|---:|---:|---:|---:|
| 4 | 2,319,515 | 1,134,064 | 1,414 | 977 |
| 8 | 5,505,386 | 2,477,603 | 3,179 | 2,060 |
| 16 | 13,298,317 | 5,456,736 | 7,192 | 4,373 |
| 20 | 17,577,876 | 7,045,078 | 9,450 | 5,593 |

A temporary probe counted one visible-list build for the single referenced owner in each of 276 inspected-pool projections. Across the four sizes, both seats’ serialized continuation frames (including ordered reference slots and tokens) and complete action-space traces matched byte for byte at all 52 checkpoints. Canonical observation JSON including history also matched at every pick. Genesis Wave’s size-16 choice fell from 594,295 to 309,787 instructions with the same state/action digest.

The Forest Gate + Settle choice digest, the 20-land boundary digest and both seven-board digests (steps and all layers) matched the recorded profile. The uninstrumented curated runs took 2.85 s for steps and 42.90 s for search, with matching behavior digests, decision counts and zero caps. Against the recorded pre-slice engine, steps retired 36,496,210,275 instructions (+0.008%) and search retired 651,135,808,772 (+0.094%). The measured improvement is in the selection workload.

The pass verifier (`uv run --no-sync python scripts/verify_plan.py run --base 115679bde`) passed in 284.476 s with 2,619 Rust and 285 Python tests. These included Forest Gate, Riddles, Genesis Wave and the layer invalidation check. Four additional inspection, determinization and payment tests passed in 48.10 s including compilation. All five debug `bench_states` self-tests passed in 42.23 s including compilation. CI retains the full integration and Engine Budget gates.

### Slice 7 — Built in `c701a341e`. One visible library per owner and viewer projection reduced Forest Gate’s 16-pick sequence from 13.30M to 5.46M retired instructions.

### Slice 8 — Built in `89f6e2f09`. Settle’s 16 departed attackers each encode their characteristic tuple once while the search stays open.

Pass base `9af5b1210`, M4 Max. A release probe counted retired instructions from a fork taken before resolution, through exile, accepting the search, every land pick and simultaneous tapped entry with both landfall observers. The land-pick columns start immediately after accepting the search. Each cell is one uninterrupted sequence. The 4-land row ran first in each process and includes first-use setup.

| Lands | All picks before | All picks after | Cold fork through entry before | Cold fork through entry after |
|---:|---:|---:|---:|---:|
| 4 | 2,365,197 | 1,592,984 | 5,114,691 | 4,269,172 |
| 8 | 5,982,051 | 3,487,412 | 7,542,639 | 4,708,400 |
| 16 | 20,665,807 | 9,965,347 | 23,346,337 | 11,966,003 |

A separate release probe logged one characteristic encoding per exact departure, 16 total, including the first projection. The earlier profile counted 240 over the 16 land picks alone. The frame owns the encoded tuple until its departures are replaced or released. A fork checks the current last-known record before reusing it. Each projection still writes its own viewer references, turn-dependent facts, copy information and text.

Across sizes 4, 8 and 16, both seats’ continuation frames and canonical observations plus the legal actions matched the base byte for byte at all 40 checkpoints in debug and release. These included each pick, the completed resolution, a mid-search snapshot restore, determinization and early decline. The directed fork test also compares fresh and cached projections after changing counters on a departed token with a copy exception.

The Settle choice digest was `3ec1c60c4343e5d4dbb26b6182e50c167b867f6f785bda1dd3da47082e70ad0c`. The Forest Gate + Settle choice digest and both seven-board digests (resolution/choice and all layers) matched the recorded profile. Settle’s 4/8/16 land picks used 1,094 / 2,409 / 5,372 allocation calls in the checkpoint harness.

The pass verifier against `9af5b1210` passed in 230.186 s with 2,620 Rust tests and 285 Python tests, including the Settle card and observation contracts. Seven directed last-known information, layer and payment tests passed in 46.62 s including compilation. All five debug `bench_states` self-tests passed in 41.51 s including compilation.

The uninstrumented release examples replayed 117,146 decisions across 512 games and 40 search replies for each of three seeds. Action counts, simulation counts, all behavior and full search score digests, and zero cap hits matched the pass base. The measured instruction savings are specific to the Settle workload. CI retains the same-runner wall-time Engine Budget and full integration suites.

| Curated release | Base instructions | Candidate instructions | Change | Base wall | Candidate wall |
|---|---:|---:|---:|---:|---:|
| `bench_steps` | 36,487,982,109 | 36,496,893,482 | +0.024% | 2.92 s | 3.24 s |
| `bench_search` | 651,042,922,909 | 650,869,074,079 | -0.027% | 42.38 s | 58.25 s |

## MTG-703 engine performance review

**Advance.** Both changes met the targets from `115679bde`. At 16 lands, Forest Gate retired 59% fewer instructions across all picks and entry. Settle retired 52% fewer across its picks and 49% fewer from a cold fork before exile through tapped entry. Forest Gate built one visible library per referenced owner per projection. Settle encoded each of 16 departed creatures once, including the first projection. Holding the choices and observations fixed, neither repeated computation remains a target on these boards.

### Branch base and final engine

One sequential pair per benchmark on the M4 Max with rustc 1.98.1, using `cargo build --locked --release` and the default features. Base `9b7f9d32d` and candidate `6c80e014c` have identical curated examples, matchup sources and lockfile. The candidate engine tree matches `89f6e2f09`.

| Benchmark | Base retired instructions | Candidate retired instructions | Change | Wall seconds, base → candidate | User CPU seconds, base → candidate |
|---|---:|---:|---:|---:|---:|
| `bench_steps` | 36,921,238,708 | 36,509,641,052 | -1.11% | 3.72 → 4.17 | 2.79 → 2.80 |
| `bench_search` | 655,952,325,128 | 650,794,315,245 | -0.79% | 43.45 → 41.75 | 41.91 → 40.18 |

The 512 games matched the base step digest `14376018159429316568` and all 117,146 decisions. Each of the three 40-decision searches matched its full BLAKE3 score digest, action counts and simulation count (8,640 / 7,360 / 6,784). Both builds had zero cap hits. Both curated workloads retired fewer instructions than the branch base. The wall times varied on this shared host. CI retains its same-runner wall-time gate and full integration suites.

### Remaining growth

Doubling accepted lands from 8 to 16 still cost 2.20× the instructions for Forest Gate's picks and 2.86× for Settle's picks (2.54× from Settle's cold fork through entry). The chooser's successive observations on Forest Gate contained 44 → 152 legal actions in total. Settle's successive continuation frames contained 4,998 → 18,958 execution tokens in total. Each new choice still presents the relevant alternatives and the facts for every retained departure. These counts explain why a linear total across all picks would be an inappropriate acceptance test.

A fresh 1 ms CPU sample on the default 4/8/16 choice boards captured two measured `Env::step` stacks for Forest Gate and eight for Settle. One Forest Gate stack reached field-name hashing during reference projection, the other reached trigger collection on entry. Two Settle stacks reached field-name hashing from `Projection::lki`, and one reached variant hashing while serializing an event. These small samples locate work without estimating its share. Shared field-name hashing already runs through `Projection::field_tokens` and `TokenWriter` at the branch base. Record it for **engine-performance** in `managym/src/agent/effect_execution.rs` and `managym/src/cards/tokens.rs`. The profile identified no further card-specific duplication.

The review reproduced the combined choice digest `630a79cb5ecb761515890cf47c10894f97bf85e58b1ba385e8a9da26be77f462`. The seven-board resolution and choice digest also matched the original run. The fresh-versus-cached fork test and all five debug benchmark self-tests passed again. The preceding passes compared both seats' frames, observations and legal actions at 52 Forest Gate and 40 Settle checkpoints, including restore, determinization and decline on Settle. The seven-board step and all-layer digests stayed fixed through both changes.

## Compress handoff

Verified code commit `bde1396a65e83b12dbfd9c329dcce900099f361c`. Ordinary selections share one constructor, and HOB, TLA and FRA share the typecycling activation. Last Light declares both search branches directly. Continuations resolve object, target and payment references through the same viewer. Reveal-until copies only the revealed prefix. Moving a single exposed top card to the bottom returns its renewed appearance and preserves its known position.

| Check | Result |
| --- | --- |
| Card and engine Cargo checks | Both passed |
| Card conformance | 3 passed |
| Scryfall catalog and set tables | 11 passed |
| Native state edits | 23 passed |
| Other directed Rust checks | 81 passed, including all 56 HOB tests, Wood Elves, Settle, Tarmogoyf, typecycling, random-bottom placement and forked projections |
| Semantic text labels and observed fields | 14 passed |
| Model input scales | 14 passed |

The five required handoff checks used the verified tree. Both Python checks used its atomically installed CPython 3.13 dev extension. The complete card-definition JSON and catalog token data matched the installed pre-pass extension byte for byte by SHA-256 (`81203770a226e35cdb3e8cc300dfacfa14e99237102f4d3a319c69ef3429b3b1` and `f362639b17e8a3d56e31105a6faac17cf6b51ae61450883e377fa833f3ad8555`). The performance measurements above apply to the earlier measured revisions.
