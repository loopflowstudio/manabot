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

1. Root `AGENTS.md` ≤ 18,000 B (hard: the only file a harness truncates); each scoped `AGENTS.md` ≤ 23,000 B (the measured harness cut; nearing it means split by directory, never squeeze). No ancestor-chain sum. Every `AGENTS.md` has an intact sibling `CLAUDE.md -> AGENTS.md` symlink. A one-off comparison shows every non-blank line of the base root `AGENTS.md` (commit 7b115505f) in exactly one new guide; and the guides stay verbatim at HEAD.
2. Root opens with the routing table as instructions; the test asserts it names every scoped guide and each named guide exists. `card-implement`, `engine-implement`, `experiment-*` and `academy-implement` each name their guide in one line.
3. Editing any `AGENTS.md`, `CLAUDE.md`, or `experiments/ledger.tsv` selects only `python_unit` in CI, routes in `scripts/verify_plan.py` to `tests/infra/test_context_docs.py`, and is excluded from staged release archives in `scripts/release/prepare.py`.
4. `experiments/ledger.tsv` passes schema and report-path validation, holds the converted `experiments/README.md#index` rows plus levers from reports since 2026-11-14 (including CUDA Graphs `reduce-overhead`, persistent `rayon-core` pool, double-buffered overlap, `exp-10` value gate, `torch.compile`, `exact-quota`, `bf16-8x20`), and `## Index` with its sub-tables is deleted from `experiments/README.md`.
5. `.lf/skills/experiment-{design,report,review,measure}.md`, `.lf/skills/reflect.md`, `docs/experiments.md`, and `experiments/README.md` state the two experiment goals and the ledger; `scripts/check_loopflow_workflows.py` passes.
6. `manabot/RESEARCH.md` links (not copies) the standing recipe and retains `#what-we-know`, `#earlier-the-search-era`, `#durable-progress`, `#how-we-measure`, `#skill-rating-contract`.

## Review targets

Pass 1–3 targets all held in the 2026-12-03 concept review (`scratch/concept-review.html`). Pass 4 must make true:

1. `managym/AGENTS.md` holds the base engine text verbatim (only `b7da0ae8b`'s link fixes kept); the comparison script reports 1,134 of 1,134 base nonblank lines present exactly once at HEAD, apart from link-target edits.
2. `tests/infra/test_context_docs.py` fails a root `AGENTS.md` over 18,000 B and a scoped guide over 23,000 B; `.lf/skills/reflect.md` and `docs/development.md` state those two numbers and say a scoped guide near its limit splits by directory.
3. No `promoted` ledger row is a measurement or milestone (the ~12 the review named: e.g. decisions-per-game, rules stages, `w2-179-content-pack`, `w2-215-semantic-projection`, `w2-223-typed-ir`, `structured-policy-decoder`, `w2-208-shared-content-pack`, `int-4-visit-teacher-smoke`, `tla-trophy-corpus`, `tla-colab-packed-training`); `docs/experiments.md` states the row test "could someone propose doing the opposite?"; `platform` folds into `engine`/`perf` if ≤3 rows remain.
4. The `<sha>:path` report form is gone from the test regex and `docs/experiments.md`; `experiment-report` says the PR that lands a report replaces `PR #n` with its path.
5. Editing `manabot/RESEARCH.md` selects `python_unit` in `select-tests.sh` and routes to `tests/infra/test_context_docs.py` in `verify_plan.py` (with `test_ci_selection.py`/`test_verify_plan.py` cases); `docs/development.md`'s CI table moves it off the no-op row.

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
- `.github/ci/select-tests.sh`: add `AGENTS.md|CLAUDE.md|*/AGENTS.md|*/CLAUDE.md|experiments/ledger.tsv) select_jobs python_unit ;;` before package globs; add `manabot/RESEARCH.md` to the docs no-op case; cover in `tests/infra/test_ci_selection.py`. (Today scoped guides would fall through to `all`, `academy_integration`, or `integration`.)
- `scripts/verify_plan.py`: route `AGENTS.md`/`CLAUDE.md`/`experiments/ledger.tsv` to `("tests/infra/test_context_docs.py",)`; update `tests/infra/test_verify_plan.py:136`.
- `scripts/release/prepare.py`: skip `AGENTS.md`/`CLAUDE.md`; assert absence in `tests/infra/test_release.py`.

### 4. Anchors and open-PR overlap
- Keep `AGENTS.md#commands` and the five `manabot/RESEARCH.md` anchors; the test asserts they exist.
- Update `.lf/skills/academy-implement.md:6` and `docs/development.md:270` pointers.
- Open PRs #727, #723, #722, #715, #712, #711, #672, #536 edit root `AGENTS.md`; verbatim moves keep their paragraphs recognisable for rebasing. Open PRs touch `.lf/skills/card-review.md` (#725), `default.md` (#715), `ml-*` (#711), `qa.md` (#536): leave those files alone, so `card-review` gets no pointer in this Task.

### 5. Experiment ledger (for review; concept-review finding 3, questions 2a/3a)
- Steer (brief owner): no mandatory follow-up Task gates. State two goals directly: (1) produce knowledge, captured in the ledger + report, that informs future experiments; (2) move the current recipe forward — completing an experiment with a verified win means integrating it into the default.
- `experiments/ledger.tsv`, append-at-bottom, columns: `date`, `id`, `area`, `verdict`, `lever`, `effect`, `report`.
  - A row is a **lever with its current standing**; when a later experiment changes it, edit the row and move `report` (git keeps history). Multi-arm reports give one row per lever.
  - `area`: `perf`, `training`, `arch`, `eval`, `belief`, `engine`, `platform`.
  - `verdict`: `promoted`, `kept` (switch), `rejected`, `inconclusive`, `deferred` (measured win not yet in default) — the vocabulary `docs/experiments.md` already teaches. No `exploratory`/`unrun`: exploratory is a run class, and an unrun protocol taught nothing.
  - A `rejected`/`inconclusive` effect names its regime (width, precision, hardware, stage); cost folds into `effect` where it matters. The test requires non-empty cells; the skills state the regime rule.
  - `report`: `experiments/reports/...` path, `PR #<n>`, or `<sha>:experiments/reports/...`.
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
- [docs/development.md](../docs/development.md): documents directory-scoped `AGENTS.md` guides and `CLAUDE.md` symlinks, updates the arena-suite pointer to `manabot/AGENTS.md`, documents `tests/infra/test_context_docs.py` / `verify_plan.py` / release exclusion, and updates the CI selection table (`AGENTS.md`/`CLAUDE.md`/`experiments/ledger.tsv` → `Python unit`; `manabot/RESEARCH.md` → docs no-op).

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
seven graphs in 2.58 s with cached Loopflow 0.16.0 build `03907e431`. Root is
12,517 B and the largest guide is 17,863 B. The removed experiment index has
no incoming links. Full CI and live harness discovery remain deferred.

### Pass 4 — Concept-review fixes (next)

Delivers review targets 1–5 above in one commit set; teaches whether verbatim engine text plus the 23,000 B scoped limit leaves room (≈2.9 KB) without another rewrite.
- Restore `managym/AGENTS.md` from `cfa0a0c43` and reapply only the link fixes from `b7da0ae8b` (`git diff cfa0a0c43 b7da0ae8b -- managym/AGENTS.md`). Rerun the line comparison against `7b115505f:AGENTS.md`.
- Split the size constant in `test_context_docs.py` (root 18,000; scoped 23,000); update `reflect.md:9` and `docs/development.md:420`.
- Drop the measurement/milestone rows from `experiments/ledger.tsv`; add the row test to `docs/experiments.md#experiment-ledger`; fold `platform` if it shrinks to ≤3 rows (update area vocabulary in docs and test).
- Remove `<sha>:` branch from the report regex/check and `docs/experiments.md:228`; add the PR-to-path sentence to `.lf/skills/experiment-report.md`.
- Move `manabot/RESEARCH.md` from the docs no-op case (`select-tests.sh:28`) to the `python_unit` guide case; route it in `verify_plan.py`; update both tests and `docs/development.md:603`.
- Check: the four infra test files (`--no-sync`, Maturin fixtures as in Pass 3), `scripts/check_loopflow_workflows.py`, `wc -c` on guides.

## Acceptance check and demo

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
- Review note E (deferred check, not blocking): start Codex and Antigravity at the branch root and ask which guides they received — five minutes before merge; needs a person's harness (question 5).

- Concept-review note 5 (Drop): `managym/academy/AGENTS.md` pointer and one test file holding both guide budgets and ledger schema are fine at this size.
- Codex started inside `managym/cards/` exceeds its 32 KB combined cap (Drop: not the served use; revisit only if such sessions become common — open question 4).
