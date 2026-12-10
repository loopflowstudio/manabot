#!/usr/bin/env bash
# Select independent CI jobs from NUL-delimited changed paths. Unknown inputs
# run everything; docs and unrelated packages do not fan out into browser tests.
# `--all` selects every job; `--only <job>...` selects exactly the named jobs.
# `--by-path` emits one line of selected job IDs per input path, in input order.
set -euo pipefail
jobs=(rust python_unit integration academy_integration protocol_v1 semantic_conformance frontend clean_machine_play engine_budget)
reset_jobs() { local job; for job in "${jobs[@]}"; do printf -v "$job" false; done; }
select_jobs() { local job; for job in "$@"; do printf -v "$job" true; done; }
all() { select_jobs "${jobs[@]}"; }
select_path() {
    case "$1" in
      AGENTS.md|CLAUDE.md|*/AGENTS.md|*/CLAUDE.md|experiments/ledger.tsv|manabot/RESEARCH.md)
        select_jobs python_unit ;;
      .github/ci/*|.github/workflows/ci.yml|pyproject.toml|uv.lock|managym/Cargo.toml|managym/Cargo.lock|managym/*/Cargo.toml|managym/pyproject.toml)
        all ;;
      .github/workflows/manabot-integration.yml) select_jobs python_unit integration ;;
      .github/workflows/academy-integration.yml) select_jobs python_unit academy_integration ;;
      .github/workflows/engine-budget.yml) select_jobs python_unit engine_budget ;;
      .github/workflows/stress-states-nightly.yml|.github/workflows/ability-coverage-nightly.yml|.github/workflows/macos-nightly.yml|.github/workflows/baseline.yml)
        select_jobs python_unit ;;
      managym/examples/bench_footprint.rs|managym/examples/bench_states.rs|managym/examples/bench_states/*)
        select_jobs rust ;;
      managym/examples/bench_*.rs|managym/examples/curated/*) select_jobs rust engine_budget ;;
      managym/perf/stress_states.json|scripts/nightly_report.py|scripts/stress_states.py)
        select_jobs python_unit ;;
      managym/perf/*) select_jobs engine_budget ;;
      scripts/engine_budget.py) select_jobs python_unit engine_budget ;;
      scripts/build_managym_extension.py|scripts/card_tests.py|scripts/verify_plan.py) select_jobs rust python_unit ;;
      .github/workflows/*) ;; # Separate workflows own their own triggers.
      scripts/audit_rules.py|scripts/bench_card_rebuild.py|scripts/external_census.py|scripts/judge_qa_census.py|scripts/rulings_census.py|scripts/cards/*)
        select_jobs python_unit ;;
      .lf/wave/coverage/targets.tsv|.lf/wave/coverage/targets/*.tsv|.lf/wave/coverage/review.jsonl)
        select_jobs python_unit ;;
      managym/cards/tests/cards/check_scryfall.py|managym/tests/fixtures/scryfall_exceptions.json|scripts/refresh_card_fixture.py)
        select_jobs python_unit ;;
      managym/tests/fixtures/scryfall_cards/*.jsonl) select_jobs rust python_unit semantic_conformance ;;
      managym/tests/fixtures/judge_qa.jsonl) select_jobs rust python_unit ;;
      managym/tests/fixtures/judge_qa_index.json) select_jobs rust python_unit ;;
      manabot/README.md) select_jobs integration ;;
      # The CR citation guard reads engine docs as well as engine code.
      managym/*README.md) select_jobs rust ;;
      content/DECKS.md|README.md|WORLDS.md|*/README.md|academy/ui/DESIGN.md) ;;
      managym/academy/packs/*) select_jobs rust integration academy_integration protocol_v1 frontend semantic_conformance clean_machine_play ;;
      managym/academy/fixtures/*|managym/academy/server.py|managym/academy/presentation.py|managym/academy/play_demo.py|managym/academy/curated_pack.py|managym/academy/villain.py|managym/academy/presets.py)
        select_jobs academy_integration protocol_v1 frontend ;;
      managym/academy/card_faces.py) select_jobs python_unit academy_integration protocol_v1 ;;
      managym/academy/*) select_jobs academy_integration protocol_v1 ;;
      managym/cards/src/printings/*) select_jobs rust integration ;;
      managym/tests/fixtures/oracle_rulings/*|managym/tests/fixtures/mechanic_rulings/*) select_jobs rust ;;
      content/*|conformance/*|manabot/managym/*|managym/src/*|managym/state/src/*|managym/cards/src/*|managym/cards/data/*|managym/cards/build.rs|managym/*.py|managym/*.pyi)
        all ;;
      tests/semantic/fixtures/elemental/*) select_jobs academy_integration ;;
      protocol/*) select_jobs rust protocol_v1 frontend semantic_conformance ;;
      managym/cards/tests/fixtures/rust_literals.*) select_jobs rust python_unit ;;
      managym/tests/*|managym/cards/tests/*) select_jobs rust semantic_conformance ;;
      managym/.config/nextest.toml) select_jobs rust ;;
      academy/ui/src/lib/fixtures/*)
        select_jobs rust integration academy_integration protocol_v1 frontend semantic_conformance clean_machine_play ;;
      academy/ui/package.json|academy/ui/package-lock.json|academy/ui/*config.*|academy/ui/scripts/*|academy/ui/static/*)
        select_jobs frontend clean_machine_play ;;
      academy/ui/*) select_jobs frontend ;;
      academy/*) select_jobs academy_integration protocol_v1 ;;
      tests/academy/test_play_launcher.py)
        select_jobs python_unit protocol_v1 clean_machine_play ;;
      tests/academy/test_clean_machine_verifier.py)
        select_jobs python_unit clean_machine_play ;;
      tests/academy/test_qwen_policy.py)
        select_jobs integration ;;
      tests/academy/*) select_jobs academy_integration protocol_v1 ;;
      scripts/play|scripts/play.py|scripts/verify-clean-machine)
        select_jobs python_unit protocol_v1 clean_machine_play ;;
      manabot/sim/table_bots.py|manabot/env/*|manabot/model/world.py|manabot/sim/search/flat_mc.py)
        select_jobs integration academy_integration protocol_v1 frontend ;;
      # The offline closed-set gate and the pool-bytes check both read these.
      tests/fixtures/trophy_pool_cards/*|experiments/data.manifest.json)
        select_jobs python_unit integration ;;
      tests/infra/test_external_consumer.py) select_jobs python_unit integration ;;
      tests/infra/*) select_jobs python_unit ;;
      manabot/infra/*) select_jobs python_unit integration ;;
      tests/model/test_world.py|tests/semantic/test_elemental_world.py|tests/semantic/test_decklist_import.py)
        select_jobs academy_integration ;;
      manabot/*|tests/semantic/*|tests/llm/*|tests/agent/*|tests/model/*|tests/env/*|tests/eval/*|tests/sim/*|tests/training/*|tests/bench/*|tests/belief/*|tests/verify/*|tests/config/*|tests/test_package_boundaries.py|tests/test_public_api_contract.py|tests/public_api.json|scripts/*|experiments/*|ops/*|docs/experiment-metrics.md|docs/benchmarks/*)
        select_jobs integration ;;
      website/*) select_jobs python_unit ;;
      # Its authoring snippets and tag tables are checked against the engine.
      docs/engine.md) select_jobs rust python_unit ;;
      docs/*.md) select_jobs rust ;;
      paper/*|scratch/*|.lf/*|docs/*|*.md|LICENSE|.gitignore|.dockerignore) ;;
      *) all ;;
    esac
}

reset_jobs
seen=false
if [[ "${1:-}" == --all ]]; then
  all
elif [[ "${1:-}" == --only ]]; then
  shift
  for job in "$@"; do
    [[ " ${jobs[*]} " == *" $job "* ]] || { echo "unknown job: $job" >&2; exit 1; }
  done
  select_jobs "$@"
elif [[ "${1:-}" == --by-path ]]; then
  while IFS= read -r -d '' file; do
    reset_jobs
    select_path "$file"
    for job in "${jobs[@]}"; do
      if [[ "${!job}" == true ]]; then printf '%s ' "$job"; fi
    done
    printf '\n'
  done
  exit 0
else
  while IFS= read -r -d '' file; do
    seen=true
    select_path "$file"
  done
  [[ "$seen" == true ]] || all
fi
for job in "${jobs[@]}"; do printf '%s=%s\n' "$job" "${!job}"; done
