set -euo pipefail
cd /workspace/mtg664
. "$HOME/.cargo/env"
export CARGO_BUILD_JOBS=2 DEBIAN_FRONTEND=noninteractive
echo "$(date -u) full curated search CPU profile"
env LD_PRELOAD=/usr/lib/x86_64-linux-gnu/libprofiler.so.0 CPUPROFILE_FREQUENCY=100 CPUPROFILE="$PWD/results/base/curated-search.prof" base/bench_search > results/base/curated-search-profile.jsonl
google-pprof --collapsed --show_addresses base/bench_search results/base/curated-search.prof | gzip -c > results/base/curated-search.stacks.gz
perfbin=$(find /usr/lib/linux-tools -name perf | head -1)
if "$perfbin" stat -e instructions true 2>perf-access.txt; then
    for arm in candidate base; do
        for b in bench_steps bench_search; do
            "$perfbin" stat -e instructions -o results/$arm/$b.instructions $arm/$b > results/$arm/$b-instructions.jsonl
        done
    done
else
    apt-get -qq install -y --no-install-recommends valgrind >/tmp/mtg664-valgrind.log
    for arm in candidate base; do
        echo "$(date -u) guest instructions $arm"
        valgrind --tool=cachegrind --cache-sim=no --branch-sim=no --log-file=results/$arm/steps.cachegrind --cachegrind-out-file=/tmp/mtg664.cg $arm/bench_steps > results/$arm/steps-instructions.jsonl
    done
fi
cargo test --locked --manifest-path managym/Cargo.toml -p managym-engine --lib flow::statics::cache_tests:: -- --test-threads=2 > results/candidate/debug-statics.txt
cargo test --locked --manifest-path managym/Cargo.toml --test rules_tests cr_613_continuous_effects:: -- --test-threads=2 > results/candidate/debug-layers.txt
# Count classification work independently of timing.
python3 - <<'PY'
from pathlib import Path
p=Path("managym/src/benchmark_layers.rs")
s=p.read_text().replace("    pub source_plans: u64,", """    pub source_plans: u64,
    pub live_slots: u64,
    pub generator_slots: u64,
    pub static_candidates: u64,
    pub record_slots_old: u64,
    pub record_hosts: u64,""")
p.write_text(s)
p=Path("managym/src/flow/layers.rs")
s=p.read_text().replace("    build(EvaluatedBoard {","""    #[cfg(feature = "benchmark")]
    crate::benchmark_layers::record(|m| {
        m.live_slots += live.len() as u64;
        m.generator_slots += sources.generators.len() as u64;
        m.static_candidates += sources.statics.len() as u64;
        m.record_hosts += sources.record_hosts.len() as u64;
        if !game.state.effects.is_empty() {
            m.record_slots_old += (live.len() - usize::from(entry.is_some())) as u64;
        }
    });
    build(EvaluatedBoard {""")
p.write_text(s)
PY
cargo run --locked --release --features benchmark --example bench_steps --manifest-path managym/Cargo.toml > results/candidate/source-counts.jsonl
