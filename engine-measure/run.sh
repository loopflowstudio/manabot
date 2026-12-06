#!/bin/sh
set -eu
export PATH="$HOME/.cargo/bin:$PATH" CARGO_BUILD_JOBS=2 RAYON_NUM_THREADS=1
manifest=managym/Cargo.toml
bin=managym/target/release/examples
mkdir -p evidence
timed() {
    label=$1
    shift
    /usr/bin/time -l "$@" > "evidence/$label.jsonl" 2> "evidence/$label.time"
}
profile() {
    label=$1
    seconds=$2
    shift 2
    "$@" > "evidence/$label.jsonl" &
    job=$!
    /usr/bin/sample "$job" "$seconds" 1 -file "evidence/$label.sample" > "evidence/$label.log" 2>&1 || { wait "$job"; return 1; }
    wait "$job"
}
cargo build --release --locked --manifest-path "$manifest" --example bench_steps --example bench_search --example fin714_profile > release-build.log 2>&1 || { tail -60 release-build.log; exit 1; }
for size in 4 8 16; do
    for card in cloud undiscounted yargle; do
        timed "$card.$size" "$bin/fin714_profile" "$card" "$size" 40
    done
done
for card in cloud undiscounted yargle; do
    profile "$card.profile" 6 "$bin/fin714_profile" "$card" 16 320
done
timed candidate.steps "$bin/bench_steps"
timed candidate.search "$bin/bench_search"
profile curated.steps 4 "$bin/bench_steps"
profile curated.search 10 "$bin/bench_search"
cargo run --release --locked --features benchmark --manifest-path "$manifest" --example bench_states -- cloud-equip-discount --sizes 4,8,16 > evidence/cloud.states.jsonl 2> states-build.log
cargo run --release --locked --features benchmark --manifest-path "$manifest" --example bench_states -- cloud-equip-discount --sizes 4,8,16 --layers search --allocations > evidence/cloud.allocations.jsonl 2>> states-build.log
