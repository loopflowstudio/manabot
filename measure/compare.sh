set -eu -o pipefail
cd /workspace/048518
source "$HOME/.cargo/env"
export CARGO_BUILD_JOBS=2
patch -p1 < candidate.patch
cargo build --locked --release --manifest-path managym/Cargo.toml --example bench_steps --example bench_search
cp managym/target/release/examples/bench_{steps,search} candidate/
cargo run --locked --release --manifest-path managym/Cargo.toml --features benchmark --example bench_states -- fiend-artisan-search diverse-statics --sizes 4,8,16 --layers characteristics > results/candidate/states-first.jsonl
cp managym/target/release/examples/bench_states candidate/
sha256sum {base,candidate}/bench* > results/binaries.sha256
core=$(awk '/Cpus_allowed_list/{print $2}' /proc/self/status | cut -d, -f1 | cut -d- -f1)
snapshot() {
    cat /sys/fs/cgroup/cpu/cpu.stat 2>/dev/null || cat /sys/fs/cgroup/cpu.stat
}
for arm in base candidate candidate base; do
    n=1; test ! -f results/$arm/bench_steps-1.jsonl || n=2
    for bench in bench_steps bench_search; do
        echo "$(date -u) $arm $bench $n"
        snapshot > results/$arm/$bench-$n.before
        /usr/bin/time -v -o results/$arm/$bench-$n.time taskset -c "$core" "$arm/$bench" > results/$arm/$bench-$n.jsonl
        snapshot > results/$arm/$bench-$n.after
    done
    taskset -c "$core" "$arm/bench_states" fiend-artisan-search diverse-statics --sizes 4,8,16 > results/$arm/states-$n.jsonl
done
for arm in base candidate; do
    echo "$(date -u) $arm full search profile"
    taskset -c "$core" env LD_PRELOAD=/usr/lib/x86_64-linux-gnu/libprofiler.so.0 CPUPROFILE_FREQUENCY=150 CPUPROFILE="$PWD/results/$arm/search.prof" "$arm/bench_search" > results/$arm/search-profile.jsonl
    google-pprof --collapsed --show_addresses "$arm/bench_search" "results/$arm/search.prof" | gzip -c > "results/$arm/search.stacks.gz"
done
