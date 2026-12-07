set -eu -o pipefail
cd /workspace/048518
source "$HOME/.cargo/env"
export CARGO_BUILD_JOBS=2
mkdir -p direct results/direct
patch -R -p1 < candidate.patch
patch -p1 < count.patch
cargo build --locked --release --manifest-path managym/Cargo.toml --example bench_steps --example bench_search
cp managym/target/release/examples/bench_{steps,search} direct/
cargo run --locked --release --manifest-path managym/Cargo.toml --features benchmark --example bench_states -- fiend-artisan-search diverse-statics --sizes 4,8,16 --layers characteristics > results/direct/states-first.jsonl
cp managym/target/release/examples/bench_states direct/
sha256sum direct/bench* >> results/binaries.sha256
core=$(awk '/Cpus_allowed_list/{print $2}' /proc/self/status | cut -d, -f1 | cut -d- -f1)
for arm in direct base base direct; do
    n=3; test ! -f results/$arm/bench_steps-3.jsonl || n=4
    for bench in bench_steps bench_search; do
        echo "$(date -u) $arm $bench $n"
        cat /sys/fs/cgroup/cpu/cpu.stat > results/$arm/$bench-$n.before
        /usr/bin/time -v -o results/$arm/$bench-$n.time taskset -c "$core" "$arm/$bench" > results/$arm/$bench-$n.jsonl
        cat /sys/fs/cgroup/cpu/cpu.stat > results/$arm/$bench-$n.after
    done
    taskset -c "$core" "$arm/bench_states" fiend-artisan-search diverse-statics --sizes 4,8,16 > results/$arm/states-$n.jsonl
    taskset -c "$core" "$arm/bench_states" fiend-artisan-search diverse-statics --sizes 4,8,16 --layers characteristics > results/$arm/scaling-$n.jsonl
done
echo "$(date -u) direct full search profile"
taskset -c "$core" env LD_PRELOAD=/usr/lib/x86_64-linux-gnu/libprofiler.so.0 CPUPROFILE_FREQUENCY=150 CPUPROFILE="$PWD/results/direct/search.prof" direct/bench_search > results/direct/search-profile.jsonl
google-pprof --collapsed --show_addresses direct/bench_search results/direct/search.prof | gzip -c > results/direct/search.stacks.gz
for bench in bench_steps bench_search; do
    args=()
    if test "$bench" = bench_search; then args=(--layers); fi
    echo "$(date -u) direct $bench guest instructions"
    taskset -c "$core" valgrind --tool=cachegrind --cache-sim=no --branch-sim=no --log-file="results/direct/$bench.cachegrind" --cachegrind-out-file=/dev/null "direct/$bench" "${args[@]}" > "results/direct/$bench-counted.jsonl"
done
cargo test --locked --manifest-path managym/Cargo.toml --test rules_tests graveyard_count_reads_each_cards_mana_value_cda_power_and_arrival -- --test-threads=2 > results/direct/debug.txt
tar czf receipts.tgz results
