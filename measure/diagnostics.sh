set -eu -o pipefail
cd /workspace/048518
export DEBIAN_FRONTEND=noninteractive CARGO_BUILD_JOBS=2
source "$HOME/.cargo/env"
p=$(ls /usr/lib/linux-tools/*/perf | head -1)
core=$(awk '/Cpus_allowed_list/{print $2}' /proc/self/status | cut -d, -f1 | cut -d- -f1)
if "$p" stat -e instructions true 2>results/perf-access.txt; then
    for arm in base candidate; do
        for bench in bench_steps bench_search; do
            taskset -c "$core" "$p" stat -e instructions -o "results/$arm/$bench.instructions" "$arm/$bench" > "results/$arm/$bench-counted.jsonl"
        done
    done
else
    apt-get -qq install -y --no-install-recommends valgrind > valgrind-install.log
    for arm in base candidate; do
        for bench in bench_steps bench_search; do
            args=()
            if test "$bench" = bench_search; then args=(--layers); fi
            echo "$(date -u) $arm $bench guest instructions"
            taskset -c "$core" valgrind --tool=cachegrind --cache-sim=no --branch-sim=no --log-file="results/$arm/$bench.cachegrind" --cachegrind-out-file=/dev/null "$arm/$bench" "${args[@]}" > "results/$arm/$bench-counted.jsonl"
        done
    done
fi
for arm in base candidate candidate base; do
    n=1; test ! -f results/$arm/scaling-1.jsonl || n=2
    taskset -c "$core" "$arm/bench_states" fiend-artisan-search diverse-statics --sizes 4,8,16 --layers characteristics > "results/$arm/scaling-$n.jsonl"
done
# This directly checks the three optional per-card reads against a nested predicate.
cargo test --locked --manifest-path managym/Cargo.toml --test rules_tests graveyard_count_reads_each_cards_mana_value_cda_power_and_arrival -- --test-threads=2 > results/candidate/debug.txt
tar czf receipts.tgz results
