set -eu -o pipefail
cd /workspace/048518
core=$(awk '/Cpus_allowed_list/{print $2}' /proc/self/status | cut -d, -f1 | cut -d- -f1)
for arm in base candidate direct direct candidate base; do
    n=1; test ! -f results/$arm/short-steps-1.jsonl || n=2
    taskset -c "$core" "$arm/bench_steps" > results/$arm/short-steps-$n.jsonl
    taskset -c "$core" "$arm/bench_search" --layers > results/$arm/short-search-$n.jsonl
done
source "$HOME/.cargo/env"
CARGO_BUILD_JOBS=2 cargo test --locked --manifest-path managym/Cargo.toml --test rules_tests cr_613_continuous_effects -- --test-threads=2 > results/direct/debug-cr613.txt
tar czf receipts.tgz results
