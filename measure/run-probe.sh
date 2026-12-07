set -eu
cd /workspace/engine
. /root/.cargo/env
export CARGO_BUILD_JOBS=2 DEBIAN_FRONTEND=noninteractive
mkdir -p ../probe ../results/probe ../results/diagnostic
git apply /workspace/upper-bound.patch
cargo build --release --locked --manifest-path managym/Cargo.toml --example bench_steps --example bench_search
cp managym/target/release/examples/bench_{steps,search} ../probe/
run() {
  dest=../results/$1/$2
  cat /sys/fs/cgroup/cpu/cpu.stat > "$dest.before"
  /usr/bin/time -v -o "$dest.time" ../"$1"/"$3" > "$dest.jsonl"
  cat /sys/fs/cgroup/cpu/cpu.stat > "$dest.after"
}
run probe bench_steps bench_steps
run probe bench_search bench_search
for arm in probe base base probe; do
  index=$((${index:-0}+1))
  run "$arm" steps-"$index" bench_steps
done
# Profile the identical release binary separately from primary timing.
env LD_PRELOAD=/usr/lib/x86_64-linux-gnu/libprofiler.so.0 CPUPROFILE_FREQUENCY=500 CPUPROFILE=/workspace/results/probe/steps.prof ../probe/bench_steps > ../results/probe/steps-profile.jsonl
google-pprof --collapsed --show_addresses ../probe/bench_steps ../results/probe/steps.prof > ../results/probe/steps.stacks
cargo build --release --locked --features benchmark --manifest-path managym/Cargo.toml --example bench_search --example bench_steps --example bench_states
bin=managym/target/release/examples
for b in bench_steps; do
  "$bin/$b" > "../results/diagnostic/$b-active.jsonl"
  DIAGNOSTIC_BYPASS_STORY=1 "$bin/$b" > "../results/diagnostic/$b-bypass.jsonl"
done
cargo run --release --locked --features benchmark --example bench_states --manifest-path managym/Cargo.toml -- sin-land-copies storied-bifur-dwarves --sizes 4,8,16 --layers step --allocations > ../results/diagnostic/states-active.jsonl
DIAGNOSTIC_BYPASS_STORY=1 "$bin/bench_states" sin-land-copies --sizes 4,8,16 --layers step --allocations > ../results/diagnostic/states-bypass.jsonl
"$bin/bench_states" sin-land-copies --sizes 4,8,16 --layers step --allocations > ../results/diagnostic/sin-active.jsonl
"$bin/bench_states" sin-land-copies storied-bifur-dwarves --sizes 4,8,16 --layers step > ../results/diagnostic/scaling-active.jsonl
DIAGNOSTIC_BYPASS_STORY=1 "$bin/bench_states" sin-land-copies --sizes 4,8,16 --layers step > ../results/diagnostic/scaling-bypass.jsonl
env LD_PRELOAD=/usr/lib/x86_64-linux-gnu/libprofiler.so.0 CPUPROFILE_FREQUENCY=100 CPUPROFILE=/workspace/results/base/search.prof ../base/bench_search > ../results/base/search-profile.jsonl
google-pprof --collapsed --show_addresses ../base/bench_search ../results/base/search.prof > ../results/base/search.stacks
"$bin/bench_search" > ../results/diagnostic/bench_search-active.jsonl
DIAGNOSTIC_BYPASS_STORY=1 "$bin/bench_search" > ../results/diagnostic/bench_search-bypass.jsonl
# Guest hardware instruction events are denied. Count identical userspace workloads separately.
apt-get -qq install -y --no-install-recommends valgrind > /tmp/ffa-valgrind.log
for arm in base probe; do
  valgrind --tool=cachegrind --cache-sim=no --branch-sim=no --log-file=../results/$arm/guest-instructions.log --cachegrind-out-file=/tmp/ffa.cachegrind ../"$arm"/bench_steps > ../results/$arm/guest-steps.jsonl
done
