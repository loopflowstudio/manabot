set -eu
cd /workspace/engine
. /root/.cargo/env
export CARGO_BUILD_JOBS=2
cat /sys/fs/cgroup/memory/memory.limit_in_bytes /sys/fs/cgroup/cpu/cpu.cfs_quota_us
perfbin=$(find /usr/lib/linux-tools -name perf | head -1)
"$perfbin" stat -e instructions true 2> ../results/perf-access.txt || cat ../results/perf-access.txt
cargo build --release --locked --manifest-path managym/Cargo.toml --example bench_steps --example bench_search
cp managym/target/release/examples/bench_{steps,search} ../base/
for b in bench_steps bench_search; do
  cat /sys/fs/cgroup/cpu/cpu.stat > ../results/base/$b.before
  /usr/bin/time -v -o ../results/base/$b.time ../base/$b > ../results/base/$b.jsonl
  cat /sys/fs/cgroup/cpu/cpu.stat > ../results/base/$b.after
done
profile=../results/base/steps.prof
env LD_PRELOAD=/usr/lib/x86_64-linux-gnu/libprofiler.so.0 CPUPROFILE_FREQUENCY=500 CPUPROFILE=$profile ../base/bench_steps > ../results/base/steps-profile.jsonl
google-pprof --collapsed --show_addresses ../base/bench_steps "$profile" > ../results/base/steps.stacks
cargo build --release --locked --features benchmark --manifest-path managym/Cargo.toml --example bench_steps --example bench_states
cp managym/target/release/examples/bench_steps ../base/bench_steps_counters
../base/bench_steps_counters > ../results/base/steps-counters.jsonl
cargo run --release --locked --features benchmark --example bench_states --manifest-path managym/Cargo.toml -- sin-land-copies storied-bifur-dwarves --sizes 4,8,16 --layers step --allocations > ../results/base/states.jsonl
