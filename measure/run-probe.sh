set -eu -o pipefail
cd /root/engine
. /root/.cargo/env
export CARGO_BUILD_JOBS=2 DEBIAN_FRONTEND=noninteractive
base=/root/measure
out=/root/probe
bin=managym/target/release/examples
mkdir -p "$out" /root/base-bin
cp "$bin"/bench_{steps,search,states} /root/base-bin/
apt-get -qq install -y --no-install-recommends valgrind > /tmp/801590-valgrind.log

guest_steps () {
  valgrind --tool=cachegrind --cache-sim=no --branch-sim=no --cachegrind-out-file=/dev/null --log-file="$2/steps-guest.txt" "$1" > "$2/steps-guest.jsonl"
}
extra_states () {
  "$1" diverse-statics duplicate-creatures duplicate-tokens --sizes 4,8,16 --layers search --allocations > "$2/states-search.jsonl"
  env LD_PRELOAD=/usr/lib/x86_64-linux-gnu/libprofiler.so.0 CPUPROFILE_FREQUENCY=500 CPUPROFILE="$2/states.prof" "$1" diverse-statics duplicate-creatures duplicate-tokens --sizes 4,8,16 --layers characteristics,step,search > "$2/states-profile.jsonl"
  google-pprof --collapsed "$1" "$2/states.prof" > "$2/states.stacks"
}
guest_steps /root/base-bin/bench_steps "$base"
extra_states /root/base-bin/bench_states "$base"
patch -p1 < /root/probe.patch
cargo build --release --locked --manifest-path managym/Cargo.toml --example bench_steps --example bench_search
for b in steps search; do
  cat /sys/fs/cgroup/cpu.stat > "$out/$b.before"
  /usr/bin/time -v -o "$out/$b.time" "$bin/bench_$b" > "$out/$b.jsonl"
  cat /sys/fs/cgroup/cpu.stat > "$out/$b.after"
done
guest_steps "$bin/bench_steps" "$out"
cargo build --release --locked --features benchmark --example bench_states --manifest-path managym/Cargo.toml
for mode in timing allocations; do
  extra=()
  if test "$mode" = allocations; then extra=(--allocations); fi
  "$bin/bench_states" diverse-statics duplicate-creatures duplicate-tokens --sizes 4,8,16 --layers characteristics,step "${extra[@]}" > "$out/states-$mode.jsonl"
done
extra_states "$bin/bench_states" "$out"
for order in "probe base" "base probe"; do
  for arm in $order; do
    if test "$arm" = base; then folder="$base"; binary=/root/base-bin/bench_steps; else folder="$out"; binary="$bin/bench_steps"; fi
    index=2
    test ! -f "$folder/steps-2.time" || index=3
    /usr/bin/time -v -o "$folder/steps-$index.time" "$binary" > "$folder/steps-$index.jsonl"
  done
done
env LD_PRELOAD=/usr/lib/x86_64-linux-gnu/libprofiler.so.0 CPUPROFILE_FREQUENCY=250 CPUPROFILE="$out/steps.prof" "$bin/bench_steps" > "$out/steps-profile.jsonl"
google-pprof --collapsed "$bin/bench_steps" "$out/steps.prof" > "$out/steps.stacks"
