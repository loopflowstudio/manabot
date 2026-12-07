set -eu -o pipefail
cd /root/engine
mkdir -p /root/measure
out=/root/measure
export CARGO_BUILD_JOBS=2 DEBIAN_FRONTEND=noninteractive
curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal
. /root/.cargo/env
rustc -Vv > "$out/rustc.txt"
apt-get -qq update
apt-get install -qq -y --no-install-recommends time google-perftools linux-tools-generic > /tmp/801590-tools.log
perfbin=$(find /usr/lib/linux-tools -name perf | head -1)
"$perfbin" stat -e instructions true 2> "$out/perf-access.txt" || cat "$out/perf-access.txt"
cargo build --release --locked --manifest-path managym/Cargo.toml --example bench_steps --example bench_search
for b in steps search; do
  binary=managym/target/release/examples/bench_$b
  stat=/sys/fs/cgroup/cpu/cpu.stat
  test -f "$stat" || stat=/sys/fs/cgroup/cpu.stat
  cat "$stat" > "$out/$b.before"
  /usr/bin/time -v -o "$out/$b.time" "$binary" > "$out/$b.jsonl"
  cat "$stat" > "$out/$b.after"
  if "$perfbin" stat -e instructions true >/dev/null 2>&1; then
    "$perfbin" stat -o "$out/$b.instructions" -e instructions -- "$binary" > "$out/$b-instructions.jsonl"
  fi
  env LD_PRELOAD=/usr/lib/x86_64-linux-gnu/libprofiler.so.0 CPUPROFILE_FREQUENCY=250 CPUPROFILE="$out/$b.prof" "$binary" > "$out/$b-profile.jsonl"
  google-pprof --collapsed "$binary" "$out/$b.prof" > "$out/$b.stacks"
done
for mode in timing allocations; do
  extra=()
  if test "$mode" = allocations; then extra=(--allocations); fi
  cargo run --release --locked --features benchmark --example bench_states --manifest-path managym/Cargo.toml -- diverse-statics duplicate-creatures duplicate-tokens --sizes 4,8,16 --layers characteristics,step "${extra[@]}" > "$out/states-$mode.jsonl"
done
