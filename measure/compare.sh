set -euo pipefail
cd /workspace/mtg664
. "$HOME/.cargo/env"
export CARGO_BUILD_JOBS=2
patch -p1 < candidate.patch
cargo build --locked --release --manifest-path managym/Cargo.toml --example bench_steps --example bench_search
cp managym/target/release/examples/bench_{steps,search} candidate/
cargo run --locked --release --features benchmark --manifest-path managym/Cargo.toml --example bench_states -- diverse-statics duplicate-creatures duplicate-tokens --sizes 4,8,16 --layers characteristics,step > results/candidate/build-states.jsonl
cp managym/target/release/examples/bench_states candidate/
sha256sum {base,candidate}/bench* > results/binaries.sha256
# One process at a time. External sampling is a separate execution of the same binary.
for b in bench_steps bench_search; do
  for arm in base candidate candidate base; do
    n=1; test ! -e results/$arm/$b-1.jsonl || n=2
    echo "$(date -u) $arm $b $n"
    for f in /sys/fs/cgroup/cpu.stat /sys/fs/cgroup/cpu/cpu.stat; do test ! -f "$f" || cat "$f" > results/$arm/$b-$n.before; done
    /usr/bin/time -v -o results/$arm/$b-$n.time $arm/$b > results/$arm/$b-$n.jsonl
    for f in /sys/fs/cgroup/cpu.stat /sys/fs/cgroup/cpu/cpu.stat; do test ! -f "$f" || cat "$f" > results/$arm/$b-$n.after; done
  done
done
for arm in base candidate candidate base; do
  n=1; test ! -e results/$arm/states-1.jsonl || n=2
  echo "$(date -u) $arm states $n"
  $arm/bench_states diverse-statics duplicate-creatures duplicate-tokens --sizes 4,8,16 > results/$arm/states-$n.jsonl
done
for arm in base candidate; do
  for b in bench_steps bench_search; do
    # A bounded Search-64 run explicitly seeded with a layer board for focused CPU attribution.
    args=()
    if test "$b" = bench_search; then args=(--layers); fi
    echo "$(date -u) profile $arm $b"
    env LD_PRELOAD=/usr/lib/x86_64-linux-gnu/libprofiler.so.0 CPUPROFILE_FREQUENCY=250 CPUPROFILE="$PWD/results/$arm/$b.prof" $arm/$b "${args[@]}" > results/$arm/$b-profile.jsonl
    google-pprof --collapsed --show_addresses $arm/$b results/$arm/$b.prof | gzip -c > results/$arm/$b.stacks.gz
  done
done
