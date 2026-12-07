set -euo pipefail
cd /workspace/mtg664
tar -xzf source.tar.gz
command -v rustc || (curl -fsSL https://sh.rustup.rs | sh -s -- -y --profile minimal)
. "$HOME/.cargo/env"
export CARGO_BUILD_JOBS=2 DEBIAN_FRONTEND=noninteractive
rustc -Vv
lscpu | head -24 || true
free -h
for f in /sys/fs/cgroup/{memory.max,memory.current,memory/memory.limit_in_bytes,memory/memory.usage_in_bytes,cpu.max,cpu/cpu.cfs_quota_us}; do if test -f "$f"; then echo "$f $(cat "$f")"; fi; done
apt-get -qq update
apt-get -qq install -y --no-install-recommends time google-perftools linux-tools-generic > tools.log
perfbin=$(find /usr/lib/linux-tools -name perf | head -1)
"$perfbin" stat -e instructions true 2>perf-access.txt || cat perf-access.txt
mkdir -p base candidate results/{base,candidate}
cargo build --locked --release --manifest-path managym/Cargo.toml --example bench_steps --example bench_search
cp managym/target/release/examples/bench_{steps,search} base/
cargo build --locked --release --features benchmark --manifest-path managym/Cargo.toml --example bench_states
cp managym/target/release/examples/bench_states base/
