set -eu -o pipefail
cd /workspace/048518
tar xzf source.tar.gz
export DEBIAN_FRONTEND=noninteractive CARGO_BUILD_JOBS=2
free -h
cat /sys/fs/cgroup/memory.{max,current} || true
lscpu | sed -n '1,22p'
df -h .
apt-get -qq update
apt-get -qq install -y --no-install-recommends build-essential curl ca-certificates time google-perftools linux-tools-generic > setup.log
command -v rustc >/dev/null || curl -fsSL https://sh.rustup.rs | sh -s -- -y --profile minimal
source "$HOME/.cargo/env"
rustc -Vv
mkdir -p base candidate results/{base,candidate}
p=$(find /usr/lib/linux-tools -name perf -type f -print -quit)
"$p" stat -e instructions true 2>results/perf-access.txt || cat results/perf-access.txt
CARGO_BUILD_JOBS=2 /usr/bin/time -v -o results/build-base.time cargo build --locked --release --manifest-path managym/Cargo.toml --example bench_steps --example bench_search
cp managym/target/release/examples/bench_{steps,search} base/
cargo run --locked --release --manifest-path managym/Cargo.toml --features benchmark --example bench_states -- fiend-artisan-search diverse-statics --sizes 4,8,16 --layers characteristics > results/base/states-first.jsonl
cp managym/target/release/examples/bench_states base/
