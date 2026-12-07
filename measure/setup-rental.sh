set -eu
cd /workspace/engine
mkdir -p ../results/base ../base
curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal
. /root/.cargo/env
export CARGO_BUILD_JOBS=2 DEBIAN_FRONTEND=noninteractive
rustc -Vv
apt-get -qq update
apt-get -qq install -y --no-install-recommends time google-perftools linux-tools-generic > /tmp/ffa-tools.log
lscpu | head -24
free -h
