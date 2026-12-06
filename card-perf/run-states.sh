#!/bin/sh
set -eu
cd /tmp/mtg714-perf.bJc43F/head
export PATH="$HOME/.cargo/bin:$PATH" CARGO_BUILD_JOBS=2 RAYON_NUM_THREADS=1
mkdir -p ../states
for state in beatrix-equipment-attach quina-doubled-tokens masamune-emblem-deaths adamantoise-damage-redirect ultima-blight-lands zack-fair-equipment-lki cloud-equip-discount magitek-crew-choices darkness-crystal-exile machinist-arsenal-artifacts; do
    if cargo run --release --locked --features benchmark --example bench_states --manifest-path managym/Cargo.toml -- "$state" --sizes 4,8,16 > "../states/$state.jsonl" 2> "../states/$state.log"; then
        tail -1 "../states/$state.jsonl"
    else
        tail -5 "../states/$state.log"
    fi
done
