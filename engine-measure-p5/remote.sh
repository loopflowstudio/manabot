#!/bin/sh
set -eu
export PATH="$HOME/.cargo/bin:$PATH" CARGO_BUILD_JOBS=2 RAYON_NUM_THREADS=1
cd /tmp/mtg714-p5
for v in base head; do
  rm -rf $v && mkdir $v && tar -xzf $v.tgz -C $v
done
(cd head && sh ../make-driver.sh ../driver.rs)
for v in base head; do
  (cd $v && cargo build --release --locked --manifest-path managym/Cargo.toml --example bench_steps --example bench_search $( [ $v = head ] && echo --example fin714_profile ) > ../$v.build.log 2>&1) || { tail -40 $v.build.log; exit 1; }
done
mkdir -p ev
for v in base head; do /usr/bin/time -l $v/managym/target/release/examples/bench_steps > ev/$v.steps.jsonl 2> ev/$v.steps.time; done
for v in base head; do /usr/bin/time -l $v/managym/target/release/examples/bench_search > ev/$v.search.jsonl 2> ev/$v.search.time; done
for size in 4 8 16; do for card in cloud undiscounted yargle; do
  /usr/bin/time -l head/managym/target/release/examples/fin714_profile $card $size 40 > ev/$card.$size.jsonl 2> ev/$card.$size.time
done; done
(cd head && cargo run --release --locked --features benchmark --manifest-path managym/Cargo.toml --example bench_states -- cloud-equip-discount --sizes 4,8,16 > ../ev/cloud.states.jsonl 2> ../states.log)
echo DONE
