set -eu
out="$PWD/.lf/scratch"
for tree in "$PWD" "$out/perf-base"; do
 label=head
 if [ "$tree" != "$PWD" ]; then label=base; fi
 CARGO_BUILD_JOBS=2 cargo build --offline --release --manifest-path "$tree/managym/Cargo.toml" --example bench_steps --example bench_search >"$out/build-$label.log" 2>&1
 for bench in bench_steps bench_search; do
  /usr/bin/time -l "$tree/managym/target/release/examples/$bench" >"$out/$label-$bench.log" 2>&1
 done
done
