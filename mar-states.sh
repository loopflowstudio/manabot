set -eu
out=.lf/scratch
export CARGO_BUILD_JOBS=2
cargo build --offline --release --features benchmark --example bench_states --manifest-path managym/Cargo.toml > "$out/states-build.log" 2>&1
for state in storm throne vigor massacre effort captain void synth final-act spree show; do
 if ! cargo run --offline --quiet --release --features benchmark --example bench_states --manifest-path managym/Cargo.toml -- "mar-$state" --layers step,actions,characteristics,triggers > "$out/state-$state.jsonl" 2>"$out/state-$state.err"; then
  echo "$state failed"
  tail -6 "$out/state-$state.err"
 fi
done
