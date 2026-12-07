set -eu
cd /workspace/engine
bin=managym/target/release/examples/bench_states
n=0
for mode in bypass active active bypass; do
  n=$((n+1))
  if test "$mode" = bypass; then
    DIAGNOSTIC_BYPASS_STORY=1 "$bin" sin-land-copies --sizes 4,8,16 --layers step:resolve > ../results/diagnostic/sin-time-$mode-$n.jsonl
  else
    "$bin" sin-land-copies --sizes 4,8,16 --layers step:resolve > ../results/diagnostic/sin-time-$mode-$n.jsonl
  fi
done
