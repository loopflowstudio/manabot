set -euo pipefail
cd /workspace/mtg664
# The first sweep varied by almost a factor of two for some microsecond cells.
# Fix placement and sample both orders equally for this focused scaling read.
core=$(awk '/Cpus_allowed_list/ {split($2,a,/[-,]/); print a[1]}' /proc/self/status)
echo "Scaling CPU $core"
declare -A n
for arm in base candidate candidate base candidate base base candidate base candidate candidate base candidate base base candidate; do
  n[$arm]=$(("${n[$arm]:-0}"+1))
  taskset -c "$core" "$arm/bench_states" diverse-statics duplicate-creatures duplicate-tokens --sizes 4,8,16 --layers characteristics,step:damage > "results/$arm/scaling-${n[$arm]}.jsonl"
done
for arm in base candidate; do
  taskset -c "$core" "$arm/bench_states" diverse-statics duplicate-creatures duplicate-tokens --sizes 4,8,16 --layers characteristics,step:damage --allocations > "results/$arm/scaling-allocations.jsonl"
done
# The steps instruction reduction and native ABBA point in opposite directions.
# Fix one CPU for four observations per arm, including the layer-rich search fixture.
declare -A m
for arm in base candidate candidate base candidate base base candidate; do
  m[$arm]=$(("${m[$arm]:-0}"+1))
  echo "$(date -u) $arm pinned ${m[$arm]}"
  taskset -c "$core" "$arm/bench_steps" > "results/$arm/pinned-steps-${m[$arm]}.jsonl"
  taskset -c "$core" "$arm/bench_search" --layers > "results/$arm/pinned-layers-${m[$arm]}.jsonl"
done
