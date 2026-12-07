set -eu -o pipefail
cd /workspace/048518
core=$(awk '/Cpus_allowed_list/{print $2}' /proc/self/status | cut -d, -f1 | cut -d- -f1)
for arm in base direct; do
    taskset -c "$core" env LD_PRELOAD=/usr/lib/x86_64-linux-gnu/libprofiler.so.0 CPUPROFILE_FREQUENCY=250 CPUPROFILE="$PWD/results/$arm/steps.prof" "$arm/bench_steps" > results/$arm/steps-profile.jsonl
    google-pprof --collapsed --show_addresses "$arm/bench_steps" "results/$arm/steps.prof" | gzip -c > "results/$arm/steps.stacks.gz"
done
tar czf receipts.tgz results
