set -eu -o pipefail
cd /workspace/048518
core=$(awk '/Cpus_allowed_list/{print $2}' /proc/self/status | cut -d, -f1 | cut -d- -f1)
for arm in base direct; do
    for bench in bench_steps bench_search; do
        stem=results/$arm/$bench-5
        echo "$(date -u) $arm $bench final pair"
        cat /sys/fs/cgroup/cpu/cpu.stat > "$stem.before"
        /usr/bin/time -v -o "$stem.time" taskset -c "$core" "$arm/$bench" > "$stem.jsonl"
        cat /sys/fs/cgroup/cpu/cpu.stat > "$stem.after"
    done
done
tar czf receipts.tgz results
