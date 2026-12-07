set -eu -o pipefail
first=$(awk '/Cpus_allowed_list/{print $2}' /proc/self/status | cut -d, -f1 | cut -d- -f1)
for arm in probe base; do
    if test "$arm" = base; then
        binary=/root/base-bin/bench_search
        folder=/root/measure
    else
        binary=/root/engine/managym/target/release/examples/bench_search
        folder=/root/probe
    fi
    echo "$first" > "$folder/search-2.cpu"
    cat /sys/fs/cgroup/cpu.stat > "$folder/search-2.before"
    /usr/bin/time -v -o "$folder/search-2.time" taskset -c "$first" "$binary" > "$folder/search-2.jsonl"
    cat /sys/fs/cgroup/cpu.stat > "$folder/search-2.after"
done
