"""Count inclusive stacks once per bucket, irrespective of recursion or inlining."""
import gzip
import re
import sys
from collections import Counter

flags = re.compile(r'CardPredicate>::reads_(source|mana_value|power|graveyard_arrival)\b')
counts = Counter()
with gzip.open(sys.argv[1], 'rt') as stacks:
    for line in stacks:
        stack, weight = line.rsplit(' ', 1)
        n = int(weight)
        counts['all'] += n
        if '::instruction_range' not in stack:
            continue
        counts['instruction_range'] += n
        if 'value::read_bound_value' in stack:
            counts['read_bound_value'] += n
        if 'value::ValueEnv>::objects' not in stack:
            continue
        counts['objects'] += n
        if '::zone_predicates' in stack:
            counts['objects -> zone_predicates'] += n
        if '::matches_printing_with_source' in stack:
            counts['objects -> matches_printing_with_source'] += n
        reads = set(flags.findall(stack))
        for flag in sorted(reads):
            counts['objects -> reads_' + flag] += n
        if reads:
            counts['objects -> any of four reads'] += n
for bucket, n in counts.most_common():
    print(f'{bucket:38s} {n:6d} {100*n/counts["all"]:7.3f}%')
