"""Inclusive samples, counted once per stack, for named engine functions."""
import re
import sys
from collections import Counter
from pathlib import Path
for name in sys.argv[1:]:
    lines = Path(name).read_text().split('Call graph:\n',1)[1].split('Total number in stack',1)[0].splitlines()
    weights = Counter()
    stack = []
    for line in lines:
        m = re.match(r'([ !:+|]*)(\d+) (.+?)(?:  \(in |$)', line)
        if not m:
            continue
        indent, count, symbol = m.groups()
        depth = len(indent)
        while stack and stack[-1][0] >= depth:
            stack.pop()
        if symbol.startswith('Thread_'):
            weights['thread samples'] += int(count)
        if 'managym_' in symbol:
            function = re.sub(r'::h[0-9a-f]+$', '',symbol).split('::_$u7b$')[0].split('::')[-1]
            if all(fn != function for _, fn in stack):
                weights[function] += int(count)
        else:
            function = symbol
        stack.append((depth, function))
    print(Path(name).name, weights['thread samples'])
    for key in ('priority_action_space','activation_targets_available','clause_available','price_activation_targets','can_pay_announced_activation','evaluate_board','perform_state_based_batch','random_playout','tick'):
        print(f'{key:32s}{weights[key]:6d}   {weights[key]/weights["thread samples"]:.1%}')
