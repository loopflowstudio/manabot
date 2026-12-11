"""The shape of the hierarchical naming prompts for a vocabulary size."""

import managym


def root_span(count: int) -> tuple[int, int]:
    """The widest span of one root group, and the prompts it takes to reach a name."""
    span, prompts = managym.NAME_BRANCHING, 2
    while span * managym.NAME_BRANCHING < count:
        span, prompts = span * managym.NAME_BRANCHING, prompts + 1
    return span, prompts
