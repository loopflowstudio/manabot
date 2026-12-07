"""Read split-world evidence without re-running the policy or simulator."""

from dataclasses import dataclass

import numpy as np

from manabot.sim.search.flat_mirror import RootEvidence
from managym.search import sample_search_target


@dataclass(frozen=True)
class RootAttribution:
    action: int
    override: bool
    argmax_override: bool
    q_lift: float | None
    split_agreement: bool | None
    split_q_rms: float | None


def attribute_root(
    evidence: RootEvidence, *, worlds: int, beta: float, seed: int
) -> RootAttribution:
    """Use a common policy draw and score the even-world choice on odd worlds."""
    raw = sample_search_target(np.asarray(evidence.prior), seed=seed)
    action = evidence.select(evidence.pooled(worlds), beta=beta, seed=seed)
    lift = agreement = noise = None
    if evidence.q_odd is not None:
        even = evidence.select(evidence.q_even, beta=beta, seed=seed)
        odd = evidence.select(evidence.q_odd, beta=beta, seed=seed)
        agreement = even == odd
        noise = float(
            np.sqrt(np.mean((np.asarray(evidence.q_even) - evidence.q_odd) ** 2))
        )
        if raw in evidence.actions:
            lift = (
                evidence.q_odd[evidence.actions.index(even)]
                - evidence.q_odd[evidence.actions.index(raw)]
            )
    return RootAttribution(
        action,
        raw != action,
        int(np.argmax(evidence.prior)) != action,
        lift,
        agreement,
        noise,
    )
