"""Checkout-only capture of exact Academy engine checkpoints."""

from collections.abc import Callable
from pathlib import Path
from typing import Any

import managym
from managym.academy.server import DecisionContext, GameSession


class ConformanceGameSession(GameSession):
    """Keep engine positions before deliberate decisions for parity checks."""

    def __init__(
        self,
        trace_dir: Path,
        *,
        id_factory: Callable[[str], str] | None = None,
        clock: Callable[[], str] | None = None,
        villain_offer_policy: Callable[[DecisionContext], int] | None = None,
    ) -> None:
        super().__init__(
            trace_dir,
            id_factory=id_factory,
            clock=clock,
            villain_offer_policy=villain_offer_policy,
            capture_authority_evidence=True,
        )
        self.checkpoints: dict[int, managym.Env] = {}

    def _observe_step(
        self, env_before: managym.Env, decision: dict[str, Any] | None
    ) -> None:
        if decision is not None:
            self.checkpoints[len(self.checkpoints)] = env_before.clone_env()

    def release(self) -> None:
        try:
            super().release()
        finally:
            self.checkpoints.clear()
