"""Build a resident v11 evaluator with controlled outputs for game runner tests."""

from collections.abc import Callable
from dataclasses import dataclass

from etude.checkpoints import CheckpointRef
import numpy as np

from manabot.policy.admission import Spec
from manabot.policy.checkpoint import read_container
from manabot.policy.inference import (
    CheckpointProjection,
    Evaluator,
    InferenceExecution,
    InferenceLayout,
    PolicyRows,
    checkpoint_projection,
)
from manabot.policy.prepare import Layout, Prepared, Tables
from manabot.sim.registration import EvalPrecision

type Logits = Callable[[Prepared[np.ndarray]], np.ndarray]


@dataclass(frozen=True)
class StubEvaluator:
    project: CheckpointProjection
    logits: Logits
    execution: InferenceExecution
    supports_search: bool = False

    def prepare(self, batch: PolicyRows) -> Prepared[np.ndarray]:
        return self.project(batch)

    def __call__(self, batch: Prepared[np.ndarray]) -> np.ndarray:
        return self.logits(batch)

    def forward(self, batch: Prepared[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
        raise AssertionError("This fixture only supplies logits")


def stub_evaluator(
    ref: CheckpointRef, precision: EvalPrecision, logits: Logits
) -> Evaluator:
    checkpoint = read_container(ref.path)
    definitions = checkpoint.parameters.get("card_definitions.weight")
    spec = Spec(
        checkpoint.model,
        checkpoint.space,
        Tables.from_buffers(
            {key: value.copy() for key, value in checkpoint.buffers.items()},
            Layout(checkpoint.readings),
            fact_kinds=checkpoint.fact_kinds,
        ),
        definitions.shape[0] if definitions is not None else 0,
    )
    return StubEvaluator(
        checkpoint_projection(spec),
        logits,
        InferenceExecution("torch", "cpu", precision, InferenceLayout.PADDED),
    )
