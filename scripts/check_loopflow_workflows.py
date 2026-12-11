"""Compile repository workflows with the installed lf CLI without launching work.

The CLI owns syntax and discovery. These checks cover the repository's delivery,
iteration and experiment boundaries over that compiled representation.
"""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
from typing import Literal, NamedTuple

from pydantic import BaseModel, Field

BUILD_DELIVERY = ["compress", "review-and-publish", "ship-review"]

# A pause for a person: the step it follows, and where its loop decision returns.
Pause = tuple[str, int | None]


class Route(BaseModel):
    name: str
    steps: list[Step]


class Step(BaseModel):
    key: int
    id: str | None = None
    label: str
    kind: Literal["skill", "op", "xor", "breakpoint"]
    returns_to: int | None = None
    paths: list[Route] = Field(default_factory=list)


class Compiled(BaseModel):
    steps: list[Step]


class Flow(NamedTuple):
    """A compiled graph: its steps without breakpoint nodes, and its pauses."""

    name: str
    steps: list[Step]
    pauses: list[Pause]


class Graph(BaseModel):
    compiled: Compiled | None
    unavailable: str | None = None


class Definition(BaseModel):
    name: str
    source: str | None = None


def _lf(*args: str) -> str:
    return subprocess.check_output(["lf", *args, "--json"], text=True)


def _flatten(steps: list[Step]) -> list[Step]:
    flattened: list[Step] = []
    for step in steps:
        flattened.append(step)
        for path in step.paths:
            flattened.extend(_flatten(path.steps))
    return flattened


def _pauses(nodes: list[Step]) -> list[Pause]:
    """Find the pauses in flattened nodes."""
    # "" stands before the first node, so an opening pause is still counted.
    labels = ["", *(node.label for node in nodes)]
    return [
        (before, node.returns_to)
        for before, node in zip(labels, nodes)
        if node.kind == "breakpoint"
    ]


def _without_breakpoints(steps: list[Step]) -> list[Step]:
    return [
        step.model_copy(
            update={
                "paths": [
                    path.model_copy(update={"steps": _without_breakpoints(path.steps)})
                    for path in step.paths
                ]
            }
        )
        for step in steps
        if step.kind != "breakpoint"
    ]


def _one(steps: list[Step], label: str) -> Step:
    matches = [step for step in steps if step.label == label]
    assert len(matches) == 1, f"Expected one {label}, got {len(matches)}"
    return matches[0]


def _delivery(
    flow: Flow,
    target: int,
    *,
    review: str = "ship-review",
    earlier: tuple[Pause, ...] = (),
) -> None:
    """Check delivery order and that the review gate is the last of the pauses."""
    steps = flow.steps
    boundary = [_one(steps, label) for label in ("review-and-publish", review, "land")]
    positions = [steps.index(step) for step in boundary]
    assert positions == sorted(positions), "Delivery boundaries changed order"
    expected = [*earlier, (review, target)]
    assert flow.pauses == expected, (
        f"{flow.name} pauses (after step, returns to): "
        f"expected {expected}, got {flow.pauses}"
    )
    assert not any(step.label == "verify" for step in steps), "verify was removed"


def _compile_graphs() -> dict[str, Flow]:
    """Let lf resolve composition, then check every discovered node/reference."""
    skills = {
        Definition.model_validate(value).name
        for value in json.loads(_lf("list", "skill"))
    }
    discovered = [
        Definition.model_validate(value) for value in json.loads(_lf("flow", "list"))
    ]
    graphs: dict[str, Flow] = {}
    # Builtins have no source; only the repository's own definitions are checked.
    for name in sorted(entry.name for entry in discovered if entry.source):
        graph = Graph.model_validate_json(_lf("flow", "show", name))
        assert graph.compiled is not None, graph.unavailable
        steps = _flatten(graph.compiled.steps)
        keys = {step.key for step in steps}
        assert len(keys) == len(steps), f"Duplicate node keys in {name}"
        for step in steps:
            if step.kind in ("skill", "xor"):
                assert step.label in skills, f"Missing skill {step.label}"
            if step.returns_to is not None:
                assert step.returns_to in keys and step.returns_to < step.key
        graphs[name] = Flow(
            name, _without_breakpoints(graph.compiled.steps), _pauses(steps)
        )
        print(f"{name}: compiled; {len(steps)} nodes; all skills resolve")
    return graphs


def _phase(steps: list[Step], plan: str, worker: str, review: str) -> list[Step]:
    """Check the sliced build and review loops and return the remaining steps."""
    expected = [plan, "sync", worker, review]
    phase = steps[: len(expected)]
    assert [step.label for step in phase] == expected, phase
    _, sync, build, gate = phase
    assert build.returns_to == sync.key, f"{worker} decides the slice loop"
    assert gate.returns_to == sync.key, f"{review} decides the phase"
    return steps[len(phase) :]


def _optimization(
    steps: list[Step], measure: str, worker: str, review: str
) -> list[Step]:
    """Check one optimization phase and return the remaining steps.

    Sync runs once before measuring so every pass compares against the same
    base, and the review decides whether to return to the worker.
    """
    expected = ["sync", measure, worker, review]
    phase = steps[: len(expected)]
    assert [step.label for step in phase] == expected, phase
    *_, build, gate = phase
    assert gate.returns_to == build.key, f"{review} decides the optimization loop"
    return steps[len(phase) :]


def _coverage(flow: Flow) -> None:
    """Check the coverage graph: sliced build/review, compress, card-perf xor, qa."""
    coverage = flow.steps
    compress, perf, *delivery = _phase(
        coverage, "card-batch", "card-implement", "card-review"
    )
    assert compress.label == "compress", "compress before measuring"
    assert perf.label == "card-perf" and perf.kind == "xor", perf
    routes = {path.name: path.steps for path in perf.paths}
    assert set(routes) == {"clean", "optimize"}, routes.keys()
    assert routes["clean"] == [], "clean path exits directly to qa"
    assert not _optimization(
        routes["optimize"],
        "engine-measure",
        "engine-implement",
        "engine-performance-review",
    )
    assert [step.label for step in delivery[:3]] == ["qa", *BUILD_DELIVERY[1:]]
    _delivery(flow, coverage[0].key)


def _experiment(flow: Flow) -> None:
    """Design, then loop(run, report, review-and-publish, review), then deliver to main."""
    experiment = flow.steps
    assert [step.label for step in experiment[:5]] == [
        "experiment-design",
        "experiment-run",
        "experiment-report",
        "review-and-publish",
        "experiment-review",
    ], experiment
    _delivery(flow, experiment[1].key, review="experiment-review")


def _performance(flow: Flow, measure: str, worker: str, review: str) -> None:
    """Check the optimization loop, final compress, and ship-review delivery."""
    steps = flow.steps
    delivery = _optimization(steps, measure, worker, review)
    assert [step.label for step in delivery[:3]] == BUILD_DELIVERY
    _delivery(flow, steps[0].key)


def _academy(flow: Flow) -> None:
    """Check the Academy feature fork: explore with a pause, plan, academy-implement loop, qa, deliver."""
    academy = flow.steps
    assert academy[0].label == "explore"
    assert [step.label for step in academy[1:3]] == ["kickoff", "concept-review"]
    assert academy[2].returns_to is None, "Plan review does not loop"
    delivery = _phase(academy[3:], "write-docs", "academy-implement", "concept-review")
    assert [step.label for step in delivery[:4]] == [
        "compress",
        "qa",
        "review-and-publish",
        "ship-review",
    ]
    _delivery(flow, academy[4].key, earlier=(("explore", None),))


def _ml_research(flow: Flow) -> None:
    """Check the ML research code fork: kickoff/ml-review plan, ml-implement loop, deliver."""
    ml_research = flow.steps
    assert [step.label for step in ml_research[:2]] == ["kickoff", "ml-review"]
    assert ml_research[1].returns_to is None, "Plan review does not loop"
    delivery = _phase(ml_research[2:], "write-docs", "ml-implement", "ml-review")
    assert [step.label for step in delivery[:3]] == BUILD_DELIVERY
    _delivery(flow, ml_research[3].key)


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    assert Path.cwd() == root, "Run from the repository root"
    graphs = _compile_graphs()
    _academy(graphs["academy"])
    _coverage(graphs["coverage"])
    _ml_research(graphs["ml-research"])
    _performance(
        graphs["engine-performance"],
        "engine-measure",
        "engine-implement",
        "engine-performance-review",
    )
    _performance(
        graphs["experiment-performance"],
        "experiment-measure",
        "experiment-implement",
        "experiment-performance-review",
    )
    _experiment(graphs["experiment"])
    print(
        "Build and performance loops, single delivery and the experiment review boundary: valid"
    )


if __name__ == "__main__":
    main()
