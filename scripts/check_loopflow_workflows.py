"""Compile repository workflows with the installed lf CLI without launching work.

The CLI owns syntax and discovery. These checks cover the repository's delivery,
iteration and experiment boundaries over that compiled representation.
"""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
from typing import Literal

from pydantic import BaseModel, Field


class Route(BaseModel):
    name: str
    steps: list[Step]


class Step(BaseModel):
    key: int
    id: str | None = None
    label: str
    kind: Literal["skill", "op", "xor"]
    interactive: bool
    returns_to: int | None = None
    paths: list[Route] = Field(default_factory=list)


class Compiled(BaseModel):
    steps: list[Step]


class Graph(BaseModel):
    compiled: Compiled
    unavailable: str | None = None


class Definition(BaseModel):
    name: str


def _lf(*args: str) -> str:
    return subprocess.check_output(["lf", *args, "--json"], text=True)


def _flatten(steps: list[Step]) -> list[Step]:
    flattened: list[Step] = []
    for step in steps:
        flattened.append(step)
        for path in step.paths:
            flattened.extend(_flatten(path.steps))
    return flattened


def _one(steps: list[Step], label: str) -> Step:
    matches = [step for step in steps if step.label == label]
    assert len(matches) == 1, f"Expected one {label}, got {len(matches)}"
    return matches[0]


def _delivery(
    steps: list[Step],
    target: int,
    *,
    review: str = "ship-review",
) -> None:
    boundary = [
        _one(steps, label) for label in ("review-and-publish", review, "land")
    ]
    positions = [steps.index(step) for step in boundary]
    assert positions == sorted(positions), "Delivery boundaries changed order"
    gate_review = boundary[1]
    assert gate_review.interactive and gate_review.returns_to == target, (
        gate_review.label
    )
    assert not any(step.label == "verify" for step in steps), "verify was removed"


def _compile_graphs(root: Path) -> dict[str, list[Step]]:
    """Let lf resolve composition, then check every discovered node/reference."""
    skills = {
        Definition.model_validate(value).name
        for value in json.loads(_lf("list", "skill"))
    }
    discovered = {
        Definition.model_validate(value).name
        for value in json.loads(_lf("graph", "list"))
    }
    graphs: dict[str, list[Step]] = {}
    for path in sorted((root / ".lf/graphs").glob("*.yaml")):
        assert path.stem in discovered, f"Undiscovered graph: {path.stem}"
        graph = Graph.model_validate_json(_lf("graph", "show", path.stem))
        assert graph.unavailable is None, graph.unavailable
        steps = _flatten(graph.compiled.steps)
        keys = {step.key for step in steps}
        assert len(keys) == len(steps), f"Duplicate node keys in {path.stem}"
        for step in steps:
            if step.kind in ("skill", "xor"):
                assert step.label in skills, f"Missing skill {step.label}"
            if step.returns_to is not None:
                assert step.returns_to in keys and step.returns_to < step.key
        graphs[path.stem] = graph.compiled.steps
        print(f"{path.stem}: compiled; {len(steps)} nodes; all skills resolve")
    return graphs


def _phase(
    steps: list[Step],
    start: int,
    plan: str,
    review: str,
    *,
    worker: str = "implement",
    decider: str | None = None,
) -> int:
    """Check one sliced build/review phase; return the index after it.

    The plan step cuts the work into slices. Sync runs before the worker so
    the worker decides the slice loop directly, and the outer decider (review,
    or a following step such as realign) decides whether to return to
    implementation or advance.
    """
    final = decider or review
    expected = (
        [plan, "sync", worker, review, decider]
        if decider
        else [plan, "sync", worker, review]
    )
    end = [step.label for step in steps].index(final, start)
    phase = steps[start : end + 1]
    assert [step.label for step in phase] == expected, phase
    sync, build, outer = phase[1], phase[2], phase[-1]
    assert build.returns_to == sync.key, f"{worker} decides the slice loop"
    assert outer.returns_to == sync.key, f"{final} decides the phase"
    assert not any(step.interactive for step in phase), f"{plan} phase is headless"
    return end + 1


def _coverage(coverage: list[Step]) -> None:
    """Check the two-pass coverage graph: sliced build/review, then card-perf xor."""
    position = _phase(
        coverage,
        0,
        "card-batch",
        "card-review",
        worker="card-implement",
    )
    perf = coverage[position]
    assert perf.label == "card-perf" and perf.kind == "xor", perf
    routes = {path.name: path.steps for path in perf.paths}
    assert set(routes) == {"clean", "optimize"}, routes.keys()
    assert routes["clean"] == [], "clean path exits directly to compress"
    opt = routes["optimize"]
    assert (
        _phase(
            opt,
            0,
            "engine-measure",
            "engine-performance-review",
            worker="engine-implement",
        )
        == len(opt)
    )
    assert coverage[position + 1].label == "compress"
    assert coverage[position + 2].label == "review-and-publish"
    assert coverage[position + 3].label == "ship-review"
    _delivery(coverage, coverage[0].key, review="ship-review")


def _experiment(experiment: list[Step]) -> None:
    """Design, then loop(run, report, review-and-publish, review), then deliver to main."""
    assert [step.label for step in experiment[:5]] == [
        "experiment-design",
        "experiment-run",
        "experiment-report",
        "review-and-publish",
        "experiment-review",
    ], experiment
    interactive = [step for step in _flatten(experiment) if step.interactive]
    assert interactive == [experiment[4]]
    _delivery(experiment, experiment[1].key, review="experiment-review")


def _performance(
    steps: list[Step],
    measure: str,
    review: str,
    *,
    worker: str = "implement",
) -> None:
    """Check the optimization loop, final compress, and ship-review delivery."""
    position = _phase(steps, 0, measure, review, worker=worker)
    assert steps[position].label == "compress"
    assert steps[position + 1].label == "review-and-publish"
    assert steps[position + 2].label == "ship-review"
    _delivery(steps, _one(steps, measure).key, review="ship-review")


def _academy(academy: list[Step]) -> None:
    """Check the Academy feature fork: interactive explore, plan, academy-implement loop, qa, deliver."""
    assert academy[0].label == "explore" and academy[0].interactive
    write_docs_idx = [step.label for step in academy].index("write-docs")
    plan_labels = [step.label for step in academy[1 : write_docs_idx + 1]]
    assert plan_labels in (
        ["kickoff", "concept-review", "write-docs"],
        ["kickoff", "concept-review", "realign", "write-docs"],
    ), plan_labels
    position = _phase(
        academy,
        write_docs_idx,
        "write-docs",
        "concept-review",
        worker="academy-implement",
    )
    assert [step.label for step in academy[position : position + 4]] == [
        "compress",
        "qa",
        "review-and-publish",
        "ship-review",
    ]
    _delivery(academy, academy[write_docs_idx + 1].key, review="ship-review")


def _ml_research(ml_research: list[Step]) -> None:
    """Check the ML research code fork: kickoff/ml-review plan, ml-implement loop, deliver."""
    assert [step.label for step in ml_research[:3]] == [
        "kickoff",
        "ml-review",
        "write-docs",
    ]
    position = _phase(
        ml_research,
        2,
        "write-docs",
        "ml-review",
        worker="ml-implement",
    )
    assert [step.label for step in ml_research[position : position + 3]] == [
        "compress",
        "review-and-publish",
        "ship-review",
    ]
    _delivery(ml_research, ml_research[3].key, review="ship-review")


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    assert Path.cwd() == root, "Run from the repository root"
    graphs = _compile_graphs(root)
    _academy(graphs["academy"])
    _coverage(graphs["coverage"])
    _ml_research(graphs["ml-research"])
    _performance(
        graphs["engine-performance"],
        "engine-measure",
        "engine-performance-review",
        worker="engine-implement",
    )
    _performance(
        graphs["experiment-performance"],
        "experiment-measure",
        "experiment-performance-review",
        worker="experiment-implement",
    )
    _experiment(graphs["experiment"])
    print(
        "Coverage/performance loops, single delivery and the experiment review boundary: valid"
    )


if __name__ == "__main__":
    main()
