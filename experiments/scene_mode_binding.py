"""Fit the scalar Scene actor on two legal responses to a modal spell.

Run with `uv run python -m experiments.scene_mode_binding`. A training example
and its opposite binding share everything except the two edge endpoints and
the correct native action. Each minibatch contains both bindings at both
decisions. Native action indices serve only to look up supervised labels.
"""

import argparse
from collections import Counter
from collections.abc import Iterator
from dataclasses import dataclass, replace
from itertools import combinations
import json
from random import Random
import resource
from statistics import median
import sys
from time import perf_counter
from typing import Literal

from etude.report import Report, markdown_file
import torch
from torch import Tensor
from torch.nn import functional as F

from manabot.backends.torch.scene_policy import ScenePolicy
from manabot.scene.config import Encoder
from manabot.scene.input import SceneInput
from manabot.verify.scene_modes import (
    AZULA,
    EPIPHANY,
    ModalSpell,
    announce,
    choices,
    choose,
    pay,
)
from manabot.verify.text_observation import priority_root
from managym._managym import _Scene, _scene as observe

TRAIN = (
    "Gray Ogre",
    "Hill Giant",
    "Wind Drake",
    "Savannah Lions",
    "Hare Apparent",
    "Giant Spider",
    "Raging Goblin",
    "Quakestrider Ceratops",
)
HELD_OUT = (
    "Erudite Wizard",
    "Goblin Boarders",
    "Icewind Elemental",
    "Vampire Nighthawk",
    "Elvish Regrower",
)
type Decision = Literal["priority", "target"]


@dataclass(frozen=True)
class Example:
    spell: str
    decision: Decision
    scene: SceneInput[Tensor]
    action: int


def shuffle_scene(scene: SceneInput[Tensor], seed: int) -> SceneInput[Tensor]:
    """Reorder nodes and offered edges while preserving their joins."""
    rng = torch.Generator().manual_seed(seed)
    nodes = torch.randperm(len(scene.node_kind), generator=rng)
    offers = torch.randperm(len(scene.actions), generator=rng)
    node_index = nodes.argsort().to(scene.node_kind.device)
    edges = torch.arange(len(scene.edge_kind), device=node_index.device)
    edges[scene.offer_edges] = scene.offer_edges[offers]
    return replace(
        scene,
        text_node=node_index[scene.text_node],
        node_kind=scene.node_kind[nodes],
        node_count=scene.node_count[nodes],
        value_nodes=tuple(node_index[group] for group in scene.value_nodes),
        printed_text=scene.printed_text[nodes],
        edge_source=node_index[scene.edge_source[edges]],
        edge_target=node_index[scene.edge_target[edges]],
        edge_kind=scene.edge_kind[edges],
        edge_slot=scene.edge_slot[edges],
        edge_offered=scene.edge_offered[edges],
        edge_span=scene.edge_span[edges],
        edge_label=scene.edge_label[edges],
        edge_literal=scene.edge_literal[edges],
        viewer_player=int(node_index[scene.viewer_player]),
        turn=int(node_index[scene.turn]),
        actions=tuple(scene.actions[i] for i in offers.tolist()),
    )


def examples(
    policy: ScenePolicy, spell: ModalSpell, creatures: tuple[str, str], rng: Random
) -> Iterator[list[Example]]:
    env = priority_root(
        (spell.name, "Counterspell", "Unsummon"),
        spell.lands + creatures + ("Island",) * 2,
    )
    while "Pass priority" in choices(env):
        choose(env, "Pass priority")

    for attacker in creatures:
        branch = env.clone_env()
        for _ in creatures:
            attack, hold = choices(branch)
            assert attack.startswith("Attack with ") and hold.startswith(
                "Do not attack"
            )
            branch.step(0 if f"({attacker})" in attack else 1)
        announce(branch, spell)
        raw: list[tuple[Decision, _Scene, int, int]] = []
        # The two bindings see the same random permutation at each decision.
        priority_order, target_order = rng.getrandbits(63), rng.getrandbits(63)
        for first, second in (creatures, creatures[::-1]):
            game = branch.clone_env()
            choose(game, f"({first})")
            choose(game, f"({second})")
            pay(game)
            counter = first == attacker
            label = "(Counterspell)" if counter else "Pass priority"
            offers = choices(game)
            (action,) = (i for i, offer in enumerate(offers) if label in offer)
            raw.append(("priority", observe(game), priority_order, action))

            choose(game, "(Unsummon)")
            scene = observe(game)
            action = choose(game, f"({first})")
            raw.append(("target", scene, target_order, action))
        scenes = policy.prepare_many([native for _, native, _, _ in raw])
        yield [
            Example(spell.name, decision, shuffle_scene(scene, order), action)
            for scene, (decision, _, order, action) in zip(scenes, raw, strict=True)
        ]


def boards(
    policy: ScenePolicy, identities: tuple[str, ...], rng: Random
) -> list[list[Example]]:
    return [
        pair
        for creatures in combinations(identities, 2)
        for spell in (AZULA, EPIPHANY)
        for pair in examples(policy, spell, creatures, rng)
    ]


@dataclass(frozen=True)
class Arm:
    depth: int = 8
    encoder: Encoder = "transformer"


ARMS = {
    "baseline": Arm(),
    **{f"depth-{depth}": Arm(depth=depth) for depth in (3, 6, 12)},
    "gru": Arm(encoder="gru"),
    "separate-gru": Arm(encoder="separate-gru"),
}
SEEDS = (609, 612, 614)


@torch.no_grad()
def score(policy: ScenePolicy, pairs: list[list[Example]]) -> dict[str, dict[str, int]]:
    results: dict[str, Counter[str]] = {}
    for pair in pairs:
        scenes = [e.scene for e in pair]
        blanks = [replace(s, edge_span=torch.zeros_like(s.edge_span)) for s in scenes]
        decisions = policy.forward_many(scenes + blanks)
        for i, example in enumerate(pair):
            counts = results.setdefault(
                f"{example.spell} {example.decision}", Counter()
            )
            counts["total"] += 1
            for key, (logits, _) in (
                ("intact", decisions[i]),
                ("blank", decisions[i + len(pair)]),
            ):
                counts[key] += int(
                    example.scene.actions[int(logits.argmax())] == example.action
                )
    return dict(results)


def peak_mib() -> float:
    # getrusage reports bytes on macOS, KiB on Linux.
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (
        2**20 if sys.platform == "darwin" else 1024
    )


def run_seed(name: str, seed: int, device: str, fixture: bool) -> None:
    started = perf_counter()
    torch.manual_seed(seed)
    arm = ARMS[name]
    policy = ScenePolicy(depth=arm.depth, encoder=arm.encoder).to(device)
    rng = Random(seed)
    train = (
        list(examples(policy, EPIPHANY, TRAIN[:2], rng))
        if fixture
        else boards(policy, TRAIN, rng)
    )
    optimizer = torch.optim.AdamW(policy.parameters(), lr=0.002)
    for step in range(1 if fixture else 600):
        if step % len(train) == 0:
            rng.shuffle(train)
        pair = train[step % len(train)]
        optimizer.zero_grad()
        decisions = policy.forward_many([e.scene for e in pair])
        losses = [
            F.cross_entropy(
                logits,
                logits.new_tensor(e.scene.actions.index(e.action), dtype=torch.long),
            )
            for (logits, _), e in zip(decisions, pair, strict=True)
        ]
        torch.stack(losses).mean().backward()
        optimizer.step()
    if fixture:
        print(
            json.dumps(
                {"fixture_peak_mib": peak_mib(), "seconds": perf_counter() - started}
            ),
            flush=True,
        )
        return
    policy.eval()
    held = boards(policy, HELD_OUT, Random(610))
    training, held_out = score(policy, train), score(policy, held)
    # Time an ordinary scalar call. Construct its own compact program table.
    env = priority_root(
        (EPIPHANY.name, "Counterspell"),
        EPIPHANY.lands + TRAIN[:2] + ("Island", "Island"),
    )
    announce(env, EPIPHANY)
    for creature in TRAIN[:2]:
        choose(env, f"({creature})")
    pay(env)
    position = policy.prepare(observe(env))
    times = []
    with torch.no_grad():
        for _ in range(35):
            if device.startswith("cuda"):
                torch.cuda.synchronize()
            start = perf_counter()
            policy(position)
            if device.startswith("cuda"):
                torch.cuda.synchronize()
            times.append((perf_counter() - start) * 1000)
    print(
        json.dumps(
            {
                "arm": name,
                "seed": seed,
                "device": device,
                "training": training,
                "held_out": held_out,
                "forward_ms": median(times[5:]),
                "seconds": perf_counter() - started,
                "peak_mib": peak_mib(),
            }
        ),
        flush=True,
    )


def report() -> Report:
    return Report(
        title="Can Scene use a spell's mode at priority?",
        summary=(
            "Scene learned which creature a mode targeted, but only one contextual "
            "GRU seed reliably used that binding to counter or pass."
        ),
        tier="experiment",
        verdict="open",
        tags=("scene", "architecture", "mode-binding", "supervised-probe"),
        revisit=(
            "Verify that priority can read the bound target across seeds and unseen printings.",
        ),
        body=markdown_file("reports/scene_mode_binding.md"),
        evals=(),
        ml=(),
        perf=(),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm", choices=ARMS, nargs="+", default=list(ARMS))
    parser.add_argument(
        "--seed", type=int, choices=SEEDS, nargs="+", default=list(SEEDS)
    )
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--fixture", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    for name in args.arm:
        for seed in args.seed:
            run_seed(name, seed, args.device, args.fixture)


if __name__ == "__main__":
    main()
