"""Fit the scalar Scene actor on two legal responses to a modal spell.

Run with `uv run python -m experiments.scene_mode_binding`. A training example
and its opposite binding share everything except the two arrow endpoints and
the correct native action. Each minibatch contains both bindings at both
decisions. Native action indices serve only to look up supervised labels.
"""

from collections import Counter
from collections.abc import Iterator
from dataclasses import dataclass, replace
from itertools import combinations
from random import Random
from typing import Literal

import torch
from torch import Tensor
from torch.nn import functional as F

from manabot.backends.torch.scene_policy import ScenePolicy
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
from managym._managym import _scene as observe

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
    """Renumber all physical object and offer joins. The prompt is the last row."""
    rng = torch.Generator().manual_seed(seed)
    n = len(scene.row_kind) - 1
    rows = torch.cat((torch.randperm(n, generator=rng), torch.tensor([n])))
    offers = torch.randperm(len(scene.actions), generator=rng)
    row_index, offer_index = rows.argsort(), offers.argsort()
    return replace(
        scene,
        text_row=row_index[scene.text_row],
        row_kind=scene.row_kind[rows],
        value_rows=tuple(row_index[group] for group in scene.value_rows),
        row_cards=scene.row_cards[rows],
        about=None if scene.about is None else int(row_index[scene.about]),
        arrow_source=row_index[scene.arrow_source],
        arrow_target=row_index[scene.arrow_target],
        focus_row=row_index[scene.focus_row],
        operand_offer=offer_index[scene.operand_offer],
        focus_offer=offer_index[scene.focus_offer],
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
        pair = []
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
            scene = shuffle_scene(policy.prepare(observe(game)), priority_order)
            pair.append(Example(spell.name, "priority", scene, action))

            choose(game, "(Unsummon)")
            scene = shuffle_scene(policy.prepare(observe(game)), target_order)
            action = choose(game, f"({first})")
            pair.append(Example(spell.name, "target", scene, action))
        yield pair


def boards(
    policy: ScenePolicy, identities: tuple[str, ...], rng: Random
) -> list[list[Example]]:
    return [
        pair
        for creatures in combinations(identities, 2)
        for spell in (AZULA, EPIPHANY)
        for pair in examples(policy, spell, creatures, rng)
    ]


@torch.no_grad()
def score(
    policy: ScenePolicy, pairs: list[list[Example]], seed: int, split: str
) -> None:
    results: Counter[tuple[str, Decision, str]] = Counter()
    for pair in pairs:
        for e in pair:
            scene = e.scene
            # Empty program is one row beyond the live GRU outputs.
            blank = replace(
                scene, arrow_text=torch.full_like(scene.arrow_text, scene.sizes[0])
            )
            results[e.spell, e.decision, "total"] += 1
            for label, variant in (("intact", scene), ("blank", blank)):
                logits, _ = policy(variant)
                results[e.spell, e.decision, label] += int(
                    variant.actions[int(logits.argmax())] == e.action
                )
    for spell in (AZULA, EPIPHANY):
        for decision in ("priority", "target"):
            print(
                seed,
                split,
                spell.name,
                decision,
                {
                    key: results[spell.name, decision, key]
                    for key in ("intact", "blank", "total")
                },
                flush=True,
            )


def run_seed(seed: int) -> None:
    torch.manual_seed(seed)
    policy = ScenePolicy(64, 4)
    rng = Random(seed)
    train = boards(policy, TRAIN, rng)
    optimizer = torch.optim.AdamW(policy.parameters(), lr=0.002)
    for step in range(600):
        if step % len(train) == 0:
            rng.shuffle(train)
        pair = train[step % len(train)]
        optimizer.zero_grad()
        losses = []
        for e in pair:
            logits, _ = policy(e.scene)
            losses.append(
                F.cross_entropy(logits, torch.tensor(e.scene.actions.index(e.action)))
            )
        loss = torch.stack(losses).mean()
        loss.backward()
        optimizer.step()
        if (step + 1) % 100 == 0:
            print(
                f"seed {seed}, step {step + 1}, paired loss {loss.item():.4f}",
                flush=True,
            )
    policy.eval()
    score(policy, train, seed, "training")
    score(policy, boards(policy, HELD_OUT, Random(610)), seed, "held-out")


def main() -> None:
    torch.set_num_threads(1)
    for seed in (609, 611, 612, 613, 614):
        run_seed(seed)


if __name__ == "__main__":
    main()
