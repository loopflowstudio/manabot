"""Read the scalar Scene's declared columns in directed game positions."""

from dataclasses import dataclass
from typing import Protocol, cast

import numpy as np
import torch
from torch import Tensor, nn

from manabot.backends.torch.scene_policy import ScenePolicy
from manabot.scene.input import ProgramTable, SceneInput
from manabot.scene.rows import PackedScenes, SceneRows
from manabot.semantic.learning import TOKEN_KINDS
from manabot.verify.scene_modes import choose, pay
from manabot.verify.text_observation import priority_root
import managym
from managym._managym import _Scene, _scene
from managym.decision import DecisionFrame
from managym.experience_projection import definition_names

type Word = tuple[int, int]


def tokens_in_program(table: ProgramTable[Tensor], row: int) -> Tensor:
    start, end = table.pool_offsets[row : row + 2].tolist()
    return table.pool_tokens[start:end]


def replace_packed(packed: PackedScenes, **tables: np.ndarray) -> PackedScenes:
    """Rebuild test fixtures with edited native tables."""
    return PackedScenes.from_tables(
        packed.handle.tables()
        | {name: table.tobytes() for name, table in tables.items()}
    )


def reordered_opt_rows(*, card_frames: bool = False) -> SceneRows:
    """Alternate two native buffers in post-cast, opening order."""
    env = priority_root(("Opt", "Unsummon"), ("Island", "Island", "Hill Giant"))
    opening = SceneRows.from_scene(_scene(env, card_frames=card_frames), 64)
    opening_offers = DecisionFrame.from_json(env.semantic_decision_frame_json()).offers
    opt = next(
        offer["id"]
        for offer in opening_offers
        if offer.get("public_commitment") == {"kind": "cast", "card": "Opt"}
    )
    env.step(opt)
    for offer in DecisionFrame.from_json(env.semantic_decision_frame_json()).offers:
        if offer["verb"] == "pay_cost":
            env.step(offer["id"])
            break
    after_cast = SceneRows.from_scene(_scene(env, card_frames=card_frames), 64)
    retained = SceneRows.concatenate((opening, after_cast))
    return retained.select(np.tile([1, 0], 8))


class Span(Protocol):
    text: int
    start: int
    end: int


class Edge(Protocol):
    kind: Word
    source: int
    target: int
    literal: list[Word]
    span: Span | None
    label: Word | None
    slot: int

    @property
    def offered(self) -> int | None: ...


class OfferedEdge(Edge, Protocol):
    @property
    def offered(self) -> int: ...


def word(kind: str, name: str) -> Word:
    if kind in ("NodeKind", "EventWord"):
        name = f"Scene::{kind}::{name}"
        kind = "variant"
    return TOKEN_KINDS[kind], managym.catalog_token_value(name)


def relation(edge: Edge, kind: str) -> bool:
    return edge.offered is None and edge.kind == word("variant", f"Edge::{kind}")


def answer(edge: Edge, label: str) -> bool:
    return relation(edge, "Answers") and edge.label == word("field", label)


def about(scene: _Scene) -> int:
    if scene.ask.holder == scene.turn:
        top = [
            edge.target
            for edge in scene.edges
            if edge.source == scene.turn and answer(edge, "target")
        ]
        if top:
            return top[0]
    return scene.ask.holder


def ask_text(scene: _Scene) -> list[Word]:
    span = scene.ask.span
    return scene.nodes[scene.ask.holder].programs[span.text][span.start : span.end]


def ask_terms(scene: _Scene) -> list[Word]:
    return ask_text(scene)[1:]


def offer_edges(scene: _Scene) -> list[OfferedEdge]:
    offers = [
        cast(OfferedEdge, edge) for edge in scene.edges if edge.offered is not None
    ]
    assert [edge.offered for edge in offers] == list(range(len(offers)))
    return offers


def focused_target(edge: Edge) -> int:
    assert edge.target != edge.source
    return edge.target


def amount_on(edge: Edge) -> int | None:
    return next(
        (value for kind, value in edge.literal if kind == TOKEN_KINDS["integer"]), None
    )


@dataclass(frozen=True)
class LiteralPart:
    word: Word | None
    text: list[Word]


BARE_TERMS = {word("variant", name) for name in ("Action::Decline", "Effect::Tap")} | {
    word("field", name)
    for name in ("counters_on_decline", "once_each_turn", "revealed")
}


def pile_members(scene: _Scene, offer: Edge) -> list[int]:
    return [
        edge.target
        for edge in scene.edges
        if edge.source == offer.target and answer(edge, "cards")
    ]


def literal_parts(edge: Edge) -> list[LiteralPart]:
    marker = word("field", "answer_term")
    separator = word("field", "next_answer_term")
    terms: list[list[Word]] = [[]]
    for token in edge.literal:
        if token == separator:
            terms.append([])
        else:
            terms[-1].append(token)
    return [
        LiteralPart(term[1], term[2:])
        if term and term[0] == marker
        else LiteralPart(term[0], [])
        if len(term) == 1
        and term[0][0] in (TOKEN_KINDS["field"], TOKEN_KINDS["variant"])
        and term[0] in BARE_TERMS
        else LiteralPart(None, term)
        for term in terms
    ]


class Node(Protocol):
    kind: Word
    values: list[int]


POOL_ZONE = int(managym.ZoneEnum.COMMAND) + 2


def object_in(node: Node, location: str) -> bool:
    if node.kind != word("NodeKind", "Object"):
        return False
    # The native Object columns start with the viewer-safe zone.
    zone = node.values[0]
    if location == "permanent":
        return zone == int(managym.ZoneEnum.BATTLEFIELD) + 1
    if location == "spell":
        return zone == int(managym.ZoneEnum.STACK) + 1
    if location == "pool":
        return zone == POOL_ZONE
    return zone not in (
        POOL_ZONE,
        int(managym.ZoneEnum.BATTLEFIELD) + 1,
        int(managym.ZoneEnum.STACK) + 1,
    )


def hand_counts(env: managym.Env, scene: _Scene) -> dict[str | None, float]:
    """A viewer's read of opposing hand mass, including unnamed backs."""
    names = definition_names(env)
    counts: dict[str | None, float] = {}
    for i, node in enumerate(scene.nodes):
        if not object_in(node, "card"):
            continue
        fields = columns(scene, i)
        if (
            fields["zone"] == int(managym.ZoneEnum.HAND) + 1
            and not fields["viewer_owns"]
        ):
            name = None if node.definition is None else names[node.definition]
            counts[name] = counts.get(name, 0) + node.count
    return counts


def columns(scene: _Scene, index: int) -> dict[str, int]:
    node = scene.nodes[index]
    schema = dict(scene.columns(scene.card_frames))[node.kind]
    return dict(zip((field[0] for field in schema), node.values, strict=True))


def mana_remaining(scene: _Scene) -> int:
    (balance,) = [
        program
        for index, node in enumerate(scene.nodes)
        if node.kind == word("NodeKind", "Player") and columns(scene, index)["payer"]
        for program in node.programs
        if program[:1] == [word("field", "remaining")]
    ]
    kind, amount = balance[balance.index(word("field", "mana_value")) + 1]
    assert kind == TOKEN_KINDS["integer"]
    return amount


def printing(names: dict[int, str], scene: _Scene, node: int) -> str:
    definition = scene.nodes[node].definition
    assert definition is not None
    return names[definition]


def resolve(env: managym.Env) -> None:
    pay(env)
    for _ in range(2):
        choose(env, "Pass priority")


def seeded_policy() -> ScenePolicy:
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(609)
        return ScenePolicy(32, 4).eval()


def enable_messages(policy: ScenePolicy) -> None:
    """Exercise learned edge paths with nonzero weights, without fitting the policy."""
    for block in policy.blocks:
        nn.init.xavier_uniform_(block.forward_message.weight)
        nn.init.xavier_uniform_(block.reverse_message.weight)


def read_priority(
    policy: ScenePolicy, position: SceneInput[Tensor], pending: int
) -> tuple[Tensor, Tensor, Tensor]:
    """Return turn, actor-diff, and critic features; verify head gradients at pending."""
    inputs: list[Tensor] = []
    prompts: list[Tensor] = []
    actor_inputs: list[Tensor] = []
    critic_inputs: list[Tensor] = []

    def capture_input(module: nn.Module, args: tuple[Tensor, ...]) -> None:
        inputs.append(args[0])

    def capture_prompt(
        module: nn.Module, args: tuple[Tensor, ...], output: Tensor
    ) -> None:
        prompts.append(output[position.turn].detach())

    def capture_actor(module: nn.Module, args: tuple[Tensor, ...]) -> None:
        actor_inputs.append(args[0].detach())

    def capture_critic(module: nn.Module, args: tuple[Tensor, ...]) -> None:
        critic_inputs.append(args[0].detach())

    with (
        policy.blocks[0].register_forward_pre_hook(capture_input),
        policy.norm.register_forward_hook(capture_prompt),
        policy.score.register_forward_pre_hook(capture_actor),
        policy.value.register_forward_pre_hook(capture_critic),
    ):
        logits, value = policy(position)
    counter_minus_pass = logits[0] - logits[1]
    for head in (counter_minus_pass, value):
        (gradient,) = torch.autograd.grad(
            head, inputs[0], retain_graph=head is counter_minus_pass
        )
        assert gradient[pending].norm() > 0
    counter, pass_priority = actor_inputs[0]
    return prompts[0], counter - pass_priority, critic_inputs[0]
