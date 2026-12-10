"""Level-wise mirror search with batched leaves and chooser-relative backups.

Worlds have equal prior mass. Root offers share every world. Inside the tree,
a hero can optionally use one policy for all histories it cannot distinguish.
The acting opponent's retained prior supplies the likelihood of each branch.
"""

from collections import defaultdict
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
import json
from typing import Any

import numpy as np

from manabot.env.observation import step_buffers
import managym
from managym.decision import DecisionFrame, PublicCommitment
from managym.search import (
    DecisionFormat,
    FloatArray,
    regularized_update,
    truncated_action_slots,
    truncated_row_slots,
)


@dataclass
class Node:
    # Values always face the root viewer, including terminal and cutoff leaves.
    value: float
    actor: int | None
    prior: FloatArray | None
    children: list[int] = field(default_factory=list)
    history: int = 0
    reach: float = 1.0
    world: int = 0


@dataclass(frozen=True)
class Leaf:
    snapshot: managym.GameSnapshot
    prior: FloatArray  # Retained acting-view policy for the first continuation action.


@dataclass(frozen=True)
class MirrorTree:
    policy: FloatArray
    action_values: FloatArray
    commands: int  # Tree Commands only. The leaf evaluator owns rollout statistics.
    deepest_ply: int
    mean_leaf_ply: float
    # One effective number of sampled worlds per expanded hero information set.
    effective_worlds: tuple[float, ...]
    shared_sets: int
    truncated_decisions: int
    max_shared_prior_delta: float


def hero_policy_input(
    snapshot: managym.GameSnapshot,
    restore: managym.RestoreOptions,
    viewer: int,
    layout: managym.ObservationLayout | DecisionFormat,
    action_overflow: str,
) -> object:
    """The packed bytes the hero's policy reads at its own decision."""
    env = snapshot.restore(restore)
    if not isinstance(layout, managym.ObservationLayout):
        return layout.encode(env).tables()
    view = env.observation_for_player(viewer)
    return managym.encode_observation_batch([view], layout, action_overflow).tables()


def back_up(
    nodes: list[Node], members: list[int], viewer: int, alpha: float, beta: float
) -> None:
    """Use one reach-weighted policy, preserving each history's own return."""
    first = nodes[members[0]]
    p = first.prior
    assert p is not None
    support = np.flatnonzero(p)
    returns = np.array([[nodes[i].value for i in nodes[m].children] for m in members])
    reach = [nodes[m].reach for m in members]
    q = np.full_like(p, np.nan)
    q[support] = np.average(returns, axis=0, weights=reach)
    if first.actor != viewer:
        q = -q
    policy = regularized_update(
        p, q, np.full_like(q, 1 / len(q)), alpha=alpha, beta=beta
    )
    for m, value in zip(members, returns @ policy[support], strict=True):
        nodes[m].value = float(value)


def mirror_tree(
    worlds: Sequence[managym.GameSnapshot],
    prior: FloatArray,
    layout: managym.ObservationLayout | DecisionFormat,
    # Reads an `ObservationBatch`, or the format's `DecisionRows`.
    evaluate: Callable[[Any], tuple[list[FloatArray], np.ndarray]],
    interior: Callable[[FloatArray], FloatArray],
    *,
    budget: int | None,
    depth: int,
    seed: int,
    restore: managym.RestoreOptions,
    skip_trivial: bool,
    include_own: bool,
    check: Callable[[], None],
    action_overflow: str = "error",
    threads: int = 8,
    alpha: float = 0.02,
    beta: float = 1.0,
    pool_hero: bool = False,
    leaf_values: Callable[[list[Leaf]], Sequence[float]] | None = None,
) -> MirrorTree:
    """Expand aligned offers in each world and back up their mirror policies.

    A finite budget covers every root offer and then complete sibling groups.
    With pooled heroes, expand or cut each hero information set as one group.
    A depth-only tree uses budget=None. An optional batched leaf evaluator
    returns one signed outcome in each cutoff chooser's perspective.
    """
    if (
        not worlds
        or depth < 1
        or (budget is not None and budget < 1)
        or not len(prior)
        or not np.all(prior > 0)
    ):
        raise ValueError(
            "mirror tree requires worlds, positive limits and full retained root support"
        )
    viewer = worlds[0].acting_player
    if viewer not in (0, 1) or any(w.acting_player != viewer for w in worlds):
        raise ValueError("worlds must share one root chooser")

    nodes = [Node(0, viewer, prior, world=i) for i in range(len(worlds))]
    frontier = list(enumerate(worlds))
    rng = np.random.default_rng(seed)
    commands = deepest = leaf_depth_sum = 0
    leaves = len(worlds)
    cutoffs: dict[int, Leaf] = {}
    levels: list[list[list[int]]] = []
    effective_worlds: list[float] = []
    shared_sets = 0
    truncated_decisions = 0
    if isinstance(layout, managym.ObservationLayout):
        fused, decisions = layout, None
    else:
        fused, decisions = None, layout
    max_shared_prior_delta = 0.0

    for ply in range(1, depth + 1):
        check()
        if ply > 1 and budget is not None:
            rng.shuffle(frontier)
        # A cut must never give just one member of a hero set an improved policy.
        groups: dict[int, list[tuple[int, managym.GameSnapshot]]] = defaultdict(list)
        for index, snapshot in frontier:
            node = nodes[index]
            pooled = pool_hero and ply > 1 and node.actor == viewer
            groups[node.history if pooled else -index - 1].append((index, snapshot))

        edges: list[
            tuple[int, managym.GameSnapshot, int, int | PublicCommitment | None]
        ] = []
        expanded: list[list[int]] = []
        for group in groups.values():
            members = [index for index, _ in group]
            node = nodes[members[0]]
            weights = node.prior
            assert weights is not None
            actions = np.flatnonzero(weights)
            size = len(actions) * len(group)
            if ply > 1 and budget is not None and commands + len(edges) + size > budget:
                continue
            if ply > 1:
                expanded.append(members)
            if pool_hero and ply > 1 and node.actor == viewer:
                mass: dict[int, float] = defaultdict(float)
                reference = None
                for m, snapshot in group:
                    other = nodes[m].prior
                    if other is None or other.shape != weights.shape:
                        raise ValueError("pooled hero offers differ in length")
                    if not np.array_equal(other, weights):
                        delta = float(np.max(np.abs(other - weights)))
                        max_shared_prior_delta = max(max_shared_prior_delta, delta)
                        if not np.allclose(other, weights):
                            # The shared policy uses the first member's prior. A
                            # different batched forward can round the same input
                            # differently. Check what the hero actually observed.
                            if reference is None:
                                reference = hero_policy_input(
                                    group[0][1],
                                    restore,
                                    viewer,
                                    layout,
                                    action_overflow,
                                )
                            if (
                                hero_policy_input(
                                    snapshot, restore, viewer, layout, action_overflow
                                )
                                != reference
                            ):
                                raise ValueError("pooled hero policy inputs differ")
                    mass[nodes[m].world] += nodes[m].reach
                effective_worlds.append(
                    sum(mass.values()) ** 2 / sum(v * v for v in mass.values())
                )
                shared_sets += int(len(mass) > 1)

            for parent, snapshot in group:
                cutoffs.pop(parent, None)
                offers = None
                if pool_hero and node.actor != viewer and ply < depth:
                    # Only a public commitment may enter the hero's history.
                    offers = DecisionFrame.from_json(
                        snapshot.restore(restore).semantic_decision_frame_json()
                    ).offers
                for action in actions.tolist():
                    seen: int | PublicCommitment | None = None
                    if node.actor == viewer:
                        seen = action
                    elif (
                        offers is not None
                        and (commitment := offers[action].get("public_commitment"))
                        is not None
                    ):
                        seen = PublicCommitment.from_payload(commitment)
                    edges.append((parent, snapshot, action, seen))
            leaves += size - len(group)
            leaf_depth_sum += ply * size - (ply - 1) * len(group)
        if not edges:
            break
        levels.append(expanded)
        commands += len(edges)
        deepest = ply
        frontier = []
        histories: dict[
            tuple[int, int | PublicCommitment | None, str, str, str], int
        ] = {}
        can_expand = (budget is None or commands < budget) and ply < depth
        for start in range(0, len(edges), 256):
            check()
            chunk = edges[start : start + 256]
            n = len(chunk)
            vector = managym.VectorEnv(
                n,
                skip_trivial=skip_trivial,
                decision_memory_include_own=include_own,
                decision_events=fused is not None and fused.policy_history,
                threads=min(threads, n),
            )
            outcomes = step_buffers(n)
            if fused is not None:
                vector.set_observation_layout(outcomes, fused, action_overflow)
            else:
                decisions.register(vector, outcomes)
            vector.load_slots_into_buffers(
                [
                    managym.SlotLoad.snapshot(i, snapshot, restore)
                    for i, (_, snapshot, _, _) in enumerate(chunk)
                ]
            )
            vector.step_into_buffers([action for _, _, action, _ in chunk])
            check()
            if outcomes["truncated"].any():
                raise ValueError("tree branch truncated without an outcome")
            ended = outcomes["terminated"]
            actors = vector.current_agent_indices()
            snapshots = vector.snapshot_slots(
                [can_expand or leaf_values is not None or bool(done) for done in ended]
            )
            live = np.flatnonzero(ended == 0)
            by_slot: dict[int, tuple[FloatArray, float]] = {}
            if len(live):
                if decisions is not None:
                    alive = [not done for done in ended]
                    batch = decisions.read(vector, alive, action_overflow)
                    if action_overflow == "first-legal":
                        truncated_decisions += len(
                            truncated_row_slots(vector, batch, alive)
                        )
                else:
                    rows = vector.observation_rows()
                    if action_overflow == "first-legal":
                        truncated_decisions += len(
                            truncated_action_slots(
                                vector,
                                rows,
                                [not done for done in ended],
                                fused.limits.actions,
                            )
                        )
                    batch = rows[0][0]
                    if (
                        len(live) != n
                        or batch.batch_size != n
                        or any(
                            source is not batch or at != i
                            for i, (source, at) in enumerate(rows)
                        )
                    ):
                        batch = batch.gather([rows[i] for i in live])
                priors, values = evaluate(batch)
                check()
                if values.shape != (len(live),) or not np.all(np.abs(values) <= 1):
                    raise ValueError("tree needs one signed outcome per live chooser")
                for slot, weights, value, count in zip(
                    live, priors, values, batch.action_counts, strict=True
                ):
                    if weights.shape != (count,) or not np.all(weights > 0):
                        raise ValueError(
                            "tree evaluator must cover every retained offer"
                        )
                    by_slot[int(slot)] = weights, float(value)
            for slot, (parent, _, action, seen) in enumerate(chunk):
                ancestor = nodes[parent]
                index = len(nodes)
                ancestor.children.append(index)
                snapshot = snapshots[slot]
                if ended[slot]:
                    assert snapshot is not None
                    winner = snapshot.restore().winner_index()
                    value = 0 if winner is None else (1 if winner == viewer else -1)
                    nodes.append(Node(value, None, None))
                    continue
                weights, estimate = by_slot[slot]
                actor = actors[slot]
                child = Node(
                    estimate if actor == viewer else -estimate,
                    actor,
                    interior(weights) if can_expand else None,
                )
                nodes.append(child)
                if leaf_values is not None:
                    assert snapshot is not None
                    cutoffs[index] = Leaf(snapshot, weights)
                if can_expand:
                    assert snapshot is not None
                    frontier.append((index, snapshot))
                    if pool_hero:
                        branch = snapshot.restore(restore)
                        view = branch.observation_for_player(viewer)
                        # The semantic offers bind actions in order. Exclude the
                        # frame revision and every opponent-private decision frame.
                        legal = ""
                        if actor == viewer:
                            frame = DecisionFrame.from_json(
                                branch.semantic_decision_frame_json()
                            )
                            legal = json.dumps(
                                frame.offers, sort_keys=True, separators=(",", ":")
                            )
                        # Continuations carry visible facts such as which player
                        # kept during a mulligan. The board JSON omits them.
                        key = (
                            ancestor.history,
                            seen,
                            view.toJSON(),
                            view.continuation_json(),
                            legal,
                        )
                        child.history = histories.setdefault(key, len(histories))
                        assert ancestor.prior is not None
                        child.world = ancestor.world
                        child.reach = ancestor.reach * (
                            ancestor.prior[action] if ancestor.actor != viewer else 1.0
                        )
        if not frontier:
            break

    if leaf_values is not None and cutoffs:
        check()
        values = leaf_values(list(cutoffs.values()))
        check()
        for index, value in zip(cutoffs, values, strict=True):
            if not -1 <= value <= 1:
                raise ValueError("leaf evaluator must return signed outcomes")
            nodes[index].value = value if nodes[index].actor == viewer else -value
    for level in reversed(levels):
        for members in level:
            back_up(nodes, members, viewer, alpha, beta)
    q = np.mean(
        [[nodes[i].value for i in root.children] for root in nodes[: len(worlds)]],
        axis=0,
    )
    policy = regularized_update(
        prior, q, np.full_like(q, 1 / len(q)), alpha=alpha, beta=beta
    )
    return MirrorTree(
        policy,
        q,
        commands,
        deepest,
        leaf_depth_sum / leaves,
        tuple(effective_worlds),
        shared_sets,
        truncated_decisions,
        max_shared_prior_delta,
    )
