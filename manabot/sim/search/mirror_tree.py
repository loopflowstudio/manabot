"""Level-wise magnetic-mirror search on a batch of equally weighted physical worlds.

Every world supplies a value for every root offer. Interior policies can prune
their own offers. Each expanded chooser backs up its mirror policy's expected
signed outcome. At the root we pool action values across worlds before the
policy update, so the live chooser cannot condition its move on the hidden deal.
"""

from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np

from manabot.env.observation import step_buffers
import managym
from managym.search import FloatArray, regularized_update


@dataclass
class Node:
    # Values always face the root viewer, including terminal and cutoff leaves.
    value: float
    actor: int | None
    prior: FloatArray | None
    children: list[int]


@dataclass(frozen=True)
class MirrorTree:
    policy: FloatArray
    action_values: FloatArray
    commands: int
    deepest_ply: int
    mean_leaf_ply: float


def mirror_tree(
    worlds: Sequence[managym.GameSnapshot],
    prior: FloatArray,
    layout: managym.ObservationLayout,
    evaluate: Callable[[managym.ObservationBatch], tuple[list[FloatArray], np.ndarray]],
    interior: Callable[[FloatArray], FloatArray],
    *,
    budget: int,
    depth: int,
    seed: int,
    restore: managym.RestoreOptions,
    skip_trivial: bool,
    include_own: bool,
    check: Callable[[], None],
    alpha: float = 0.02,
    beta: float = 1.0,
) -> MirrorTree:
    """Expand complete sibling groups to a Command budget, always covering the root.

    When a whole level cannot fit, shuffle its nodes with the decision seed
    and spend the balance on complete groups that fit. Other nodes keep their
    acting-view critic value. The evaluator returns full legal priors and one
    signed outcome per live row. The interior rule returns normalized weights
    in the same offer order, with zeros for pruned actions.
    """
    if not worlds or depth < 1 or budget < 1 or not len(prior) or not np.all(prior > 0):
        raise ValueError(
            "mirror tree requires worlds, positive limits and full root support"
        )
    viewer = worlds[0].acting_player
    if viewer not in (0, 1) or any(w.acting_player != viewer for w in worlds):
        raise ValueError("worlds must share one root chooser")

    nodes = [Node(0, viewer, prior, []) for _ in worlds]
    frontier = list(enumerate(worlds))
    rng = np.random.default_rng(seed)
    commands = deepest = leaf_depth_sum = 0
    leaves = len(worlds)
    for ply in range(1, depth + 1):
        check()
        edges: list[tuple[int, managym.GameSnapshot, int]] = []
        if ply > 1:
            rng.shuffle(frontier)
        for parent, snapshot in frontier:
            weights = nodes[parent].prior
            assert weights is not None
            actions = np.flatnonzero(weights)
            if ply > 1 and commands + len(edges) + len(actions) > budget:
                continue
            edges.extend((parent, snapshot, int(action)) for action in actions)
            leaves += len(actions) - 1
            leaf_depth_sum += ply * len(actions) - (ply - 1)
        if not edges:
            break
        commands += len(edges)
        deepest = ply
        frontier = []
        can_expand = commands < budget and ply < depth
        for start in range(0, len(edges), 256):
            check()
            chunk = edges[start : start + 256]
            n = len(chunk)
            vector = managym.VectorEnv(
                n,
                skip_trivial=skip_trivial,
                decision_memory_include_own=include_own,
                decision_events=layout.policy_history,
                threads=min(8, n),
            )
            outcomes = step_buffers(n)
            vector.set_observation_layout(outcomes, layout)
            vector.load_slots_into_buffers(
                [
                    managym.SlotLoad.snapshot(i, snapshot, restore)
                    for i, (_, snapshot, _) in enumerate(chunk)
                ]
            )
            vector.step_into_buffers([action for _, _, action in chunk])
            check()
            if outcomes["truncated"].any():
                raise ValueError("tree branch truncated without an outcome")
            ended = outcomes["terminated"]
            actors = vector.current_agent_indices()
            snapshots = vector.snapshot_slots(
                [can_expand or bool(done) for done in ended]
            )
            live = np.flatnonzero(ended == 0)
            by_slot: dict[int, tuple[FloatArray, float]] = {}
            if len(live):
                rows = vector.observation_rows()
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
                        raise ValueError("tree evaluator must cover every legal offer")
                    by_slot[int(slot)] = weights, float(value)
            for slot, (parent, _, _) in enumerate(chunk):
                index = len(nodes)
                nodes[parent].children.append(index)
                snapshot = snapshots[slot]
                if ended[slot]:
                    assert snapshot is not None
                    winner = snapshot.restore().winner_index()
                    value = 0 if winner is None else (1 if winner == viewer else -1)
                    nodes.append(Node(value, None, None, []))
                else:
                    weights, estimate = by_slot[slot]
                    actor = actors[slot]
                    nodes.append(
                        Node(
                            estimate if actor == viewer else -estimate,
                            actor,
                            interior(weights) if can_expand else None,
                            [],
                        )
                    )
                    if can_expand:
                        assert snapshot is not None
                        frontier.append((index, snapshot))
        if not frontier:
            break

    for node in reversed(nodes[len(worlds) :]):
        if node.children:
            assert node.prior is not None
            support = np.flatnonzero(node.prior)
            child_values = np.array([nodes[i].value for i in node.children])
            q = np.full_like(node.prior, np.nan)
            q[support] = child_values if node.actor == viewer else -child_values
            policy = regularized_update(
                node.prior, q, np.full_like(q, 1 / len(q)), alpha=alpha, beta=beta
            )
            node.value = float(policy[support] @ child_values)
    q = np.mean(
        [[nodes[i].value for i in root.children] for root in nodes[: len(worlds)]],
        axis=0,
    )
    policy = regularized_update(
        prior, q, np.full_like(q, 1 / len(q)), alpha=alpha, beta=beta
    )
    return MirrorTree(policy, q, commands, deepest, leaf_depth_sum / leaves)
