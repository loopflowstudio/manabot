from dataclasses import replace
import json
from types import SimpleNamespace

import numpy as np
import pytest

from experiments.search_u1868_meta import first_divergence
from manabot.eval.root_attribution import attribute_root
from manabot.eval.search_benchmark import (
    DecisionContext,
    SearchArm,
    flat_mirror_choice,
    raw_choice,
)
from manabot.sim.search.decision_bucket import SEARCH_GATES, classify_decision
from manabot.sim.search.flat_mirror import RootEvidence, flat_mirror
import managym
from managym.decision import DecisionFrame
from managym.enums import (
    ActionEnum as Action,
    ActionSpaceEnum as Space,
    PhaseEnum as Phase,
)
from managym.search import physical_search_worlds, sample_search_target
from tests.env.test_game_snapshot import setup


def observation(
    space=Space.PRIORITY,
    phase=Phase.PRECOMBAT_MAIN,
    *,
    turn=5,
    stack=0,
    action=Action.PRIORITY_PASS_PRIORITY,
    continuation=(),
    **fields,
):
    offer = SimpleNamespace(
        **{
            "action_type": action,
            "pays_directly": False,
            "is_mana_ability": False,
            "announces_x": False,
            "division_amount": None,
            **fields,
        }
    )
    return SimpleNamespace(
        turn=SimpleNamespace(turn_number=turn, phase=phase, step=3),
        action_space=SimpleNamespace(action_space_type=space, actions=[offer, offer]),
        stack_objects=[object()] * stack,
        agent=SimpleNamespace(player_index=0),
        continuation=continuation,
    )


@pytest.mark.parametrize(
    ("obs", "kind"),
    [
        (observation(turn=0), "mulligan_other"),
        (
            observation(
                continuation=[SimpleNamespace(kind=15, controller=0, decision=1)]
            ),
            "mulligan_other",
        ),
        (observation(Space.DECLARE_ATTACKER), "combat"),
        (observation(Space.DECLARE_BLOCKER), "combat"),
        (observation(phase=Phase.COMBAT), "combat"),
        (observation(phase=Phase.COMBAT, stack=1), "stack_response"),
        (observation(phase=Phase.POSTCOMBAT_MAIN), "main_sequencing"),
        (observation(Space.CHOOSE_TARGET, stack=1), "targeting_modes"),
        (observation(Space.MODAL), "targeting_modes"),
        (observation(Space.ORDER_TRIGGERS), "targeting_modes"),
        (observation(announces_x=True), "targeting_modes"),
        (observation(division_amount=0), "targeting_modes"),
        (observation(Space.WATERBEND), "mana_payment"),
        (
            observation(Space.LOOK_AND_SELECT, action=Action.TAP_FOR_COST),
            "mana_payment",
        ),
        (observation(Space.PAY_OR_NOT, pays_directly=True), "mana_payment"),
        (observation(is_mana_ability=True), "mana_payment"),
        (
            observation(
                Space.LOOK_AND_SELECT,
                continuation=[SimpleNamespace(kind=6, decision=2)],
            ),
            "mana_payment",
        ),
        (
            observation(
                Space.MODAL, continuation=[SimpleNamespace(kind=6, decision=31)]
            ),
            "mana_payment",
        ),
        (
            observation(
                Space.MODAL,
                continuation=[
                    SimpleNamespace(kind=6, decision=1),
                    SimpleNamespace(kind=6, decision=3, parent=0),
                ],
            ),
            "mana_payment",
        ),
        (
            observation(
                Space.MODAL,
                continuation=[SimpleNamespace(kind=6, decision=3, parent=None)],
            ),
            "targeting_modes",
        ),
        (observation(Space.PAY_OR_NOT, action=Action.PAY_COST), "mulligan_other"),
        (observation(Space.SCRY), "mulligan_other"),
    ],
)
def test_viewer_decision_buckets(obs, kind):
    assert classify_decision(obs).decision_kind == kind


@pytest.mark.parametrize(
    ("turn", "full_turn", "phase"),
    [
        (0, 0, "mulligan"),
        (6, 3, "early"),
        (7, 4, "mid"),
        (12, 6, "mid"),
        (13, 7, "late"),
    ],
)
def test_turn_buckets(turn, full_turn, phase):
    bucket = classify_decision(observation(turn=turn))
    assert (bucket.full_turn, bucket.turn_phase) == (full_turn, phase)
    assert SEARCH_GATES["t4_plus"](bucket) == (full_turn >= 4)


def test_gate_uses_common_raw_draw_without_sampling_worlds():
    def draw(_):
        pytest.fail("a gated root drew worlds")

    bucket = classify_decision(
        observation(Space.WATERBEND), retained_offers=2, max_prior=0.6
    )
    prior = np.array([0.6, 0.4])
    seed = next(
        seed for seed in range(100) if sample_search_target(prior, seed=seed) == 1
    )
    ctx = DecisionContext(None, None, 0, prior, (), seed, 0, draw, "error", 1, bucket)
    arm = SearchArm(algorithm="flat_mirror", params={"worlds": 32})
    choice = flat_mirror_choice(ctx, arm)
    assert choice.skipped and choice.reason == "gate-skip" and choice.evidence is None
    assert choice.action == raw_choice(ctx, SearchArm(algorithm="raw")).action == 1
    assert (
        raw_choice(ctx, SearchArm(algorithm="raw", params={"greedy": True})).action == 0
    )
    with pytest.raises(ValueError, match="requires a decision bucket"):
        flat_mirror_choice(replace(ctx, bucket=None), arm)
    with pytest.raises(ValueError, match="set only one"):
        flat_mirror_choice(ctx, arm.model_copy(update={"budget": 96}))
    with pytest.raises(ValueError, match="rollout_mana_payment"):
        flat_mirror_choice(
            ctx,
            arm.model_copy(
                update={"params": {**arm.params, "rollout_mana_payment": True}}
            ),
        )


def test_fixed_worlds_and_total_rollouts_share_the_native_world_prefix():
    from manabot.env.match import Match
    from manabot.env.observation import ObservationSpace

    env = managym.Env(seed=123)
    env.reset(Match().to_rust())
    frame = DecisionFrame.from_json(env.semantic_decision_frame_json())
    prior = np.full(len(frame.offers), 1 / len(frame.offers))
    layout = ObservationSpace().layout
    requested = []

    def draw(count):
        from itertools import islice

        samples = physical_search_worlds(
            env,
            frame,
            env.semantic_viewer_state_hash(frame.actor),
            seed=3,
            check=lambda: None,
        )
        prefix = tuple(islice(samples, count))
        requested.append(tuple(world.branch_seeds for world in prefix))
        return prefix

    def forward(batch):
        logits = np.zeros((batch.batch_size, max(batch.action_counts)))
        return logits, np.full(batch.batch_size, 0.25)

    def choose(**allocation):
        return flat_mirror(
            prior,
            draw,
            forward,
            layout,
            gate="none",
            root_floor=0.01,
            depth=1,
            seed=3,
            check=lambda: None,
            beta=0.05,
            threads=1,
            **allocation,
        )

    capped = choose(budget=2 * len(prior))
    fixed = choose(worlds=2)
    wider = choose(worlds=3)
    assert capped == fixed
    assert requested[0] == requested[1] == requested[2][:2]
    assert wider.root_branches == 3 * len(prior)
    assert wider.evidence is not None and wider.evidence.leaf_turns is not None
    evidence = RootEvidence(**json.loads(json.dumps(vars(wider.evidence))))
    attributed = attribute_root(evidence, worlds=3, beta=0.05, seed=3)
    assert attributed.action == wider.action
    assert choose(worlds=1).evidence.q_odd is None


@pytest.mark.parametrize(("turns", "cap"), [(1, 48), (2, 64), (2, 1)])
def test_turn_boundary_stops_each_branch_at_its_first_eligible_leaf(turns, cap):
    from itertools import islice

    from manabot.env.observation import ObservationSpace

    engine = managym.Env(seed=42)
    obs, _ = engine.reset(setup("open"))
    frame = DecisionFrame.from_json(engine.semantic_decision_frame_json())
    bucket = classify_decision(obs)
    count = len(frame.offers)
    prior = np.full(count, 1 / count)
    worlds = tuple(
        islice(
            physical_search_worlds(
                engine,
                frame,
                engine.semantic_viewer_state_hash(frame.actor),
                seed=7,
                check=lambda: None,
            ),
            2,
        )
    )

    def forward(batch):
        return np.zeros((batch.batch_size, max(batch.action_counts))), np.full(
            batch.batch_size, 0.25
        )

    evaluator = SimpleNamespace(prepare=lambda batch: batch, forward=forward)
    ctx = DecisionContext(
        evaluator,
        ObservationSpace().layout,
        frame.actor,
        prior,
        frame.offers,
        7,
        float("inf"),
        lambda n: worlds[:n],
        "error",
        1,
        bucket,
    )
    arm = SearchArm(
        algorithm="flat_mirror",
        params={
            "worlds": 2,
            "depth": cap,
            "turns": turns,
            "rollout_mana_payment": None,
        },
    )
    choice = flat_mirror_choice(ctx, arm)
    target = obs.turn.turn_number + turns
    plies, leaves, q = [], [], []
    for world in worlds:
        world_values = []
        for action, seed in enumerate(world.branch_seeds):
            branch = world.snapshot.restore(managym.RestoreOptions._rollout())
            rng = np.random.default_rng(seed)
            for ply in range(1, cap + 1):
                leaf, _, terminal, truncated, _ = branch.step(action)
                assert not truncated and not terminal
                turn = leaf.turn.turn_number
                if turn >= target or ply == cap:
                    plies.append(ply)
                    leaves.append(turn)
                    world_values.append(
                        0.25 if branch.current_agent_index() == frame.actor else -0.25
                    )
                    break
                offers = branch.action_count()
                action = int(rng.choice(offers, p=np.full(offers, 1 / offers)))
        q.append(tuple(world_values))

    assert choice.evidence is not None
    assert choice.commands == sum(plies)
    assert choice.depth == max(plies)
    assert choice.mean_leaf_ply == pytest.approx(np.mean(plies))
    assert choice.evidence.leaf_turns == pytest.approx(np.mean(leaves))
    assert (choice.evidence.q_even, choice.evidence.q_odd) == tuple(q)
    if cap > 1:
        assert min(plies) < max(plies) < cap
        assert min(leaves) >= target
    else:
        assert max(leaves) < target
    assert engine.snapshot().metadata().turn == bucket.turn_number


def test_held_out_lift_removes_the_wide_root_selection_bias():
    rng = np.random.default_rng(738)
    sampled_lifts = []
    held_out_lifts = []
    width = 12
    for seed, even in enumerate(rng.uniform(-1, 1, size=(32, width))):
        for odd in (noise := rng.uniform(-1, 1, size=width), -noise):
            evidence = RootEvidence(
                tuple(range(width)),
                (1 / width,) * width,
                tuple(even),
                tuple(odd),
                0.0,
                3.0,
            )
            result = attribute_root(evidence, worlds=2, beta=0.02, seed=seed)
            held_out_lifts.append(result.q_lift)
            raw = sample_search_target(np.asarray(evidence.prior), seed=seed)
            selected = evidence.select(even, beta=0.02, seed=seed)
            sampled_lifts.append(even[selected] - even[raw])
    assert np.mean(held_out_lifts) == pytest.approx(0, abs=1e-12)
    assert np.mean(sampled_lifts) > 0.5


def test_below_floor_raw_draw_does_not_acquire_a_rollout_value():
    evidence = RootEvidence(
        (1, 2), (0.009, 0.5, 0.491), (0.9, -0.75), (-0.1, 0.6), 0.0, 4.0
    )
    seed = next(
        seed
        for seed in range(1000)
        if sample_search_target(np.asarray(evidence.prior), seed=seed) == 0
    )
    result = attribute_root(evidence, worlds=2, beta=0.02, seed=seed)
    assert result.override and result.q_lift is None
    assert result.split_agreement is False


def test_first_divergence_uses_command_identity_within_the_common_prefix():
    early = {
        "seat": 0,
        "offer_id": "13",
        "turn_phase": "early",
        "decision_kind": "main_sequencing",
    }
    combat = {
        "seat": 0,
        "offer_id": "44",
        "turn_phase": "mid",
        "decision_kind": "combat",
    }
    raw_combat = {**combat, "offer_id": "45"}
    assert first_divergence((early, combat), (early, raw_combat)) == ("mid", "combat")
