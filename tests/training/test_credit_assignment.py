"""Hand-calculated credit through production routing, packing and move losses.

Only the game sequence and policy are controlled. Collection, likelihood
recording, target construction, selection and optimizer loss are production code.
Each marker is a distinct acting-viewer observation, never a hidden-state input.
"""

from collections.abc import Iterator
import json
from typing import Literal

import numpy as np
import pytest
import torch
from torch import Tensor

import manabot.backends.torch as torch_backend
from manabot.backends.torch.collection import (
    CollectionSession as TorchCollectionSession,
)
from manabot.backends.torch.learner import Learner
from manabot.backends.torch.policy import ActorCritic
from manabot.backends.torch.rollout import AdmittedRollout
from manabot.env.match import Match, Reward
from manabot.env.observation import ObservationSpace, encode_policy_batch
from manabot.eval.behaviour import CastTiming, Play
from manabot.infra.config import ModelConfig, RewardConfig
from manabot.policy.prepare import Prepared
from manabot.policy.spans import BatchRow, ObservationSelection
from manabot.training.learning import BatchClosure, DampedPolicyLearning, Kickstart
from manabot.training.rollout.actions import ActionRows, PackedActions
from manabot.training.rollout.collection import (
    Collector,
    RolloutBatch,
    close_collector,
    collect,
    collect_pair,
    open_collector,
)
from manabot.training.update_metrics import metric_row
from manabot.training.updates.damped_policy import update_damped_iteration
from manabot.training.updates.selection import select_sources, source_diagnostics
from manabot.training.updates.targets import compute_batch_targets
import managym
from managym import SlotLoad
from managym.enums import (
    ActionEnum as Action,
    ActionSpaceEnum as Space,
    PhaseEnum as Phase,
)
from managym.replay import RecordedDecision
from tests.fixtures.rollout_arrays import trajectory_field, trajectory_rows
from tests.fixtures.scripted_decisions import marked_rows

Kind = Literal["scalar", "categorical_wdl"]
Seats = Literal["one", "both"]

# Predictions are intentionally asymmetric: opposing players need not predict
# complementary outcomes. Credit must use the acting player's own prediction.
DISTRIBUTIONS = {
    0: [0.2, 0.4, 0.4],
    1: [0.5, 0.2, 0.3],
    2: [0.6, 0.2, 0.2],
    3: [0.1, 0.4, 0.5],
    4: [0.1, 0.2, 0.7],
    10: [0.2, 0.5, 0.3],
    11: [0.7, 0.2, 0.1],
    12: [0.2, 0.3, 0.5],
}
# lambda_pi=.5. E.g. A3=-1-.4=-1.4; A1=.4+.2-.7=-.1;
# A0=-.2-.2-.05=-.45. Opponent 2->4 instead has A2=.6+.4+.2=1.2.
ADVANTAGES = {0: -0.45, 1: -0.1, 3: -1.4, 2: 1.2, 4: 0.4, 11: -0.4, 10: 0.55, 12: 0.7}
# lambda_v=.8. These are expanded outcome mixtures, independently tabulated.
OUTCOMES = {
    0: [0.756, 0.104, 0.14],
    1: [0.82, 0.08, 0.1],
    3: [1, 0, 0],
    2: [0.02, 0.04, 0.94],
    4: [0, 0, 1],
    11: [1, 0, 0],
    10: [0.04, 0.06, 0.9],
    12: [0, 0, 1],
}
RETURNS = {0: -0.616, 1: -0.72, 3: -1, 2: 0.92, 4: 1, 11: -1, 10: 0.86, 12: 1}


@pytest.fixture(autouse=True)
def one_thread() -> Iterator[None]:
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


class TableAgent(ActorCritic):
    """Independent logits per visible marker make per-row gradients inspectable."""

    def __init__(self, kind: Kind, *, opposite: bool = False) -> None:
        super().__init__(
            ObservationSpace(),
            ModelConfig(attention_on=False, hidden_dim=4, value_kind=kind),
        )
        p = torch.tensor(
            [DISTRIBUTIONS.get(i % 20, [0.3, 0.3, 0.4]) for i in range(80)]
        )
        if opposite:
            p = p.flip(-1)
        self.predictions = torch.nn.Parameter(
            p.log() if kind == "categorical_wdl" else (p[:, 2] - p[:, 0])[:, None]
        )
        # A large padded logit must get exactly zero probability and gradient.
        logits = torch.full(
            (80, self.observation_space.shapes["actions_valid"][0]), 900.0
        )
        logits[:, :2] = torch.tensor([0.25, 0.75]).log()
        self.offers = torch.nn.Parameter(logits)

    def forward_distribution(self, obs: Prepared[Tensor]) -> tuple[Tensor, Tensor]:
        index = obs.agent_player[:, 0, 0].long()
        return self.offers[index].masked_fill(~obs.legal, -torch.inf), self.predictions[
            index
        ]


class CreditGames:
    """Two unequal games; native seat swaps leave the visible sequence fixed.

    Stream 0: A,A,B,A,B; stream 1: B,A,B. B wins. Reset can
    start a draw game. Buffers deliberately contain unrelated native rewards.
    """

    skip_trivial = True

    def __init__(
        self,
        collector: Collector,
        *,
        swapped: bool = False,
        draw: bool = False,
        truncated: bool = False,
    ) -> None:
        self.buffers = collector._buffers
        self.space = collector.observation_space
        self.sequences = [(0, 0, 1, 0, 1), (1, 0, 1)]
        self.positions = [0, 0]
        self.episodes = [0, 0]
        self.swapped = int(swapped)
        self.draw = draw
        self.truncated = truncated

    def observation_rows(self) -> list[BatchRow]:
        return marked_rows(
            self.space,
            [
                20 * e + 10 * i + p
                for i, (e, p) in enumerate(
                    zip(self.episodes, self.positions, strict=True)
                )
            ],
            [1 if p == 1 else 2 for p in self.positions],
        )

    def load_slots_into_buffers(self, requests: list[SlotLoad]) -> None:
        for request in requests:
            self.positions[request.slot] = 0
            self.episodes[request.slot] += 1

    def _acting_player_clocks(self, slots: list[int]) -> list[list[int]]:
        return [[1, 0, 1] for _ in slots]

    def current_agent_indices(self) -> list[int]:
        return [
            (seats[pos] ^ self.swapped) if pos < len(seats) else -1
            for seats, pos in zip(self.sequences, self.positions, strict=True)
        ]

    def step_into_buffers(self, actions: list[int], active: list[bool]) -> None:
        self.buffers["terminated"].fill(0)
        self.buffers["truncated"].fill(0)
        self.buffers["rewards"].fill(37)  # never a source of learner credit
        for row, enabled in enumerate(active):
            if not enabled:
                continue
            assert 0 <= actions[row] < (1 if self.positions[row] == 1 else 2)
            self.positions[row] += 1
            if self.positions[row] == len(self.sequences[row]):
                self.buffers["truncated" if self.truncated else "terminated"][row] = 1

    def get_last_info(self) -> list[dict[str, int]]:
        return [
            {} if self.draw or e >= 1 else {"winner_index": 1 ^ self.swapped}
            for e in self.episodes
        ]


def collector_for(
    agent: TableAgent,
    seats: Seats,
    *,
    games: int | None = 1,
    swapped: bool = False,
    second: TableAgent | None = None,
    draw: bool = False,
    truncated: bool = False,
    closure: BatchClosure = "complete-games",
) -> Collector:
    collector = open_collector(
        agent.observation_space,
        Match(),
        Reward(RewardConfig()),
        num_envs=2,
        opponent_mode="self" if second is None else "learning",
        opponent_agent=second,
        learning_seats=seats,
        batch_closure=closure,
        games_per_stream=games,
        numerics=TorchCollectionSession(device="cpu", seed=0, precision="float32"),
    )
    collector._env = CreditGames(
        collector, swapped=swapped, draw=draw, truncated=truncated
    )
    return collector


def markers(batch: RolloutBatch) -> list[int]:
    return (
        trajectory_field(batch, "agent_player")[..., 0, 0].astype(int).ravel().tolist()
    )


def learning(**changes: object) -> DampedPolicyLearning:
    return DampedPolicyLearning(
        gradient="damped_policy",
        policy_lambda=0.5,
        value_lambda=0.8,
        advantage_quantile=0,
        min_advantage=0,
        collection_kl=0,
        tau_scale=0,
        logit_z_loss=0,
    ).model_copy(update=changes)


@pytest.mark.parametrize("kind", ["scalar", "categorical_wdl"])
@pytest.mark.parametrize("seats", ["one", "both"])
@pytest.mark.parametrize("swapped", [False, True])
def test_complete_game_targets_and_actual_loss_gradients(
    kind: Kind,
    seats: Seats,
    swapped: bool,
) -> None:
    agent = TableAgent(kind)
    collector = collector_for(agent, seats, swapped=swapped)
    batch = collect(collector, agent, 1)
    ids = markers(batch)
    expected_ids = (
        [0, 1, 3, 2, 4, 11, 10, 12] if not swapped else [2, 4, 0, 1, 3, 10, 12, 11]
    )
    if seats == "one":
        expected_ids = [0, 1, 3, 10, 12] if not swapped else [2, 4, 11]
    assert ids == expected_ids
    assert batch.actions.size == len(expected_ids)  # no trajectory padding
    trainer = Learner(agent, "cpu", minibatch_rows=collector.num_envs)
    rule = learning()
    targets = compute_batch_targets(
        trainer, AdmittedRollout(trainer.agent, batch), rule
    )
    torch.testing.assert_close(
        targets.advantages[:, 0], torch.tensor([ADVANTAGES[i] for i in ids])
    )
    expected = torch.tensor(
        [OUTCOMES[i] if kind == "categorical_wdl" else RETURNS[i] for i in ids],
        dtype=torch.float32,
    )
    torch.testing.assert_close(targets.value_targets[:, 0], expected)
    assert (
        not targets.advantages.requires_grad and not targets.value_targets.requires_grad
    )
    np.testing.assert_allclose(
        batch.values.ravel(),
        [DISTRIBUTIONS[i][2] - DISTRIBUTIONS[i][0] for i in ids],
        atol=1e-7,
    )
    selected_logs = np.take_along_axis(
        trajectory_rows(batch).log_probabilities, batch.actions[..., None], -1
    )
    np.testing.assert_array_equal(batch.logprobs, selected_logs[..., 0])

    # Hooks capture gradients before clipping/Adam. Rows have independent
    # parameters, so prior minibatches cannot change later predictions.
    policy_grad = torch.zeros_like(agent.offers)
    value_grad = torch.zeros_like(agent.predictions)

    def capture_policy(gradient: Tensor) -> None:
        policy_grad.add_(gradient)

    def capture_value(gradient: Tensor) -> None:
        value_grad.add_(gradient)

    hooks = [
        agent.offers.register_hook(capture_policy),
        agent.predictions.register_hook(capture_value),
    ]
    result = update_damped_iteration(trainer, batch, rule, 1)
    assert result["actor_exposures"] == result["critic_exposures"] == len(ids)
    for row, marker in enumerate(ids):
        n = min(2, len(ids) - (row // 2) * 2)
        p = torch.tensor([0.25, 0.75]) if marker % 10 != 1 else torch.tensor([1.0, 0.0])
        expected_pg = p.clone()
        expected_pg[int(batch.actions[row, 0])] -= 1
        expected_pg *= ADVANTAGES[marker] / n  # d(-A log pi)/dz
        torch.testing.assert_close(policy_grad[marker, :2], expected_pg)
        if kind == "categorical_wdl":
            expected_vg = (
                torch.tensor(DISTRIBUTIONS[marker]) - torch.tensor(OUTCOMES[marker])
            ) / n
        else:
            v = DISTRIBUTIONS[marker][2] - DISTRIBUTIONS[marker][0]
            expected_vg = torch.tensor([2 * (v - RETURNS[marker]) / n])
        torch.testing.assert_close(value_grad[marker], expected_vg)
    assert torch.count_nonzero(policy_grad[:, 2:]) == 0
    unused = sorted(set(range(80)) - set(ids))
    assert (
        torch.count_nonzero(policy_grad[unused])
        == torch.count_nonzero(value_grad[unused])
        == 0
    )
    for hook in hooks:
        hook.remove()


def test_kickstart_adds_teacher_gradient_on_fixed_rollout() -> None:
    student = TableAgent("scalar")
    teacher = TableAgent("scalar")
    with torch.no_grad():
        teacher.offers[:, :2] = torch.tensor([0.75, 0.25]).log()
    collector = collector_for(student, "both")
    batch = collect(collector, student, 1)
    ids = markers(batch)
    trainer = Learner(student, "cpu", minibatch_rows=len(ids))
    rule = learning(kickstart=Kickstart(policy_weight=0.5, fade_updates=1))

    gradients = []
    hook = student.offers.register_hook(gradients.append)
    try:
        result = update_damped_iteration(trainer, batch, rule, 1, teacher=teacher)
    finally:
        hook.remove()

    assert result["numerical"]["optimizer_steps"] == 1
    (actual,) = gradients
    expected = torch.zeros_like(actual)
    for row, marker in enumerate(ids):
        if marker % 10 == 1:  # A single legal action has no policy gradient.
            continue
        p = torch.tensor([0.25, 0.75])
        taken = torch.nn.functional.one_hot(torch.tensor(batch.actions[row, 0]), 2)
        # Add the forward-KL gradient to the regular advantage gradient.
        expected[marker, :2] = (
            ADVANTAGES[marker] * (p - taken) + 0.5 * (p - p.flip(0))
        ) / len(ids)
    torch.testing.assert_close(actual, expected)
    assert teacher.offers.grad is None


@pytest.mark.parametrize("kind", ["scalar", "categorical_wdl"])
def test_exact_quota_uses_same_player_paused_value_and_resamples(
    kind: Kind,
) -> None:
    agent = TableAgent(kind)
    collector = collector_for(agent, "one", games=None, closure="exact-quota")
    batch = collect(collector, agent, 2)
    # Stream 0 has taken 0,1 and pauses before 3 (after opponent 2).
    # Stream 1 has taken 10,12 and terminated. Its parked terminal value is irrelevant.
    assert markers(batch) == [0, 10, 1, 12]
    np.testing.assert_array_equal(batch.dones, [[False, False], [False, True]])
    np.testing.assert_array_equal(
        batch.next_obs.project("agent_player")[:, 0, 0], [3, 13]
    )
    assert not any(collector._pending) and not any(collector._streams)
    trainer = Learner(agent, "cpu", minibatch_rows=collector.num_envs)
    targets = compute_batch_targets(
        trainer,
        AdmittedRollout(trainer.agent, batch),
        learning(),
    )
    torch.testing.assert_close(
        targets.advantages, torch.tensor([[-0.1, 0.55], [0.6, 0.7]])
    )
    expected = (
        [[[0.18, 0.36, 0.46], [0.04, 0.06, 0.9]], [[0.1, 0.4, 0.5], [0, 0, 1]]]
        if kind == "categorical_wdl"
        else [[0.28, 0.86], [0.4, 1.0]]
    )
    torch.testing.assert_close(targets.value_targets, torch.tensor(expected))
    with torch.no_grad():
        agent.offers[:, :2] = torch.tensor([0.8, 0.2]).log()
        agent.predictions[3] = (
            torch.tensor([0.6, 0.3, 0.1]).log() if kind == "categorical_wdl" else -0.5
        )
    second = collect(collector, agent, 1)
    assert markers(second)[0] == 3
    assert second.values[0, 0] == pytest.approx(-0.5)
    np.testing.assert_allclose(
        np.exp(trajectory_rows(second).log_probabilities[0, 0, :2]), [0.8, 0.2]
    )


@pytest.mark.parametrize("seats", ["one", "both"])
def test_draw_reset_has_no_previous_game_credit(seats: Seats) -> None:
    agent = TableAgent("categorical_wdl")
    collector = collector_for(agent, seats, games=2)
    batch = collect(collector, agent, 1)
    trainer = Learner(agent, "cpu", minibatch_rows=collector.num_envs)
    targets = compute_batch_targets(
        trainer,
        AdmittedRollout(trainer.agent, batch),
        learning(policy_lambda=1.0, value_lambda=1.0),
    )
    for row, marker in enumerate(markers(batch)):
        outcome = 0 if marker >= 20 else -1 if marker in (0, 1, 3, 11) else 1
        torch.testing.assert_close(
            targets.value_targets[row, 0], torch.eye(3)[outcome + 1]
        )
        assert targets.advantages[row, 0] == pytest.approx(
            outcome - batch.values[row, 0]
        )


@pytest.mark.parametrize("seats", ["one", "both"])
def test_truncation_never_returns_a_draw_training_batch(seats: Seats) -> None:
    agent = TableAgent("scalar")
    collector = collector_for(agent, seats, truncated=True)
    with pytest.raises(RuntimeError, match="truncated; no terminal target"):
        collect(collector, agent, 20)
    assert collector.stats.truncations == 1


@pytest.mark.parametrize("kind", ["scalar", "categorical_wdl"])
def test_distinct_policies_use_their_own_predictions_and_never_each_others_gradients(
    kind: Kind,
) -> None:
    first, second = TableAgent(kind), TableAgent(kind, opposite=True)
    collector = collector_for(first, "both", second=second)
    a, b = collect_pair(collector, first, 1)
    assert markers(a) == [0, 1, 3, 10, 12]
    assert markers(b) == [2, 4, 11]
    trainers = [
        Learner(first, "cpu", minibatch_rows=collector.num_envs),
        Learner(second, "cpu", minibatch_rows=collector.num_envs),
    ]
    # Second model predicts the opposite signed values: .4,-.6,.6.
    # Its B win gives A4=1.6 and A2=-.6-.4+.5*1.6=-.2;
    # its stream-1 A loss gives A11=-1.6.
    target = compute_batch_targets(
        trainers[1],
        AdmittedRollout(trainers[1].agent, b),
        learning(),
    )
    torch.testing.assert_close(target.advantages[:, 0], torch.tensor([-0.2, 1.6, -1.6]))
    expected = (
        [[0.14, 0.04, 0.82], [0, 0, 1], [1, 0, 0]]
        if kind == "categorical_wdl"
        else [0.68, 1, -1]
    )
    torch.testing.assert_close(
        target.value_targets[:, 0], torch.tensor(expected, dtype=torch.float32)
    )
    before_second = second.predictions.detach().clone()
    update_damped_iteration(trainers[0], a, learning(), 1)
    assert second.predictions.grad is None
    torch.testing.assert_close(second.predictions, before_second)
    before_first = first.predictions.detach().clone()
    update_damped_iteration(trainers[1], b, learning(), 1)
    torch.testing.assert_close(first.predictions, before_first)
    assert not torch.equal(second.predictions, before_second)


@pytest.mark.parametrize("scope", ["actor", "actor_critic"])
def test_filter_retains_negative_credit_and_critic_coverage(
    scope: Literal["actor", "actor_critic"],
) -> None:
    agent = TableAgent("scalar")
    collector = collector_for(agent, "both")
    batch = collect(collector, agent, 1)
    trainer = Learner(agent, "cpu", minibatch_rows=collector.num_envs)
    rule = learning(min_advantage=0.6, filter_scope=scope, advantage_scale=0.5)
    targets = compute_batch_targets(
        trainer, AdmittedRollout(trainer.agent, batch), rule
    )
    # Magnitude selection includes the losing player's -1.4, not just winners.
    np.testing.assert_array_equal(targets.selected[:, 0], [0, 0, 1, 1, 0, 0, 0, 1])
    old_policy, old_values = (
        agent.offers.detach().clone(),
        agent.predictions.detach().clone(),
    )
    result = update_damped_iteration(trainer, batch, rule, 1)
    assert result["actor_exposures"] == 3
    assert result["critic_exposures"] == (8 if scope == "actor" else 3)
    metrics = metric_row(result)
    assert metrics["actor_advantage_abs_mean"] == pytest.approx(
        0.5 * (1.4 + 1.2 + 0.7) / 3
    )
    assert metrics["actor_advantage_abs_mean"] != pytest.approx(
        metrics["advantage_abs_mean"]
    )
    for marker in markers(batch):
        selected = marker in (3, 2, 12)
        assert bool((old_policy[marker] != agent.offers[marker]).any()) == selected
        assert bool((old_values[marker] != agent.predictions[marker]).any()) == (
            selected or scope == "actor"
        )


def test_cast_timing_metrics_agree_with_replay_offers() -> None:
    agent = TableAgent("scalar")
    space = agent.observation_space
    env = managym.Env(seed=3)
    env.reset(Match().to_rust())
    opening = env.observation_for_player(0)
    cast, passing = Action.PRIORITY_CAST_SPELL, Action.PRIORITY_PASS_PRIORITY
    cases = [
        (True, Phase.PRECOMBAT_MAIN, (cast, passing), 1, -0.75),
        (True, Phase.PRECOMBAT_MAIN, (cast, passing), 1, 0.25),
        (True, Phase.PRECOMBAT_MAIN, (cast, passing), 0, 0.875),
        (True, Phase.POSTCOMBAT_MAIN, (cast, passing), 1, -0.125),
        (False, Phase.COMBAT, (cast, passing), 1, 0.5),
        (True, Phase.COMBAT, (cast, passing), 1, -1.0),
        (True, Phase.PRECOMBAT_MAIN, (Action.PRIORITY_PLAY_LAND, passing), 1, 1.0),
        (True, Phase.POSTCOMBAT_MAIN, (cast, Action.PRIORITY_ACTIVATE_ABILITY), 0, 1.0),
    ]
    play = Play()
    play.start([])
    observations = []
    for is_active, phase, offers, chosen, _ in cases:
        view = json.loads(opening.toJSON())
        view["agent"]["is_active"] = is_active
        view["agent"]["life"] = 20
        view["opponent"]["is_active"] = not is_active
        view["turn"]["active_player_id"] = int(not is_active)
        view["turn"]["phase"] = int(phase)
        view["action_space"] = {
            "type": Space.PRIORITY,
            "actions": [
                {
                    "type": offer,
                    "mode_index": None,
                    "continuation_index": None,
                    "ability_index": None,
                    "declared": None,
                    "focus": [],
                }
                for offer in offers
            ],
        }
        obs = managym.Observation.from_json(json.dumps(view))
        play.decision(RecordedDecision(0, obs, chosen, None))
        observations.append(obs)
    assert play.seats[0].cast_timing == CastTiming(
        main1_offers=3, main1_casts=1, main2_offers=1, opponent_turn_offers=1
    )

    # The rollout interleaves observations from different native source batches.
    sources = [
        encode_policy_batch(space, observations[offset::2]) for offset in range(2)
    ]
    selection = ObservationSelection(
        space, tuple((sources[row % 2], row // 2) for row in range(len(cases)))
    )
    actions = np.array([chosen for _, _, _, chosen, _ in cases]).reshape(-1, 1)
    logs = np.full((len(cases), space.config.max_actions), -np.inf, dtype=np.float32)
    logs[:, :2] = -np.log(2.0)
    batch = RolloutBatch(
        observation_selection=selection,
        actions=actions,
        logprobs=logs[:, :1].copy(),
        rewards=np.array([reward for *_, reward in cases], np.float32).reshape(-1, 1),
        values=np.zeros_like(actions, dtype=np.float32),
        dones=np.ones_like(actions, dtype=bool),
        next_obs=selection.select(slice(-1, None)),
        next_done=np.ones(1, dtype=bool),
        action_data=PackedActions.pack(
            selection, logs, validator=torch_backend.rollout
        ),
    )
    diagnostics = update_damped_iteration(
        Learner(agent, "cpu", minibatch_rows=4),
        batch,
        learning(min_advantage=0.4, advantage_scale=0.5),
        1,
    )
    assert {
        key: value
        for key, value in metric_row(diagnostics).items()
        if key.startswith("cast_timing/")
    } == {
        "cast_timing/main1/rows": 2,
        "cast_timing/main1/retained": 1,
        "cast_timing/main1/retention_rate": 0.5,
        "cast_timing/main1/advantage_mean": -0.25,
        "cast_timing/main1/retained_advantage_mean": -0.75,
        "cast_timing/main2/rows": 1,
        "cast_timing/main2/retained": 0,
        "cast_timing/main2/retention_rate": 0.0,
        "cast_timing/main2/advantage_mean": -0.125,
        "cast_timing/opponent_turn/rows": 1,
        "cast_timing/opponent_turn/retained": 1,
        "cast_timing/opponent_turn/retention_rate": 1.0,
        "cast_timing/opponent_turn/advantage_mean": 0.5,
        "cast_timing/opponent_turn/retained_advantage_mean": 0.5,
    }


@pytest.mark.parametrize("mode", ["random", "frozen"])
def test_off_policy_actions_never_enter_batch_or_receive_gradients(
    mode: str,
) -> None:
    agent, opponent = TableAgent("scalar"), TableAgent("scalar", opposite=True)
    opponent.requires_grad_(False)
    collector = open_collector(
        agent.observation_space,
        Match(),
        Reward(RewardConfig()),
        num_envs=2,
        opponent_mode=mode,
        opponent_agent=opponent,
        games_per_stream=1,
        numerics=TorchCollectionSession(device="cpu", seed=0, precision="float32"),
    )
    collector._env = CreditGames(collector)
    batch = collect(collector, agent, 1)
    assert markers(batch) == [0, 1, 3, 10, 12]
    trainer = Learner(agent, "cpu", minibatch_rows=collector.num_envs)
    before = opponent.offers.detach().clone()
    update_damped_iteration(trainer, batch, learning(), 1)
    assert opponent.offers.grad is None
    torch.testing.assert_close(opponent.offers, before)
    assert collector.stats.opponent_decisions == 3


def test_damped_learning_materializes_only_selected_rows(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    agent = TableAgent("categorical_wdl")
    collector = collector_for(agent, "one", games=None)
    batch = collect(collector, agent, 2)
    original = RolloutBatch.observations
    seen: list[int] = []

    def materialize(self: RolloutBatch, indexes: np.ndarray) -> ActionRows:
        assert len(indexes) <= 2
        seen.append(len(indexes))
        return original(self, indexes)

    monkeypatch.setattr(RolloutBatch, "observations", materialize)
    update_damped_iteration(
        Learner(agent, "cpu", minibatch_rows=2), batch, learning(), 1
    )
    # Admission reads every row once; minibatches re-read only selected rows.
    assert seen and sum(seen) <= 2 * batch.actions.size


@pytest.mark.parametrize("kind", ["scalar", "categorical_wdl"])
@pytest.mark.parametrize("policy_rounds", [True, False])
def test_policy_and_value_choose_independent_clocks(
    kind: Kind, policy_rounds: bool
) -> None:
    agent = TableAgent(kind)
    collector = collector_for(agent, "both")
    batch = collect(collector, agent, 1)
    trainer = Learner(agent, "cpu", minibatch_rows=collector.num_envs)
    rule = learning(
        policy_lambda_clock="own-turn" if policy_rounds else "decision",
        value_lambda_clock="decision" if policy_rounds else "own-turn",
    )
    targets = compute_batch_targets(trainer, AdmittedRollout(agent, batch), rule)
    # The scripted decisions are all in one round. A round-clock estimator
    # reaches terminal, while a decision-clock estimator retains its bootstraps.
    ids = markers(batch)
    terminal = torch.tensor([-1, -1, -1, 1, 1, -1, 1, 1], dtype=torch.float32)
    expected_actor = (
        terminal - torch.from_numpy(batch.values[:, 0])
        if policy_rounds
        else torch.tensor([ADVANTAGES[i] for i in ids])
    )
    expected_critic = (
        torch.tensor([RETURNS[i] for i in ids]) if policy_rounds else terminal
    )
    torch.testing.assert_close(targets.advantages[:, 0], expected_actor)
    torch.testing.assert_close(targets.expected_targets[:, 0], expected_critic)
    close_collector(collector)


def test_selection_trace_ranks_one_clock_and_trains_on_another() -> None:
    agent = TableAgent("scalar")
    collector = collector_for(agent, "both")
    batch = collect(collector, agent, 1)
    trainer = Learner(agent, "cpu", minibatch_rows=collector.num_envs)
    admitted = AdmittedRollout(agent, batch)
    control = learning(min_advantage=0.6, filter_scope="actor")
    round_clock = control.model_copy(
        update={"policy_lambda_clock": "own-turn", "policy_lambda": 0.0}
    )
    decoupled = round_clock.model_copy(
        update={"selection_lambda_clock": "decision", "selection_lambda": 0.5}
    )
    decision = compute_batch_targets(trainer, admitted, control)
    own_turn = compute_batch_targets(trainer, admitted, round_clock)
    targets = compute_batch_targets(trainer, admitted, decoupled)
    assert targets.retained.tolist() == decision.retained.tolist() == [2, 3, 7]
    assert len(own_turn.retained) > len(targets.retained)
    torch.testing.assert_close(targets.advantages, own_turn.advantages)
    torch.testing.assert_close(targets.value_targets, decision.value_targets)
    close_collector(collector)


@pytest.mark.parametrize("kind", ["top_count", "quantile"])
def test_action_type_stratification_keeps_passes_within_each_source(
    kind: Literal["top_count", "quantile"],
) -> None:
    advantages = torch.tensor(
        [[9.0], [8.0], [-0.3], [0.1], [6.0], [5.0], [-0.4], [0.2]]
    )
    action_types = np.tile([1, 1, 2, 2], 2)[:, None]
    sources = np.repeat([0, 1], 4)[:, None]
    eligible = np.ones_like(sources, dtype=bool)
    eligible[6] = False
    kept, summaries = select_sources(
        advantages,
        eligible,
        sources,
        kind,
        0.5,
        0.0,
        action_types=action_types,
    )
    assert kept.tolist() == [0, 2, 4, 7]
    assert source_diagnostics(summaries, sources, kept) == {
        "fresh": {
            "eligible": 4,
            "retained": 2,
            "critic_rows": 2,
            "retention_rate": 0.5,
        },
        "snapshot": {
            "eligible": 3,
            "retained": 2,
            "critic_rows": 2,
            "retention_rate": 2 / 3,
        },
    }


@pytest.mark.parametrize(
    "settings",
    [
        {"selection_lambda": 0.5},
        {"selection_lambda_clock": "decision"},
        {"selection_lambda": -0.1, "selection_lambda_clock": "decision"},
        {"selection_lambda": 0.5, "selection_lambda_clock": "combat"},
        {"advantage_scale": 0.0},
        {"advantage_scale": float("inf")},
        {"filter_stratify": "phase"},
    ],
)
def test_credit_assignment_controls_are_validated(settings: dict[str, object]) -> None:
    with pytest.raises(ValueError):
        DampedPolicyLearning.model_validate({"gradient": "damped_policy", **settings})
