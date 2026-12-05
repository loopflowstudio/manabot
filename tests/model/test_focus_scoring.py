"""`focus_film`: offers naming one object differ by a function of it at step 0.

"Declare" and "decline" on one attacker share their focus and differ in one
flag. The additive head lets the attacker reach their gap only through ReLUs;
scaling the offer by its focused object makes the gap a function of it from
initialization. The tests by construction hold whatever the parameter draws;
the fit compares learning on one decision.
"""

from dataclasses import replace

import numpy as np
import torch
from torch.nn.functional import cross_entropy

from manabot.backends.torch.policy import ActorCritic
from manabot.env.observation import ObservationSpace, encode_policy_batch
from manabot.infra.config import ModelConfig
from manabot.policy.inference import InferenceLayout
from manabot.policy.prepare import Prepared
from manabot.policy.spans import observation_spans
from manabot.verify.choice_inputs import encode
import managym
from tests.fixtures.action_cases import decision_case
from tests.fixtures.layouts import layout
from tests.fixtures.observation_rows import packed_batch
from tests.model.prepared_routes import device_input

SPACE = ObservationSpace()


def _agent(
    seed: int,
    *,
    focus_film: bool = False,
    stream_norm: bool = False,
) -> ActorCritic:
    torch.manual_seed(seed)
    return ActorCritic(
        SPACE,
        ModelConfig(
            hidden_dim=64,
            num_attention_heads=4,
            attention_layers=2,
            policy_film=True,
            value_aggregation="masked_mean",
            focus_film=focus_film,
            stream_norm=stream_norm,
        ),
    )


def test_disabled_focus_film_serializes_and_keeps_every_other_draw() -> None:
    assert ModelConfig().model_dump()["focus_film"] is False
    assert ModelConfig(focus_film=True).model_dump()["focus_film"] is True
    additive = _agent(5).state_dict()
    focused = _agent(5, focus_film=True).state_dict()
    assert {name for name in focused if name not in additive} == {
        "focus_film.weight",
    }
    for name, value in additive.items():
        torch.testing.assert_close(focused[name], value, rtol=0, atol=0)


def test_an_unfocused_offer_is_scaled_by_exactly_one() -> None:
    observation = decision_case("mode").observation
    with torch.no_grad():
        additive, focused = _agent(7), _agent(7, focus_film=True)
        assert focused.focus_film is not None
        focused.focus_film.weight.add_(1)

        def unfocused(agent: ActorCritic) -> Prepared[np.ndarray]:
            prepared = agent.prepare(encode(observation, SPACE), inference=True)
            return replace(prepared, focus_mask=np.zeros_like(prepared.focus_mask))

        torch.testing.assert_close(
            focused(device_input(focused, unfocused(focused)))[0],
            additive(device_input(additive, unfocused(additive)))[0],
            rtol=0,
            atol=0,
        )


def test_a_zero_focus_weight_is_the_additive_model() -> None:
    """With `focus_film.weight` zero every offer is
    scaled by exactly one, focused or not: the field adds the term and
    nothing else."""
    obs = decision_case("attack").observation
    additive, focused = _agent(3), _agent(3, focus_film=True)
    assert focused.focus_film is not None
    with torch.no_grad():
        focused.focus_film.weight.zero_()
        torch.testing.assert_close(
            focused(device_input(focused, obs))[0],
            additive(device_input(additive, obs))[0],
            rtol=0,
            atol=0,
        )


def test_only_a_focused_offer_trains_the_focus_weight() -> None:
    """The attack case's two offers name the attacker; with the second's
    focus removed, its logit sends no gradient to `focus_film.weight` and the
    first's does."""
    agent = _agent(3, focus_film=True)
    assert agent.focus_film is not None
    with torch.no_grad():
        agent.focus_film.weight.add_(1)
    host = agent.prepare(encode(decision_case("attack").observation, SPACE))
    mask = host.focus_mask.copy()
    mask[host.logit_positions[0, 1]] = 0
    prepared = device_input(agent, replace(host, focus_mask=mask))

    def weight_gradient(offer: int) -> torch.Tensor:
        agent.zero_grad()
        logits, _ = agent(prepared)
        logits[0, offer].backward()
        assert agent.focus_film is not None and agent.focus_film.weight.grad is not None
        return agent.focus_film.weight.grad.clone()

    assert weight_gradient(0).abs().max() > 0
    assert not weight_gradient(1).any()


def _attack_boards() -> tuple[managym.ObservationBatch, torch.Tensor]:
    """Vary the lone attacker's stats. Offer 0 attacks and offer 1 declines."""
    power, toughness = torch.cartesian_prod(torch.arange(10), torch.arange(10)).T
    obs = decision_case("attack").observation
    batch = encode_policy_batch(SPACE, [obs] * len(power))
    spans = observation_spans(batch, SPACE, bucketed=False, objects=False)
    permanents = spans.tables["agent_permanents"]
    records = permanents.records.copy()
    # Native rows store power and toughness in tenths.
    records["power"] = (power / 10).numpy()
    records["toughness"] = (toughness / 10).numpy()
    boards = packed_batch(
        batch, {"agent_permanents": replace(permanents, records=records)}
    )
    return boards, (power < 3).long()


def _attack_loss(
    agent: ActorCritic,
    boards: managym.ObservationBatch,
    labels: torch.Tensor,
    rows: InferenceLayout | None = None,
) -> float:
    prepared = device_input(agent, boards, rows)

    def loss() -> torch.Tensor:
        logits, _ = agent(prepared)
        return cross_entropy(logits[:, :2], labels)

    optimizer = torch.optim.Adam(agent.parameters(), lr=3e-4)
    for _ in range(60):
        optimizer.zero_grad()
        loss().backward()
        optimizer.step()
    with torch.no_grad():
        return float(loss())


def test_a_stat_dependent_attack_rule_fits_sooner() -> None:
    """Across 60 seeds, focus reduced loss to 0.577 ± 0.043 of the additive
    head's loss, or 0.457 ± 0.040 with stream normalization (mean ± sample SD).
    Pool three seeds because changes in model shape shift the initial draws.
    """
    boards, labels = _attack_boards()

    def total_loss(**fields: bool) -> float:
        return sum(
            _attack_loss(_agent(seed, **fields), boards, labels, layout(bucketed=True))
            for seed in range(3)
        )

    previous_threads = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        additive = total_loss()
        focused = total_loss(focus_film=True)
        focused_normalized = total_loss(focus_film=True, stream_norm=True)
    finally:
        torch.set_num_threads(previous_threads)
    assert focused < 0.8 * additive
    assert focused_normalized < 0.65 * additive
