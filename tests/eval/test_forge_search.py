"""Search the same native root live and after projection, without a learned policy."""

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from manabot.env.observation import ObservationSpace
from manabot.eval import search_benchmark
from manabot.eval.agents import Sampler
from manabot.eval.forge.decks import smoke_fdn_deck
from manabot.eval.forge.protocol import Decision, GameRequest
from manabot.eval.forge.run import main
from manabot.eval.forge.seats import EvaluationSeat
from manabot.verify.text_observation import priority_root, reset_to_first_main
from managym import ActionEnum as A, Env, GameSetup, PlayerConfig, StackObjectKindEnum
from managym._managym import _build_external_position
from managym.search import SearchError


class UniformEvaluator:
    def prepare(self, batch):
        return batch

    def forward(self, batch):
        return np.zeros((len(batch.action_counts), max(batch.action_counts))), np.zeros(
            len(batch.action_counts)
        )


@pytest.fixture
def search_seat():
    policy = Sampler(
        "uniform",
        SimpleNamespace(
            inputs=SimpleNamespace(space=ObservationSpace()),
            active=UniformEvaluator(),
        ),
    )
    arm = search_benchmark.SearchArm(
        algorithm="flat_mirror", budget=4, params={"depth": 2}
    )
    return EvaluationSeat(decklists="open", sampler=policy, search=arm)


def _step(env, kind):
    actions = env.decision_observation().action_space.actions
    return env.step(next(i for i, a in enumerate(actions) if a.action_type == kind))[0]


def test_rebuilt_forge_opening_runs_physical_world_rollouts(search_seat):
    captured = (
        Path(__file__).resolve().parents[2]
        / "managym/tests/fixtures/forge_positions.json"
    )
    prompt = Decision.model_validate(json.loads(captured.read_text())["opening"])
    deck = smoke_fdn_deck()
    setup = EvaluationSeat(decklists="open").setup(
        GameRequest(seed=42, seat=0, decks=(deck, deck)), control=False
    )
    env, _ = _build_external_position(prompt.model_dump_json(), setup, seed=42)
    obs = env.decision_observation()
    before = env.state_digest()
    rows = []
    slot = search_seat.open_game(rebuilt=True, rows=rows)(env, obs, 7)
    [(choice, elapsed)] = rows
    assert choice.reason == "search"
    assert choice.commands > 0 and elapsed > 0
    assert 0 <= slot < len(obs.action_space.actions)
    assert env.state_digest() == before


def test_only_rebuilt_positions_gate_opaque_stack(search_seat):
    live = priority_root(
        ("Llanowar Elves", "Giant Growth"),
        ("Forest", "Forest"),
        opponent=("Authority of the Consuls",),
    )
    _step(live, A.PRIORITY_CAST_SPELL)
    _step(live, A.PRIORITY_PASS_PRIORITY)
    obs = _step(live, A.PRIORITY_PASS_PRIORITY)
    assert any(
        s.kind == StackObjectKindEnum.TRIGGERED_ABILITY for s in obs.stack_objects
    )
    assert len(obs.action_space.actions) > 1
    rows = []
    search_seat.open_game(rows=rows)(live, obs, 7)
    rebuilt, _ = _build_external_position(live, seed=17)
    search_seat.open_game(rebuilt=True, rows=rows)(
        rebuilt, rebuilt.decision_observation(), 7
    )
    assert [choice.reason for choice, _ in rows] == ["search", "opaque-stack"]
    assert rows[1][0].commands == 0


def test_manual_payment_gates_both_positions(search_seat):
    env = Env(42, skip_trivial=False)
    deck = {"Forest": 20, "Llanowar Elves": 10, "Giant Growth": 10}
    actor = reset_to_first_main(
        env,
        GameSetup(
            [PlayerConfig(name, deck) for name in ("a", "b")],
            decklists="open",
            mana_payment=("manual", "manual"),
        ),
    )
    env.scenario_clear_hand(actor)
    env.scenario_force_card_in_hand(actor, "Llanowar Elves")
    env.scenario_force_battlefield(actor, "Forest", ready=True)
    env.scenario_force_battlefield(actor, "Llanowar Elves", ready=True)
    env.scenario_refresh()
    obs = _step(env, A.PRIORITY_CAST_SPELL)
    assert {int(a.action_type) for a in obs.action_space.actions} == {
        int(A.TAP_FOR_COST),
        int(A.PAY_COST),
    }
    rows = []
    for rebuilt in (False, True):
        search_seat.open_game(rebuilt=rebuilt, rows=rows)(env, obs, 7)
    assert [choice.reason for choice, _ in rows] == ["delegated-payment"] * 2


@pytest.mark.parametrize("reason", ["search-timeout", "search-unavailable:fixture"])
def test_search_failure_samples_the_already_computed_prior(
    search_seat, monkeypatch, reason
):
    env = priority_root(("Llanowar Elves",), ("Forest",))
    obs = env.decision_observation()

    def fail(*_):
        raise SearchError("fixture", "fixture error")

    monkeypatch.setattr(search_benchmark, "flat_mirror_choice", fail)
    rows = []
    choose = search_seat.open_game(rows=rows)
    deadline = 0 if reason == "search-timeout" else float("inf")
    slot = choose(env, obs, 7, deadline=deadline)
    [(choice, _)] = rows
    assert choice.skipped and choice.reason == reason
    assert 0 <= slot < len(obs.action_space.actions)


@pytest.mark.parametrize("extra", [[], ["--decklists", "open", "--deterministic"]])
def test_cli_rejects_search_outside_the_open_stochastic_regime(tmp_path, capsys, extra):
    with pytest.raises(SystemExit) as error:
        main(
            [
                "--seat",
                "checkpoint",
                "--checkpoint",
                "missing.safetensors",
                "--search",
                "flat_mirror",
                "--out",
                str(tmp_path / "out.json"),
                *extra,
            ]
        )
    assert error.value.code == 2
    assert "requires --checkpoint and --decklists open" in capsys.readouterr().err
