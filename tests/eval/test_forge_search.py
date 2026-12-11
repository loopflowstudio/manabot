"""Search the same native root live and after projection, without a learned policy."""

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from manabot.env.decision_settings import DecisionSettings
from manabot.env.observation import ObservationSpace
from manabot.eval import search_benchmark
from manabot.eval.agents import Sampler
from manabot.eval.forge.decks import smoke_fdn_deck
from manabot.eval.forge.protocol import Decision, GameRequest
from manabot.eval.forge.run import main
from manabot.eval.forge.seats import EvaluationSeat, SearchMetrics, checkpoint_seat
from manabot.eval.forge.translate import DecisionMetrics, translate
from manabot.scene.rows import SceneSpace
from manabot.verify.text_observation import priority_root, reset_to_first_main
from managym import ActionEnum as A, Env, GameSetup, PlayerConfig, StackObjectKindEnum
from managym._managym import _build_external_position
from managym.search import SearchError
from tests.fixtures.scene_checkpoint import save_scene_checkpoint


class UniformEvaluator:
    def prepare(self, batch):
        return batch

    def forward(self, batch):
        return np.zeros((len(batch.action_counts), max(batch.action_counts))), np.zeros(
            len(batch.action_counts)
        )


@pytest.fixture(params=[ObservationSpace(), SceneSpace()], ids=["v11", "scene"])
def search_seat(request):
    policy = Sampler(
        "uniform",
        SimpleNamespace(
            inputs=SimpleNamespace(space=request.param),
            active=UniformEvaluator(),
        ),
    )
    arm = search_benchmark.SearchArm(
        algorithm="flat_mirror",
        budget=4,
        params={"depth": 2, "turns": 1, "gate": "no_mana_payment"},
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
    env, _, loss = _build_external_position(prompt.model_dump_json(), setup, seed=42)
    obs = env.decision_observation()
    before = env.state_digest()
    metrics = SearchMetrics()
    slot = search_seat.open_game(metrics=metrics)(env, obs, 7, loss=loss)
    receipt = metrics.receipt()
    assert receipt["searched"] == 1
    assert receipt["commands"] > 0 and receipt["latency_seconds"]["mean"] > 0
    assert 0 <= slot < len(obs.action_space.actions)
    assert env.state_digest() == before


def test_live_and_rebuilt_executable_triggers_are_searched(search_seat):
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
    metrics = SearchMetrics()
    choose = search_seat.open_game(metrics=metrics)
    choose(live, obs, 7)
    rebuilt, _, loss = _build_external_position(live, seed=17)
    assert not loss.opaque_stack_ids and not loss.truncated
    choose(rebuilt, rebuilt.decision_observation(), 7, loss=loss)
    assert metrics.receipt()["searched"] == 2


@pytest.mark.parametrize("reason", ["opaque-stack", "truncated-continuation"])
def test_forge_passes_rebuild_loss_to_the_search_seat(search_seat, reason):
    captured = (
        Path(__file__).resolve().parents[2]
        / "managym/tests/fixtures/forge_positions.json"
    )
    raw = json.loads(captured.read_text())["stack"]
    trigger = {
        "id": 999,
        "kind": "trigger",
        "controller": 0,
        "source": None,
        "announced": raw["position"]["stack"][0]["announced"],
    }
    if reason == "opaque-stack":
        raw["position"]["stack"].insert(0, trigger)
    else:
        raw["position"]["resolving"] = trigger
    prompt = Decision.model_validate(raw)
    deck = smoke_fdn_deck()
    setup = EvaluationSeat(decklists="open").setup(
        GameRequest(seed=42, seat=0, decks=(deck, deck)), control=False
    )
    metrics = SearchMetrics()
    choose = search_seat.open_game(metrics=metrics)
    translate(
        prompt,
        setup,
        lambda env, obs, loss: choose(env, obs, 7, loss=loss),
        DecisionMetrics(),
        seed=42,
    )
    assert metrics.skipped_reasons[reason] == metrics.receipt()["decisions"] > 0


def test_manual_payment_uses_the_selective_gate(search_seat):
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
    metrics = SearchMetrics()
    search_seat.open_game(metrics=metrics)(env, obs, 7)
    assert metrics.skipped_reasons["gate-skip"] == 1


@pytest.mark.parametrize("reason", ["search-timeout", "search-unavailable:fixture"])
def test_search_failure_samples_the_already_computed_prior(
    search_seat, monkeypatch, reason
):
    env = priority_root(("Llanowar Elves",), ("Forest",))
    obs = env.decision_observation()

    def fail(*_):
        raise SearchError("fixture", "fixture error")

    monkeypatch.setattr(search_benchmark, "flat_mirror_choice", fail)
    metrics = SearchMetrics()
    choose = search_seat.open_game(metrics=metrics)
    deadline = 0 if reason == "search-timeout" else float("inf")
    slot = choose(env, obs, 7, deadline=deadline)
    assert metrics.skipped_reasons[reason] == 1
    assert 0 <= slot < len(obs.action_space.actions)


def test_scene_checkpoint_seat_searches(tmp_path, monkeypatch):
    monkeypatch.setenv("MANABOT_EVAL_DEVICE", "cpu")
    path = tmp_path / "scene.safetensors"
    save_scene_checkpoint(path, DecisionSettings())
    seat = checkpoint_seat(
        path,
        deterministic=False,
        decklists="open",
        search=search_benchmark.SearchArm(
            algorithm="flat_mirror",
            budget=4,
            params={"depth": 2, "gate": "all"},
        ),
    )
    deck = smoke_fdn_deck()
    seat.warm(GameRequest(seed=42, seat=0, decks=(deck, deck)), control=False)
    env = priority_root(("Llanowar Elves",), ("Forest",))
    metrics = SearchMetrics()
    seat.open_game(metrics=metrics)(env, env.decision_observation(), 7)
    assert metrics.receipt()["searched"] == 1
    assert metrics.receipt()["commands"] > 0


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


@pytest.mark.parametrize("budget", [None, 4])
def test_cli_seats_the_confirmed_search_arm(tmp_path, monkeypatch, budget):
    arm = None

    def checkpoint(_path, *, decklists, search, **_kwargs):
        nonlocal arm
        arm = search
        return EvaluationSeat(decklists=decklists)

    monkeypatch.setattr("manabot.eval.forge.run.checkpoint_seat", checkpoint)
    monkeypatch.setattr("manabot.eval.forge.run.play_control", lambda *a, **k: {})
    main(
        [
            "--control",
            "--seat",
            "checkpoint",
            "--checkpoint",
            "fixture.safetensors",
            "--search",
            "flat_mirror",
            "--decklists",
            "open",
            "--out",
            str(tmp_path / "out.json"),
            *([] if budget is None else ["--search-budget", str(budget)]),
        ]
    )
    assert arm.algorithm == "flat_mirror"
    assert arm.budget == budget
    assert arm.params == {
        "beta": 0.05,
        "depth": 48,
        "turns": 1,
        "gate": "no_mana_payment",
        "rollout_mana_payment": "manual",
        "threads": 1,
        **({"worlds": 32} if budget is None else {}),
    }
