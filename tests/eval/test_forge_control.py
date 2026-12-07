"""Exercise a real checkpoint decision and a paired native control fixture."""

import json
from pathlib import Path

import pytest

from manabot.eval.forge.decks import smoke_fdn_deck
from manabot.eval.forge.protocol import Decision, GameRequest
from manabot.eval.forge.run import main
from manabot.eval.forge.seats import checkpoint_seat
from manabot.eval.forge.translate import DecisionMetrics, translate
from managym import GameSetup
from managym._managym import _build_external_position


def test_control_keeps_combat_batches_without_launching_forge(tmp_path, monkeypatch):
    def no_worker(_log):
        pytest.fail("a native control must not launch the Forge worker")

    monkeypatch.setattr("manabot.eval.forge.run.forge_worker", no_worker)
    path = tmp_path / "control.json"
    main(["--control", "--pairs", "1", "--seed", "42", "--out", str(path)])
    receipt = json.loads(path.read_text())
    assert receipt["matched_terminal_deals"] == 2
    assert receipt["rebuilt_minus_live_win_rate"] == 0
    assert receipt["action_agreement"] == 1
    decisions = receipt["decisions"]
    assert decisions["stack_abilities_mismatched"] == 0
    assert decisions["stack_abilities_resolved"] == decisions["stack_abilities_matched"]
    assert receipt["rebuilt_stack_ability_agreement"] == (
        1 if decisions["stack_abilities_resolved"] else None
    )
    assert 0 < decisions["projected"] < decisions["candidate"]
    assert decisions["combat_batches"] > 0
    assert any("ChooseTarget" in reason for reason in decisions["live_only"])
    assert not any("Declare" in reason for reason in decisions["live_only"])
    assert decisions["changed_inputs"]["recent_events"] > 0
    assert receipt["legs"][0]["opening"] == receipt["legs"][1]["opening"]
    assert receipt["legs"][2]["opening"] == receipt["legs"][3]["opening"]
    assert receipt["game_seconds"] == 600
    assert not path.with_suffix(".forge.log").exists()


def test_checkpoint_seat_uses_saved_native_settings_and_choices(tmp_path, monkeypatch):
    import torch

    from manabot.backends.torch.checkpoint import save_checkpoint
    from manabot.backends.torch.policy import ActorCritic
    from manabot.env.observation import ObservationSpace
    from manabot.eval import agent_loader
    from manabot.infra.config import ModelConfig, ObservationConfig
    from manabot.infra.identity import file_sha256
    from managym import PlayerConfig

    torch.set_num_threads(1)
    monkeypatch.setenv("MANABOT_EVAL_DEVICE", "cpu")
    load_evaluator = agent_loader.load_evaluator

    def eager_evaluator(*args, compiled, **kwargs):
        assert not compiled  # CPU alone would mask an accidental CUDA compile request.
        return load_evaluator(*args, compiled=compiled, **kwargs)

    monkeypatch.setattr(agent_loader, "load_evaluator", eager_evaluator)
    space = ObservationSpace(
        ObservationConfig(mana_payment="manual", mana_floats="usable")
    )
    model = ActorCritic(space, ModelConfig(hidden_dim=8, num_attention_heads=2))
    deck = smoke_fdn_deck()
    players = [PlayerConfig(str(i), {c.name: c.count for c in deck}) for i in (0, 1)]
    path = tmp_path / "policy.safetensors"
    save_checkpoint(model, space, path, player_configs=GameSetup(players))
    seat = checkpoint_seat(path, deterministic=True, decklists="closed")
    request = GameRequest(seed=42, seat=0, decks=(deck, deck))
    swapped = request.model_copy(update={"seat": 1})
    assert seat.setup(swapped, control=False).mana_payment == ("auto", "manual")
    assert seat.setup(swapped, control=False).mana_floats == ("off", "usable")
    setup = seat.setup(request, control=False)

    fixture = (
        Path(__file__).resolve().parents[2]
        / "managym/tests/fixtures/forge_positions.json"
    )
    prompt = Decision.model_validate(json.loads(fixture.read_text())["opening"])
    env, _, _ = _build_external_position(prompt.model_dump_json(), setup, seed=42)
    obs = env.decision_observation()
    assert obs.decklists_closed

    choose = seat.open_game()
    reply = translate(
        prompt,
        setup,
        lambda e, o, loss: choose(e, o, 123, loss=loss),
        DecisionMetrics(),
        seed=42,
    )
    picked = obs.action_space.actions[choose(env, obs, 456)]
    assert reply.action == ("keep" if picked.mode_index == 0 else "mulligan")
    assert seat.receipt()["checkpoint_sha256"] == file_sha256(path)
    assert seat.receipt()["compiled"] is False
    assert seat.receipt()["sampling"] == "deterministic"

    different = request.model_copy(update={"decks": (deck[1:], deck)})
    with pytest.raises(ValueError, match="outside checkpoint's exact setup roster"):
        seat.setup(different, control=False)
