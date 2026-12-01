"""Ordinary fixture checkpoints exercise tactical scoring without training."""

from copy import deepcopy
import json
from pathlib import Path

import pytest
import torch

from manabot.backends import resolve
from manabot.backends.torch.checkpoint import BACKEND as TORCH_BACKEND, save_checkpoint
from manabot.backends.torch.policy import ActorCritic
from manabot.env.match import Match
from manabot.env.observation import ObservationSpace
from manabot.infra.config import MatchConfig, ModelConfig, ObservationConfig
from manabot.infra.identity import canonical_sha256, file_sha256
from manabot.sim.replay import replay_games
from manabot.sim.search.flat_mc import make_player
from manabot.verify.checkpoint_scenarios import main, score_checkpoint
from manabot.verify.scenarios import SCENARIOS, build_scenario_env
import managym
from tests.model.checkpoint_fixture import read_checkpoint, write_checkpoint


def _checkpoint(
    tmp_path: Path, name: str, *, config: ObservationConfig | None = None
) -> Path:
    torch.set_num_threads(1)
    torch.manual_seed(17)
    scenario = SCENARIOS[name]
    space = ObservationSpace(config or ObservationConfig(max_actions=64))
    agent = ActorCritic(space, ModelConfig(hidden_dim=8, num_attention_heads=2))
    path = tmp_path / f"{name}.pt"
    save_checkpoint(
        agent,
        space,
        path,
        player_configs=Match(
            MatchConfig(
                hero_deck=scenario.hero_deck,
                villain_deck=scenario.villain_deck,
            )
        ).to_rust(),
    )
    return path


@pytest.mark.parametrize("name", SCENARIOS)
def test_bound_checkpoint_scores_and_replays(tmp_path: Path, name: str) -> None:
    checkpoint = _checkpoint(tmp_path, name)
    score, game = score_checkpoint(name, checkpoint, backend=resolve("torch"))
    assert score.status == "scored", score.error
    assert score.replay_passed and score.decisions > 0
    assert score.correct is not None
    assert game is not None
    repeated, repeated_game = score_checkpoint(
        name, checkpoint, backend=resolve("torch")
    )
    assert repeated.model_dump(exclude={"seconds"}) == score.model_dump(
        exclude={"seconds"}
    )
    assert repeated_game == game
    assert replay_games([game], require_terminal=False).passed
    if not game["terminated"]:
        assert not replay_games([game]).passed
    changed = deepcopy(game)
    changed["decisions"][0]["command"]["expected_revision"] += 1
    assert not replay_games([changed], require_terminal=False).passed
    changed = deepcopy(game)
    changed["scenario_root"]["source_sha256"] = "wrong"
    with pytest.raises(ValueError, match="version/source"):
        replay_games([changed], require_terminal=False)
    # A root recorded before the world label was removed carries it.
    labelled = deepcopy(game)
    labelled["scenario_root"]["world"] = "w17"
    del labelled["game_trace_sha256"]
    labelled["game_trace_sha256"] = canonical_sha256(labelled)
    assert replay_games([labelled], require_terminal=False).passed


def test_wrong_world_setup_and_capacity_fail_admission(tmp_path: Path) -> None:
    name = next(iter(SCENARIOS))
    path = _checkpoint(tmp_path, name)
    other = list(SCENARIOS)[1]
    score, _ = score_checkpoint(other, path, backend=resolve("torch"))
    assert score.status == "failed" and score.correct is None
    assert "setup differs" in (score.error or "")
    data = read_checkpoint(path, weights_only=False)
    data["world_binding"]["policy_input_version"] = 1
    write_checkpoint(data, path)
    score, game = score_checkpoint(name, path, backend=resolve("torch"))
    assert score.status == "failed" and game is None
    assert "policy_input_version" in (score.error or "")
    path = _checkpoint(tmp_path, name, config=ObservationConfig(max_actions=1))
    score, _ = score_checkpoint(name, path, backend=resolve("torch"))
    assert score.status == "failed" and score.correct is None
    assert "capacity" in (score.error or "").lower()


def test_replay_accepts_a_scenario_trace_with_historical_relation_capacity(
    tmp_path: Path,
) -> None:
    name = next(iter(SCENARIOS))
    path = _checkpoint(
        tmp_path,
        name,
        config=ObservationConfig(
            max_actions=64, max_permanents_per_player=40, max_relations=64
        ),
    )
    score, game = score_checkpoint(name, path, backend=resolve("torch"))
    assert score.status == "scored", score.error
    assert game is not None
    schema = game["world_binding"]["input_schema"]
    assert schema["relations"]["shape"][0] == 64
    # Before relations became configurable, the trace recorded only their shape.
    del game["observation_hypers"]["max_relations"]
    del game["game_trace_sha256"]
    game["game_trace_sha256"] = canonical_sha256(game)
    receipt = replay_games([game], require_terminal=False)
    assert receipt.passed and receipt.decisions == score.decisions > 0

    schema["agent_permanents"]["shape"][0] += 1
    with pytest.raises(
        ValueError, match="scenario world/setup/input mismatch.+agent_permanents"
    ):
        replay_games([game], require_terminal=False)


def test_cli_report_regenerates_without_checkpoint(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assignments = {name: str(_checkpoint(tmp_path, name)) for name in SCENARIOS}
    manifest = tmp_path / "checkpoints.json"
    manifest.write_text(json.dumps(assignments))
    out = tmp_path / "scores"
    monkeypatch.setattr(
        "sys.argv", ["scenarios", "--checkpoints", str(manifest), "--out", str(out)]
    )
    main()
    result = json.loads((out / "results.json").read_text())
    assert all(row["status"] == "scored" for row in result["scores"])
    original = file_sha256(out / "report.md")
    for path in assignments.values():
        Path(path).unlink()
    monkeypatch.setattr("sys.argv", ["scenarios", "--report-only", "--out", str(out)])
    main()
    assert file_sha256(out / "report.md") == original
    assert "Premise validation" in (out / "report.md").read_text()


def test_hidden_hand_swap_preserves_checkpoint_inputs_and_decision(
    tmp_path: Path,
) -> None:
    name = next(iter(SCENARIOS))
    path = _checkpoint(tmp_path, name)
    player, space = make_player(
        {"kind": "checkpoint", "path": str(path), "deterministic": True},
        seed=2,
        backend=TORCH_BACKEND,
    )
    env, observation = build_scenario_env(SCENARIOS[name], space, 2)
    try:
        action = player.act(env, observation)
        before = env._engine.state_digest()
        env._engine.scenario_clear_hand(1)
        for _ in range(2):
            env._engine.scenario_force_card_in_hand(1, "Mountain")
        changed = env.scenario_refresh()
        assert env._engine.state_digest() != before
        assert (
            managym.encode_observation_batch([observation], space.layout).to_bytes()
            == managym.encode_observation_batch([changed], space.layout).to_bytes()
        )
        assert player.act(env, changed) == action
    finally:
        env.close()


def test_command_cap_retains_failed_prefix(tmp_path: Path) -> None:
    name = next(iter(SCENARIOS))
    score, game = score_checkpoint(
        name, _checkpoint(tmp_path, name), max_steps=1, backend=resolve("torch")
    )
    assert score.status == "failed" and score.correct is None
    assert score.decisions == 1 and score.replay_passed
    assert "Command cap" in (score.error or "")
    assert game is not None and game["failure"]
