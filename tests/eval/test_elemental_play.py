"""Elemental groups: split into per-deal legs, merged back with failures retained."""

from pathlib import Path
from typing import Literal

from etude.checkpoints import CheckpointRef
from etude.errors import RetryRequested
from etude.eval.records import Code, Match, checkpoint_player
from etude.eval.result import Result
from etude.records import ArtifactRef
import numpy as np
import pytest
import torch

from experiments import elemental_play
from experiments.elemental_grid import Group
from experiments.elemental_play import Conditions, heuristic_code
from manabot.backends.torch.checkpoint import save_checkpoint
from manabot.backends.torch.policy import ActorCritic
from manabot.env.match import Match as EnvMatch
from manabot.env.observation import ObservationSpace
from manabot.eval.agents import ForwardError, PolicyCache
from manabot.eval.pairing import PairingSpec
from manabot.infra.config import ModelConfig
from manabot.infra.identity import file_sha256
from manabot.policy.prepare import Prepared
from manabot.sim.heuristic import HEURISTIC_VERSION
from manabot.sim.matchup import AuthoredMatchup
import managym
from tests.eval.policy_fixture import stub_evaluator


@pytest.mark.parametrize(
    ("model_deck", "model_seat", "leg", "mode"),
    [
        ("elemental_ur", 0, 0, "cross"),
        ("elemental_ur", 1, 3, "cross"),
        ("elemental_bg", 1, 5, "all"),
    ],
)
def test_group_splits_into_one_leg_per_deal(
    model_deck: str, model_seat: Literal[0, 1], leg: int, mode: str
) -> None:
    group = Group(
        model_deck=model_deck,
        heuristic_deck="elemental_bg",
        model_seat=model_seat,
        deals=(7, 9),
    )
    match = Match[Conditions](
        players=(heuristic_code(), heuristic_code()),
        config=Conditions(kind="full", deck=model_deck, groups=(group,)),
    )
    found = elemental_play.deal_matches(match)
    assert [spec.deal for _, spec in found] == [7, 9]
    assert len({deal.key for deal, _ in found}) == 2
    for deal, spec in found:
        assert deal.config["group"] == match.key
        assert (spec.leg_indices, spec.matchup_mode, spec.legs) == ((leg,), mode, 1)
        decks = spec.matchup.decks(leg)
        assert decks[model_seat] == model_deck


def test_group_without_a_valid_game_fails() -> None:
    spec = PairingSpec(
        matchup=AuthoredMatchup(
            pack_key="elemental-world-v2", role_a="elemental_ur", role_b="elemental_bg"
        ),
        deal=7,
        matchup_mode="cross",
        game_seconds=1.0,
        arena="elemental",
        leg_indices=(3,),
    )
    invalid = Result(tables={"plays": [{"seat": 0, "valid": False, "score": None}]})
    with pytest.raises(ValueError, match="no valid replayed games"):
        elemental_play.group_result("full", [spec], [invalid])
    valid = Result(tables={"plays": [{"seat": 0, "valid": True, "score": 1.0}]})
    [row] = elemental_play.group_result("full", [spec], [valid]).tables["games"]
    assert (row["unit"], row["deal"]) == ("full", 7)


@pytest.mark.parametrize("error_type", [RetryRequested, RuntimeError])
def test_group_retries_after_a_failed_forward(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    error_type: type[BaseException],
) -> None:
    torch.set_num_threads(1)
    space = ObservationSpace()
    model = ActorCritic(
        space,
        ModelConfig(hidden_dim=8, num_attention_heads=2, world=managym.WORLD_SETUP),
    )
    path = tmp_path / "policy.safetensors"
    matchup = AuthoredMatchup(
        pack_key="elemental-world-v2", role_a="elemental_ur", role_b="elemental_bg"
    )
    save_checkpoint(
        model, space, path, player_configs=EnvMatch(matchup.match()).to_rust()
    )
    ref = CheckpointRef(
        address="fixture/policy",
        artifact=ArtifactRef(
            uri=path.as_uri(), sha256=file_sha256(path), size_bytes=path.stat().st_size
        ),
    )
    match = Match[Conditions](
        players=(
            checkpoint_player(ref),
            Code(name="heuristic", config={"version": HEURISTIC_VERSION}),
        ),
        config=Conditions(
            kind="subset",
            deck="elemental_ur",
            groups=(
                Group(
                    model_deck="elemental_ur",
                    heuristic_deck="elemental_bg",
                    model_seat=1,
                    deals=(7, 8),
                ),
            ),
        ),
    )
    output = tmp_path / "launched"
    monkeypatch.setenv("ETUDE_OUTPUT_DIR", str(output))
    failing = True

    def forward(batch: Prepared[np.ndarray]) -> np.ndarray:
        if failing:
            raise error_type("controlled failure")
        return np.zeros(batch.legal.shape, dtype=np.float32)

    policies = PolicyCache(
        lambda ref, precision: stub_evaluator(ref, precision, forward)
    )
    outcomes: list[object] = []

    def play() -> object:
        outcomes.clear()
        elemental_play.play_batch(
            [match],
            lambda found, outcome: outcomes.append((found.key, outcome)),
            policies_for=lambda target: policies,
        )
        [(key, outcome)] = outcomes
        assert key == match.key
        return outcome

    failed = play()
    # Policy failures end the group; only native game errors make invalid legs.
    assert isinstance(
        failed, RetryRequested if error_type is RetryRequested else ForwardError
    )
    assert "controlled failure" in str(failed)

    failing = False
    result = play()
    assert isinstance(result, Result)
    behaviour = result.tables["behaviour"]
    assert [(row["seat"], row["game_seat"], row["deal"]) for row in behaviour] == [
        (0, 1, 7),
        (0, 1, 8),
    ]
    assert all(row["unit"] == "subset" and row["games"] == 1 for row in behaviour)
    games = result.tables["games"]
    assert [(row["deal"], row["seat"], row["game_seat"]) for row in games] == [
        (7, 0, 1),
        (7, 1, 0),
        (8, 0, 1),
        (8, 1, 0),
    ]
    assert all(row["valid"] and row["score"] is not None for row in games)
    assert len(result.blobs) == 2
    assert not list(output.rglob("failures/*.jsonl"))
