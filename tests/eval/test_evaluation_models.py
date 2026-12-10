import json
from pathlib import Path

from pydantic import ValidationError
import pytest

from manabot.backends.torch.checkpoint import BACKEND as TORCH_BACKEND
from manabot.env.match import Match
from manabot.env.observation import ObservationSpace
from manabot.infra.config import ObservationConfig
from manabot.infra.identity import canonical_sha256
from manabot.infra.provenance import process_fingerprints, runtime_fingerprints
from manabot.sim.guidance import build_registered_player
from manabot.sim.matchup import selected_match
from manabot.sim.registration import EvalCompute, EvalComputeV1, PlayerRegistration
import managym

ROOT = Path(__file__).resolve().parents[2]


def checkpoint_registration(**update: object) -> PlayerRegistration:
    """A complete checkpoint registration whose bytes are not on disk."""
    registration = PlayerRegistration(
        player_id="fixture-checkpoint-v1",
        display_name="fixture",
        role="challenger",
        runner_kind="checkpoint",
        player_spec={
            "kind": "checkpoint",
            "deterministic": True,
            "device": "cpu",
            "batch_size": 1,
        },
        compute_class_id="policy-cpu-batch1-v1",
        information_boundary="acting-viewer-history-only-v1",
        world="w2",
        content_suite="w2-interactive-mirror-v1",
        observation_abi_sha256="a" * 64,
        action_abi_sha256="c" * 64,
        matchup_sha256="d" * 64,
        checkpoint_sha256="b" * 64,
        checkpoint_bytes=1,
        parameter_count=1,
        training_seed=1,
        artifact_id="fixture-only",
        evidence_class="fixture",
        player_seed_derivation_id="arena-pair-deal-player-v1",
    )
    return registration.model_copy(update=update)


def test_dpuct_registration_requires_every_effective_parameter() -> None:
    candidate = json.loads(
        (ROOT / "tests/fixtures/int-6-dpuct-32-w4-v1.json").read_text()
    )
    candidate["player_spec"].pop("c_puct")
    with pytest.raises(ValidationError, match="fully explicit"):
        PlayerRegistration.model_validate(candidate)


def test_dpuct_registration_and_factory_echo_frozen_semantics() -> None:
    candidate = PlayerRegistration.model_validate(
        json.loads((ROOT / "tests/fixtures/int-6-dpuct-32-w4-v1.json").read_text())
    )
    player, observation_space = build_registered_player(
        candidate, seed=7, backend=TORCH_BACKEND
    )
    assert observation_space is None
    assert player.simulations == 32
    assert player.worlds == 4
    assert player.c_puct == 1.5
    assert player.max_steps == 2000
    assert player.branch_driver_id == "full_clone/current_game_v1"
    assert not player.branch_audit


def test_checkpoint_candidate_missing_bytes_fails_closed() -> None:
    registration = checkpoint_registration()
    with pytest.raises(FileNotFoundError, match="unavailable"):
        build_registered_player(registration, seed=1, backend=TORCH_BACKEND)


def test_frozen_compute_and_player_identity_stays_readable() -> None:
    player = checkpoint_registration()
    v1 = EvalComputeV1(
        version="shared-eval-v1",
        device="cpu",
        dtype="float32",
        max_active_games=64,
        max_batch_rows=64,
        max_delay_seconds=0.005,
        resident_model_bytes=2**30,
        request_seconds=60,
        cache_catalog=True,
        resident=True,
    )
    data = {
        **player.model_dump(),
        "player_spec": {
            **player.player_spec,
            "batch_size": 64,
            "execution": v1.model_dump(),
        },
        "compute_class_id": v1.identity,
    }
    retained = PlayerRegistration.model_validate(data)
    assert retained.model_dump() == data
    assert retained.compute_class_id == v1.identity
    assert v1.identity != EvalCompute().identity


def test_runtime_fingerprints_reuse_the_catalog_without_reusing_match_or_abi() -> None:
    first = runtime_fingerprints()
    hits = process_fingerprints.cache_info().hits
    setup = selected_match().model_copy(update={"decklists": "closed"})
    space = ObservationSpace(ObservationConfig(max_actions=64))
    second = runtime_fingerprints(match_config=setup, observation_space=space)
    assert process_fingerprints.cache_info().hits == hits + 1
    game = managym.Env(seed=11, skip_trivial=True)
    game.reset(Match(setup).to_rust())
    content = game.content_pack_manifest()
    assert first["content_manifest_sha256"] == second["content_manifest_sha256"]
    assert second["content_manifest_sha256"] == canonical_sha256(content)
    assert second["matchup"] == setup.model_dump()
    for key in ("matchup_sha256", "observation_abi_sha256", "action_abi_sha256"):
        assert first[key] != second[key]
