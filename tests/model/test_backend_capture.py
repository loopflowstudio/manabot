"""Real captures replay the production update's flattened targets and loss."""

from contextlib import nullcontext
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
import torch

from experiments.tla_compile import check_parity, evaluate_learner
from manabot.backends.torch.arrays import on_device
from manabot.backends.torch.capture import capture, minibatches
from manabot.backends.torch.checkpoint import load_checkpoint
from manabot.backends.torch.learner import Learner
from manabot.backends.torch.policy import ActorCritic
from manabot.infra.config import MatchConfig, ModelConfig, ObservationConfig
from manabot.policy.prepare import Prepared
from manabot.training.learning import DampedPolicyLearning
from manabot.training.loops.self_play import CLOCKS, SelfPlay, collection_layout
import managym
from tests.fixtures.training_records import recording


def make_capture(
    tmp_path_factory: pytest.TempPathFactory,
    *,
    memory: bool,
    collection_indices: tuple[int, ...] | None = None,
    learner_count: int | None = None,
) -> Path:
    tmp_path = tmp_path_factory.mktemp("backend-capture")
    settings = SelfPlay(
        match=MatchConfig(
            hero_deck={"Mountain": 8, "Gray Ogre": 8},
            villain_deck={"Forest": 8, "Llanowar Elves": 8},
        ),
        observation=ObservationConfig(
            max_decision_records=64,
            max_decision_reference_details=2048,
            max_decision_references=128,
            max_decision_members=512,
            decision_memory_include_own=True,
        )
        if memory
        else ObservationConfig(),
        batch_closure="exact-quota" if memory else "complete-games",
        learning_seats="one" if memory else "both",
        collection_rows=2,
        learner_rows=2,
        bootstrap_rows=2,
        model=ModelConfig(
            hidden_dim=8,
            num_attention_heads=2,
            value_kind="categorical_wdl" if memory else "scalar",
            policy_film=memory,
            decision_memory="gru" if memory else "none",
            value_aggregation="masked_mean",
            world=managym.WORLD_SETUP,
        ),
        streams=2,
        transitions=4,
        learning=DampedPolicyLearning(
            gradient="damped_policy",
            min_advantage=0,
            advantage_quantile=0,
            max_grad_norm=0.01,
            logit_z_loss=0.01 if memory else 0,
        ),
    )
    out = tmp_path / "capture"
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("ETUDE_OUT", str(tmp_path / "run"))
        with recording(
            experiment="capture-test",
            clocks=CLOCKS,
            seed=197,
            directory=tmp_path / "track",
        ) as run:
            capture(
                out,
                settings,
                run,
                collection_indices=collection_indices,
                learner_count=learner_count,
            )
    return out


@pytest.fixture(scope="module")
def captured(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return make_capture(tmp_path_factory, memory=False)


def test_capture_replays_interned_decision_memory(
    tmp_path_factory: pytest.TempPathFactory,
) -> None:
    source = make_capture(tmp_path_factory, memory=True)
    assert all(
        settings.logit_z_loss == 0.01 for _, _, settings, _ in minibatches(source, None)
    )
    retained = [obs.memory for obs, *_ in minibatches(source, None)]
    assert all(memory is not None for memory in retained)
    assert any(
        prefix.counts[0]
        for memory in retained
        if memory is not None
        for prefix in memory.prefixes
    )
    assert_recorded_losses(source)


def test_capture_replays_both_seat_update(captured: Path) -> None:
    out = captured
    assert all(
        settings.logit_z_loss == 0 for _, _, settings, _ in minibatches(out, None)
    )
    meta = json.loads((out / "capture.json").read_text())
    assert meta["calls"] > 0 and meta["minibatches"] > 1
    assert meta["engine"] >= 0
    assert all(
        call["forward"] > 0 for call in json.loads((out / "calls.json").read_text())
    )
    assert_recorded_losses(out)


def test_same_row_parity_detects_a_changed_critic(
    tmp_path_factory: pytest.TempPathFactory,
) -> None:
    captured = make_capture(
        tmp_path_factory, memory=False, collection_indices=(1, 3), learner_count=1
    )
    calls = json.loads((captured / "calls.json").read_text())
    meta = json.loads((captured / "capture.json").read_text())
    assert meta["minibatches"] == 1
    assert meta["collection_policy"] > sum(
        call["prepare"] + call["forward"] for call in calls
    )
    settings = SelfPlay.model_validate_json((captured / "settings.json").read_text())
    forward = ActorCritic._forward_distribution_body

    def shifted(
        self: ActorCritic, obs: Prepared[torch.Tensor], programs: torch.Tensor | None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        logits, values = forward(self, obs, programs)
        return logits, values + 0.25

    report = check_parity(
        captured,
        settings,
        patch.object(ActorCritic, "_forward_distribution_body", shifted),
    )
    assert [row["call"] for row in report["collection"]] == [1, 3]
    assert report["within_eager_repeat"] is False
    assert report["learner"]["eager_repeat"]["values"] == 0.0
    assert report["learner"]["candidate"]["values"] == pytest.approx(0.25)
    assert all(row["candidate"]["values"] > 0.24 for row in report["collection"])


def assert_recorded_losses(out: Path) -> None:
    config = SelfPlay.model_validate_json((out / "settings.json").read_text())
    layout = collection_layout(config)
    agent, _ = load_checkpoint(str(out / "initial.pt"))
    device = torch.device("cpu")
    learner = Learner(agent.train(), device, precision="float32", minibatch_rows=2)
    rows = 0
    for obs, targets, settings, recorded in minibatches(out, None):
        assert targets.actions.shape == targets.advantages.shape
        expected = (
            (len(targets.actions), 3)
            if agent.config.value_kind == "categorical_wdl"
            else targets.actions.shape
        )
        assert targets.value_targets.shape == expected
        assert len(targets.actions) <= 2
        evidence = evaluate_learner(
            learner,
            on_device(agent.prepare(obs, layout=layout), device),
            targets,
            settings,
        )
        np.testing.assert_allclose(
            evidence.loss, recorded["loss"], atol=1e-5, rtol=1e-4
        )
        rows += len(targets.actions)
    assert rows == json.loads((out / "capture.json").read_text())["learner_decisions"]


def test_empty_collection_cannot_pass(captured: Path, tmp_path: Path) -> None:
    settings = SelfPlay.model_validate_json((captured / "settings.json").read_text())
    (tmp_path / "initial.pt").write_bytes((captured / "initial.pt").read_bytes())
    (tmp_path / "calls.json").write_text("[]")
    with pytest.raises(ValueError, match="no collection calls"):
        check_parity(tmp_path, settings, nullcontext())


def test_nonfinite_collection_output_cannot_pass(captured: Path) -> None:
    settings = SelfPlay.model_validate_json((captured / "settings.json").read_text())
    forward = ActorCritic._forward_distribution_body

    def nonfinite(
        self: ActorCritic, obs: Prepared[torch.Tensor], programs: torch.Tensor | None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        logits, values = forward(self, obs, programs)
        return logits, torch.full_like(values, float("nan"))

    with pytest.raises(ValueError, match="nonfinite"):
        check_parity(
            captured,
            settings,
            patch.object(ActorCritic, "_forward_distribution_body", nonfinite),
        )
