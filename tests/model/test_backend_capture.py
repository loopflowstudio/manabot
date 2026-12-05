"""Real captures replay the production update's flattened targets and loss."""

import json
from pathlib import Path
from typing import Any
from unittest.mock import patch

import numpy as np
import pytest
import torch

from experiments.tla_compile import check_parity
from manabot.backends import parity, resolve
from manabot.backends.parity import (
    check,
    installed_backends,
    main,
    minibatch_loss,
    minibatches,
)
from manabot.backends.torch.capture import capture
from manabot.backends.torch.checkpoint import load_checkpoint
from manabot.backends.torch.policy import ActorCritic
from manabot.infra.config import MatchConfig, ModelConfig, ObservationConfig
from manabot.infra.identity import file_sha256
from manabot.policy.checkpoint import from_torch_state
from manabot.policy.prepare import Prepared
from manabot.training.learning import DampedPolicyLearning
from manabot.training.loops.self_play import CLOCKS, SelfPlay
import managym
from tests.fixtures.layouts import layout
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
    report = check(source / "initial.pt", source, 2, 2, backend_name="torch", threads=1)
    assert not report.failures()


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
    agent, space = load_checkpoint(str(out / "initial.pt"))
    weights = from_torch_state(
        agent.config,
        space.config,
        {k: v.numpy() for k, v in agent.state_dict().items()},
        parameter_names=dict(agent.named_parameters()),
        readings=agent.readings,
    )
    policy, learner = resolve("torch").load(weights)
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
        loss = minibatch_loss(
            resolve("torch"),
            policy,
            learner,
            policy.prepare(obs),
            targets,
            settings,
        )
        np.testing.assert_allclose(
            float(loss.detach()), recorded["loss"], atol=1e-5, rtol=1e-4
        )
        learner.set_learning_rate(settings.learning_rate)
        norm = learner.step(loss, settings.max_grad_norm)
        assert torch.isfinite(norm)
        rows += len(targets.actions)
    assert rows == json.loads((out / "capture.json").read_text())["learner_decisions"]


@pytest.mark.parametrize(
    ("backend", "device", "precision"),
    [
        ("torch", "cpu", "float32"),
        ("torch", "mps", "bfloat16"),
        ("mlx", "mps", "bfloat16"),
    ],
)
def test_parity_cli_keeps_execution_target_after_step(
    captured: Path, tmp_path: Path, backend: str, device: str, precision: str
) -> None:
    if backend not in installed_backends():
        pytest.skip(f"requires {backend}")
    if device == "mps" and not torch.backends.mps.is_available():
        pytest.skip("requires MPS")
    checkpoint = captured / "initial.pt"
    out = tmp_path / "report.json"
    threads = torch.get_num_threads()
    code = main(
        [
            str(checkpoint),
            "--capture",
            str(captured),
            "--backend",
            backend,
            "--device",
            device,
            "--precision",
            precision,
            "--bucketed",
            "--threads",
            "1",
            "--minibatches",
            "2",
            "--collection",
            "1",
            "--json",
            str(out),
        ]
    )
    receipt = json.loads(out.read_text())[backend]
    assert receipt["execution_error"] is None
    assert receipt["actual_device"] == receipt["requested_device"] == device
    assert receipt["observed_forward_dtype"] == precision
    assert receipt["bucketed_shapes"] and receipt["step_checked"]
    assert (
        receipt["minibatch_indices"] == [0, 1] and receipt["minibatches_checked"] == 2
    )
    assert receipt["collection_indices"] == [0] and receipt["collection_checked"] == 1
    assert receipt["checkpoint_sha256"] == file_sha256(checkpoint)
    assert receipt["threads"] == 1 and torch.get_num_threads() == threads
    assert code == int(bool(receipt["failures"]))
    if precision == "float32":
        assert not receipt["failures"]


def test_empty_collection_cannot_pass(captured: Path) -> None:
    report = check(
        captured / "initial.pt", captured, 1, 0, backend_name="torch", threads=1
    )
    assert report.failures() == ["collection samples"]


def test_nonfinite_collection_output_cannot_pass(
    captured: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    forward = ActorCritic.forward_distribution

    def nonfinite(
        self: ActorCritic, batch: Prepared[torch.Tensor]
    ) -> tuple[torch.Tensor, torch.Tensor]:
        logits, values = forward(self, batch)
        # Only the tested policy's rows are bucketed; the reference runs PADDED.
        if batch.bucket_needs is not None and not self.training:
            values = torch.full_like(values, float("nan"))
        return logits, values

    monkeypatch.setattr(ActorCritic, "forward_distribution", nonfinite)
    report = check(
        captured / "initial.pt",
        captured,
        1,
        1,
        backend_name="torch",
        layout=layout(bucketed=True),
        threads=1,
    )
    assert "nonfinite collection value" in str(report.execution_error)
    assert "execution" in report.failures()


def test_loss_arithmetic_catches_a_backend_loss_bug(
    captured: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A loss that disagrees with the reference objective on the backend's own
    forward outputs fails the arithmetic gate, which every precision applies."""
    loss = parity.minibatch_loss

    def inflated(*args: Any) -> Any:
        value = loss(*args)
        # Only the tested policy's rows are bucketed; the reference runs PADDED.
        return value * 1.01 if args[3].bucket_needs is not None else value

    monkeypatch.setattr(parity, "minibatch_loss", inflated)
    report = check(
        captured / "initial.pt",
        captured,
        1,
        1,
        backend_name="torch",
        layout=layout(bucketed=True),
        threads=1,
    )
    assert report.forward_logits <= parity.TOLERANCES["float32"].logits
    assert "learner loss arithmetic" in report.failures()
