"""Resume a tracked Torch run on the same or a different device."""

from collections.abc import Callable, Iterator
from contextlib import contextmanager
import json
import os
from pathlib import Path
from unittest.mock import patch

from etude.train.read import read
from etude.train.state import RestoredState, read_state
from etude.train.tracking import Stopped, TrainingRun
import numpy as np
import pytest

from manabot.backends import resolve
from manabot.infra.identity import canonical_sha256, file_sha256
from manabot.policy.checkpoint import read_safetensors, write_safetensors
from manabot.policy.protocol import BackendPolicy
from manabot.training.loops import self_play as loop
from manabot.training.rollout.collection import Collector
from manabot.training.state.backend import (
    SelfPlayBackend,
    SelfPlayLearner,
    require_continuation,
)
from tests.fixtures.self_play import bounded_self_play, same_arrays
from tests.fixtures.training_records import recording


@pytest.fixture
def settings() -> loop.SelfPlay:
    pytest.importorskip("torch")
    recipe = bounded_self_play()
    return recipe.model_copy(
        update={
            "device": "cpu",
            "transitions": 4,
            # Even four low-advantage rows must populate the saved Adam state.
            "learning": recipe.learning.model_copy(update={"filter_scope": "actor"}),
            "model": recipe.model.model_copy(
                update={"hidden_dim": 32, "attention_layers": 1}
            ),
        }
    )


def attempt(root: Path, *, resume: bool = False) -> TrainingRun:
    return recording(
        experiment="test",
        run="portable",
        seed=19,
        clocks=loop.CLOCKS,
        directory=root / "track",
        resume=resume,
    )


def latest(root: Path) -> RestoredState:
    saved = read_state(root / "out/state")
    assert saved is not None
    return saved


def train(
    root: Path,
    settings: loop.SelfPlay,
    backend: SelfPlayBackend,
    *,
    updates: int,
    resume: bool = False,
) -> Path:
    with (
        patch.dict(os.environ, ETUDE_OUT=str(root / "out")),
        attempt(root, resume=resume) as run,
    ):
        return loop.self_play(settings, run, updates=updates, backend=backend)


def stop_after(
    root: Path, settings: loop.SelfPlay, backend: SelfPlayBackend, update: int
) -> None:
    stop = root / "stop"
    with (
        patch.dict(os.environ, ETUDE_OUT=str(root / "out"), ETUDE_STOP_FILE=str(stop)),
        pytest.raises(Stopped),
        attempt(root) as run,
    ):
        steps = run.steps

        def request_stop(clock: str, *, to: int) -> Iterator[int]:
            for current in steps(clock, to=to):
                yield current
                if current == update:
                    stop.touch()

        with patch.object(run, "steps", request_stop):
            loop.self_play(settings, run, updates=update + 1, backend=backend)
    assert latest(root).record.at["updates"] == update


@contextmanager
def inspect_first_update(
    inspect: Callable[
        [
            SelfPlayLearner,
            BackendPolicy | None,
            Collector,
            loop.Counts,
            np.random.Generator,
        ],
        None,
    ],
) -> Iterator[None]:
    """Read the live state after restore and before the first resumed decision."""
    step = loop.step
    inspected = False

    def observed(
        settings: loop.SelfPlay,
        learner: SelfPlayLearner,
        ema: BackendPolicy | None,
        collector: Collector,
        counts: loop.Counts,
        rng: np.random.Generator,
        *,
        out: Path,
        backend: SelfPlayBackend,
        settings_digest: str | None = None,
    ) -> dict[str, object]:
        nonlocal inspected
        if not inspected:
            inspect(learner, ema, collector, counts, rng)
            inspected = True
        return step(
            settings,
            learner,
            ema,
            collector,
            counts,
            rng,
            out=out,
            backend=backend,
            settings_digest=settings_digest,
        )

    with patch.object(loop, "step", observed):
        yield
    assert inspected


def test_torch_cuda_sampling_on_cpu(tmp_path: Path, settings: loop.SelfPlay) -> None:
    backend = resolve("torch")
    root = tmp_path
    train(root, settings, backend, updates=1)
    folder = latest(root).path
    # CUDA collector and framework generators have opaque device-specific bytes.
    # Keep the real Torch learner and host save; model only the foreign RNG file.
    sampling = folder / "sampling.safetensors"
    keys, _ = read_safetensors(sampling)
    keys["rng.collector"] = np.arange(16, dtype=np.uint8)
    keys["rng.torch.cuda"] = keys["rng.collector"].copy()
    write_safetensors(sampling, keys, {})
    learner = folder / "learner.safetensors"
    arrays, header = read_safetensors(learner)
    write_safetensors(
        learner,
        arrays,
        header
        | {
            "sampling_domain": "torch:cuda",
            "sampling_sha256": file_sha256(sampling),
        },
    )
    intact = sampling.read_bytes()
    sampling.write_bytes(intact[:-1])
    with pytest.raises(ValueError, match="sampling_sha256"):
        train(root, settings, backend, updates=2, resume=True)
    assert latest(root).path == folder
    sampling.write_bytes(intact)

    def inspect(
        learner: SelfPlayLearner,
        ema: BackendPolicy | None,
        collector: Collector,
        counts: loop.Counts,
        rng: np.random.Generator,
    ) -> None:
        import torch

        assert counts.updates == 1
        seed = 19 + counts.updates
        expected_collector = backend.collection.CollectionSession(
            device="cpu", seed=seed + loop.COLLECTION_SEED
        )
        torch.testing.assert_close(
            collector.numerics.snapshot_rng(), expected_collector.snapshot_rng()
        )
        torch.testing.assert_close(
            torch.get_rng_state(), torch.Generator().manual_seed(seed).get_state()
        )

    with inspect_first_update(inspect):
        train(root, settings, backend, updates=2, resume=True)
    points = read(root / "track", "test", "portable").points(
        "run/sampling_reseeded", "updates"
    )
    assert list(zip(points.x, points.y, strict=True)) == [(2, 1)]
    cpu, _ = read_safetensors(latest(root).path / "sampling.safetensors")
    assert cpu.keys() == {"rng.torch.cpu", "rng.collector"}


def test_retired_mlx_sampling_domain_points_to_warm_start(
    tmp_path: Path, settings: loop.SelfPlay, monkeypatch: pytest.MonkeyPatch
) -> None:
    backend = resolve("torch")
    train(tmp_path, settings, backend, updates=1)
    folder = latest(tmp_path).path
    learner = folder / "learner.safetensors"
    arrays, header = read_safetensors(learner)
    write_safetensors(learner, arrays, header | {"sampling_domain": "mlx"})

    def unexpected_create(*args: object, **kwargs: object) -> None:
        pytest.fail("an MLX save must be refused before constructing a learner")

    monkeypatch.setattr(loop, "create", unexpected_create)
    with pytest.raises(
        ValueError, match="MLX training was removed.*warm-started.*policy checkpoint"
    ):
        train(tmp_path, settings, backend, updates=2, resume=True)

    assert latest(tmp_path).path == folder


@pytest.fixture
def legacy_save(tmp_path: Path, settings: loop.SelfPlay) -> RestoredState:
    """Write the former Etude object-registered save without model or readings."""
    from manabot.backends.torch.learner import Learner

    backend = resolve("torch")
    with (
        patch.dict(os.environ, ETUDE_OUT=str(tmp_path / "out")),
        loop.device_settings(settings, backend=backend),
        attempt(tmp_path) as run,
    ):
        learner, ema = loop.create(settings, seed=run.seed, backend=backend)
        assert isinstance(learner, Learner) and ema is not None
        counts = loop.Counts()
        run.resume(
            learner=learner.agent, optimizer=learner.optimizer, ema=ema, extra=counts
        )
        for update in run.steps("updates", to=1):
            counts.updates = update
            run.log({}, **loop.clocks(counts))
            run.save()
    saved = latest(tmp_path)
    assert set(saved.record.files.values()) == {"learner.pt", "ema.pt", "optimizer.pt"}
    return saved


def test_legacy_torch_save_is_refused(
    tmp_path: Path, legacy_save: RestoredState, settings: loop.SelfPlay
) -> None:
    # Early saves also lacked the model settings and input readings.
    record_path = legacy_save.path / "state.json"
    record = json.loads(record_path.read_bytes())
    del record["extra"]["model"]
    record_path.write_text(json.dumps(record))
    pointer = tmp_path / "out/state/current.json"
    original = {p: file_sha256(p) for p in (*legacy_save.path.iterdir(), pointer)}

    backend = resolve("torch")
    state = require_continuation(backend)
    with (
        patch.dict(os.environ, ETUDE_OUT=str(tmp_path / "out")),
        loop.device_settings(settings, backend=backend),
        attempt(tmp_path, resume=True) as run,
    ):
        learner, ema = loop.create(settings, seed=41, backend=backend)
        assert ema is not None
        policies = (learner.agent, ema)
        before = [
            {k: v.copy() for k, v in state.policy_arrays(policy).items()}
            for policy in policies
        ]
        with pytest.raises(
            ValueError,
            match=r"learner\.pt.*resume it with manabot 0\.2\.5.*warm-started.*published policy",
        ):
            loop.resume_training(settings, run, backend, learner, ema)
        for policy, expected in zip(policies, before, strict=True):
            same_arrays(state.policy_arrays(policy), expected)
    assert all(file_sha256(p) == digest for p, digest in original.items())


def test_torch_cpu_safe_stop_matches_uninterrupted(
    tmp_path: Path, settings: loop.SelfPlay
) -> None:
    backend = resolve("torch")
    whole, split = tmp_path / "whole", tmp_path / "split"
    train(whole, settings, backend, updates=2)
    stop_after(split, settings, backend, 1)
    train(split, settings, backend, updates=2, resume=True)
    control, resumed = latest(whole), latest(split)
    for file in ("continuation.json", "sampling.safetensors"):
        assert (control.path / file).read_bytes() == (resumed.path / file).read_bytes()
    expected, manifest = read_safetensors(control.path / "learner.safetensors")
    actual, header = read_safetensors(resumed.path / "learner.safetensors")
    same_arrays(expected, actual)
    for metadata, saved in ((manifest, control), (header, resumed)):
        assert metadata.pop("counts_sha256") == canonical_sha256(saved.record.extra)
    assert manifest == header
    counts = loop.Counts.model_validate(control.record.extra)
    continued = loop.Counts.model_validate(resumed.record.extra)
    assert counts.updates == 2 and counts.optimizer_updates > 0
    assert counts.model_dump(exclude={"training_seconds"}) == continued.model_dump(
        exclude={"training_seconds"}
    )
