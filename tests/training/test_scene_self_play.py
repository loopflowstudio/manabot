"""Exercise Scene through native self-play, rollout admission and Adam."""

from collections.abc import Iterator
from contextlib import ExitStack, contextmanager, nullcontext
from dataclasses import fields, is_dataclass, replace
from functools import partial
from hashlib import sha256
import json
from pathlib import Path
from statistics import median
import sys
from time import perf_counter
from typing import Any
from unittest.mock import Mock, patch

from etude.experiment import observe
from etude.train.state import read_state
import numpy as np
from pydantic import ValidationError
import pytest
import torch
from torch.nn.attention import SDPBackend, sdpa_kernel

from experiments import tla_frontier, tla_scene_scale, tla_scene_timing
from manabot.backends.torch.arrays import array_fields, on_device
from manabot.backends.torch.checkpoint import TorchBackend
from manabot.backends.torch.collection import CollectionSession
from manabot.backends.torch.learner import Learner
from manabot.backends.torch.rl import policy_logs
from manabot.backends.torch.rollout import AdmittedRollout
from manabot.backends.torch.runtime import create_scene_policy
from manabot.backends.torch.scene_policy import SceneInference, ScenePolicy
from manabot.env.failures import CaptureScope, RecordedVectorEnv, capture_scope
from manabot.env.match import Match, Reward
from manabot.infra.config import ModelConfig, RewardConfig
from manabot.infra.identity import canonical_sha256
from manabot.recipes import tla_trophy
from manabot.recipes.builders import gray_ogre_self_play
from manabot.recipes.tla_trophy_pools import POOLS, corpus_input, corpus_path
from manabot.scene import rows as scene_rows
from manabot.scene.checkpoint import SceneVocabulary, scene_architecture, training_input
from manabot.scene.config import Encoder, SceneConfig
from manabot.scene.input import (
    PreparedScene,
    ProgramRanges,
    ProgramTable,
    Vocabulary,
    program_vocabulary,
)
from manabot.scene.rows import SceneRows, SceneSpace
from manabot.training.learning import DampedPolicyLearning, Precision
from manabot.training.loops.self_play import CLOCKS, SelfPlay, root_match, self_play
from manabot.training.rollout.collection import close_collector, collect, open_collector
from manabot.training.rollout.numerics import SampledRows
from manabot.training.scene_collection_check import (
    PARITY_REGROUP,
    assert_grouping_parity,
    assert_scene_parity,
    parity_rows,
    report_critic_roundoff,
)
from manabot.training.state import game_errors, training_setup
from manabot.training.state.game_errors import (
    GameAttempt,
    GameErrorLimit,
    GameErrorPolicy,
    append_attempt,
    open_ledger,
)
from manabot.training.state.run_record import resolved_settings
from manabot.training.updates.damped_policy import update_damped_iteration
from manabot.training.updates.targets import compute_batch_targets
import managym
from managym._managym import _Scene, _scene
from managym.recording import GameRecord
from tests.fixtures.training_records import recording
from tests.training.test_tla_trophy_recipe import fixture_pools
from tests.training.test_two_seat_learning import _agent, _collector

WORD = "(1, 1234567)"
ERROR = f"unadmitted Scene program word {WORD}"


@pytest.mark.parametrize(
    "scene",
    [
        SceneConfig(16, 2, depth=1, encoder=encoder, card_frames=frames)
        for encoder in ("gru", "transformer")
        for frames in (False, True)
    ]
    + [SceneConfig(16, 2, depth=1, program_depth=6, mlp_mult=4)],
    ids=["gru", "gru-frames", "transformer", "transformer-frames", "custom-allocation"],
)
def test_scene_publishes_and_resumes_without_learner_milestones(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, scene: SceneConfig
) -> None:
    base = gray_ogre_self_play(horizon=4)
    assert base.checkpoint_learner is True
    values = base.model_dump(exclude={"checkpoint_learner", "model"}) | {
        "scene": scene,
        "learning": DampedPolicyLearning(gradient="damped_policy", ema=0.999),
        "transitions": 4,
        "checkpoint_every": 1,
    }
    with pytest.raises(ValidationError, match="Scene has no fork reader"):
        SelfPlay.model_validate(values | {"checkpoint_learner": True})
    settings = SelfPlay.model_validate(values)
    dumped = settings.model_dump()
    assert dumped["checkpoint_learner"] is False
    assert dumped["model"] is None
    recorded = resolved_settings(settings)
    assert "model" not in recorded and recorded["scene"] is not None

    out = tmp_path / "out"
    monkeypatch.setenv("ETUDE_OUT", str(out))
    record = partial(
        recording,
        experiment="test",
        run="scene",
        clocks=CLOCKS,
        directory=tmp_path / "track",
    )
    for update in (1, 2):
        with record(resume=update > 1) as run:
            policy = self_play(settings, run, updates=update)
        assert policy.name == f"{update:08d}-ema.safetensors" and policy.is_file()
        raw = policy.with_name(f"{update:08d}-raw.safetensors")
        restored, space = TorchBackend().load_policy(raw)
        assert isinstance(restored, ScenePolicy)
        assert restored.config == scene
        assert isinstance(space, SceneSpace) and space.card_frames is scene.card_frames
        assert not list(policy.parent.glob("*-learner.safetensors"))
        saved = read_state(out / "state")
        assert saved is not None and saved.record.at["updates"] == update
        assert (saved.path / "learner.safetensors").is_file()
        assert (saved.path / "continuation.json").is_file()


def test_pre_allocation_scene_save_admits_only_its_effective_shape(
    tmp_path: Path,
) -> None:
    scene = SceneConfig(16, 2, depth=1)
    base = gray_ogre_self_play(horizon=4)
    settings = SelfPlay.model_validate(
        base.model_dump(exclude={"checkpoint_learner", "model"})
        | {
            "scene": scene,
            "learning": DampedPolicyLearning(gradient="damped_policy", ema=0.999),
            "transitions": 4,
            "checkpoint_every": 1,
        }
    )

    def pre_allocation_hash(config: SceneConfig, vocabulary: Vocabulary) -> str:
        legacy = {
            key: value
            for key, value in scene_architecture(config).items()
            if key not in ("program_depth", "mlp_mult")
        }
        return canonical_sha256(
            {
                "architecture": legacy,
                "vocabulary": SceneVocabulary.from_vocabulary(vocabulary).model_dump(),
                "printed": vocabulary.catalog.card_bank,
            }
        )

    vocabulary = program_vocabulary(False)
    wide = SceneConfig(160, 5, depth=8)
    assert training_input(wide, vocabulary) == pre_allocation_hash(wide, vocabulary)
    assert training_input(replace(wide, mlp_mult=5), vocabulary) == training_input(
        wide, vocabulary
    )
    record = partial(
        recording,
        experiment="test",
        run="legacy-scene",
        clocks=CLOCKS,
        directory=tmp_path,
    )
    with (
        patch.object(training_setup, "training_input", pre_allocation_hash),
        record() as run,
    ):
        assert self_play(settings, run, updates=1).name == "00000001-ema.safetensors"
    for changed in (replace(scene, program_depth=6), replace(scene, mlp_mult=4)):
        with (
            record(resume=True) as run,
            pytest.raises(
                ValueError, match="resumed Scene architecture or input differs"
            ),
        ):
            self_play(settings.model_copy(update={"scene": changed}), run, updates=2)
    with record(resume=True) as run:
        assert self_play(settings, run, updates=2).name == "00000002-ema.safetensors"


def _parity_policy(
    size: tla_frontier.SizeLabel, *, card_frames: bool = False
) -> ScenePolicy:
    torch.manual_seed(609)
    network = tla_frontier.model(size)
    return ScenePolicy(
        network.hidden_dim,
        network.num_attention_heads,
        depth=network.attention_layers,
        encoder="gru",
        card_frames=card_frames,
    )


PARITY_DEVICES = [
    ("cpu", "float32", 1e-6),
    pytest.param(
        "cuda",
        "bf16",
        2e-3,
        marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA"),
    ),
]


@pytest.mark.parametrize("card_frames", [False, True])
@pytest.mark.parametrize("encoder", ["gru", "transformer"])
@pytest.mark.parametrize(("device", "precision", "atol"), PARITY_DEVICES)
def test_train_mode_collection_and_learner_agree_before_and_after_update(
    device: str,
    precision: Precision,
    atol: float,
    card_frames: bool,
    encoder: Encoder,
    tmp_path: Path,
) -> None:
    backend = TorchBackend()
    # Require FlashAttention through the jagged program forward and backward.
    attention = (
        sdpa_kernel(SDPBackend.FLASH_ATTENTION) if device == "cuda" else nullcontext()
    )
    with backend.runtime.scoped(1, precision, device), attention:
        if device == "cuda":
            assert not torch.backends.cudnn.allow_tf32
        torch.manual_seed(609)
        model = ScenePolicy(
            160 if device == "cuda" else 30,
            5,
            depth=2,
            encoder=encoder,
            card_frames=card_frames,
        )
        assert_scene_parity(model, device, precision, atol, tmp_path)


@pytest.mark.parametrize("card_frames", [False, True])
@pytest.mark.parametrize("encoder", ["gru", "transformer"])
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA BF16")
def test_blackwell_scene_study_parity(
    encoder: Encoder,
    card_frames: bool,
    tmp_path: Path,
) -> None:
    backend = TorchBackend()
    with (
        backend.runtime.scoped(1, "bf16", "cuda"),
        sdpa_kernel(SDPBackend.FLASH_ATTENTION),
    ):
        assert not torch.backends.cudnn.allow_tf32
        torch.manual_seed(609)
        model = ScenePolicy(160, 5, depth=8, encoder=encoder, card_frames=card_frames)
        assert_scene_parity(
            model,
            "cuda",
            "bf16",
            2e-3,
            tmp_path,
            regroup=PARITY_REGROUP,
            check_printings=check_printing_gradients,
        )


@pytest.mark.parametrize(
    "scene",
    [
        pytest.param(SceneConfig(64, 4, 2, "gru"), id="w64l2-gru"),
        pytest.param(
            SceneConfig(64, 4, 2, "gru", card_frames=True), id="w64l2-gru-frames"
        ),
        pytest.param(SceneConfig(160, 5, 8, "gru"), id="w160l8-gru"),
        pytest.param(SceneConfig(160, 5, 8, "transformer"), id="w160l8-transformer"),
        pytest.param(SceneConfig(160, 5, 4, "gru"), id="w160l4-gru"),
        pytest.param(SceneConfig(256, 4, 8, "gru"), id="w256l8-gru"),
        pytest.param(SceneConfig(384, 6, 4, "gru"), id="w384l4-gru"),
        pytest.param(SceneConfig(384, 6, 8, "gru"), id="w384l8-gru"),
        pytest.param(SceneConfig(384, 6, 8, "transformer"), id="w384l8-transformer"),
    ],
)
@pytest.mark.parametrize(("device", "precision", "atol"), PARITY_DEVICES)
def test_scene_collection_and_learner_agree_at_training_sizes(
    device: str,
    precision: Precision,
    atol: float,
    scene: SceneConfig,
    tmp_path: Path,
) -> None:
    backend = TorchBackend()
    with backend.runtime.scoped(1, precision, device):
        torch.manual_seed(609)
        model = create_scene_policy(SceneSpace(card_frames=scene.card_frames), scene)
        assert_scene_parity(
            model,
            device,
            precision,
            atol,
            tmp_path,
            check_printings=check_printing_gradients
            if (scene.width, scene.depth) == (160, 8)
            else None,
        )


@pytest.mark.parametrize(
    "config",
    [
        SceneConfig(160, 5, depth=8, program_depth=6),
        SceneConfig(384, 6, depth=8, program_depth=6, mlp_mult=4),
    ],
    ids=["head32", "head64"],
)
def test_scene_allocation_collection_and_learner_agree(
    config: SceneConfig,
    tmp_path: Path,
) -> None:
    backend = TorchBackend()
    with backend.runtime.scoped(1, "float32", "cpu"):
        torch.manual_seed(609)
        model = create_scene_policy(SceneSpace(), config)
        assert_scene_parity(
            model,
            "cpu",
            "float32",
            1e-6,
            tmp_path,
            regroup=PARITY_REGROUP,
        )


def test_bf16_regrouping_and_kernel_changes_only_relax_critic_roundoff() -> None:
    legal = torch.ones((2, 1), dtype=torch.bool)
    logs = torch.zeros((2, 1))
    values = torch.tensor([[0.10], [0.16]])
    sampled = SampledRows(
        np.zeros(2, dtype=np.int64),
        np.zeros(2, dtype=np.float32),
        values.flatten().numpy(),
        logs.numpy(),
        None,
        None,
    )
    regroup = (1, 0)
    regrouped = values.flip(0)

    def check(
        logs: torch.Tensor,
        values: torch.Tensor,
        order: tuple[int, ...] = (),
        *,
        different_kernel: bool = False,
    ) -> None:
        assert_grouping_parity(
            sampled,
            logs,
            values,
            legal,
            label="fixture",
            atol=2e-3,
            precision="bf16",
            regroup=order,
            different_kernel=different_kernel,
        )

    check(logs, regrouped + 4e-3, regroup)
    check(logs, values + 4e-3, different_kernel=True)
    with pytest.raises(AssertionError):
        check(logs, values + 1.1e-2, different_kernel=True)
    with pytest.raises(AssertionError):
        check(logs + 4e-3, values, different_kernel=True)
    with pytest.raises(AssertionError):
        check(logs, values + 4e-3, ())  # Same grouping stays strict.
    with pytest.raises(AssertionError):
        check(logs + 4e-3, regrouped, regroup)  # Regrouped legal logs stay strict.
    with pytest.raises(AssertionError):
        check(logs, values, regroup)  # Swapped critic rows must still fail.


def test_critic_roundoff_logs_float32_distances_on_real_scene_rows(
    capsys: pytest.CaptureFixture[str],
) -> None:
    with TorchBackend().runtime.scoped(1, "float32", "cpu"), torch.no_grad():
        torch.manual_seed(609)
        model = create_scene_policy(SceneSpace(), SceneConfig(64, 4, 2)).train()
        _, rows = parity_rows()
        full = on_device(model.prepare_admitted(rows), "cpu")
        subset = on_device(
            model.prepare_admitted(rows.select(np.asarray(PARITY_REGROUP))), "cpu"
        )
        with torch.autocast("cpu", dtype=torch.bfloat16):
            _, full_values = model.forward_distribution(full)
            _, subset_values = model.forward_distribution(subset)
            report_critic_roundoff(
                model.forward_distribution,
                full,
                subset,
                full_values,
                subset_values,
                label="fixture",
            )
    assert "fixture critic vs float32: full=" in capsys.readouterr().out


def test_bf16_scene_gate_checks_regrouping_without_float32_reference(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # Use CPU autocast for this fixture without advertising BF16 CPU training.
    with (
        TorchBackend().runtime.scoped(1, "bf16", "cpu"),
        patch("manabot.backends.torch.learner.validate_precision"),
        patch("manabot.backends.torch.precision.validate_precision"),
    ):
        torch.manual_seed(609)
        model = create_scene_policy(SceneSpace(), SceneConfig(64, 4, 2))
        forward = model.forward_distribution

        def without_reference(
            inputs: PreparedScene,
            *,
            inference: SceneInference | None = None,
        ) -> tuple[torch.Tensor, torch.Tensor]:
            if not torch.is_autocast_enabled("cpu"):
                raise RuntimeError("float32 math attention failed")
            return forward(inputs, inference=inference)

        with patch.object(model, "forward_distribution", side_effect=without_reference):
            assert_scene_parity(
                model, "cpu", "bf16", 2e-3, tmp_path, regroup=PARITY_REGROUP
            )

    output = capsys.readouterr().out
    assert "critic float32 reference unavailable:" in output
    assert "RuntimeError: float32 math attention failed" in output
    assert "fused Adam steps=1 cache=warm regrouped learner_rows=5" in output


def check_printing_gradients(
    model: ScenePolicy,
    definitions: tuple[int, ...],
    step: int,
) -> None:
    def reference(definition: int) -> torch.Tensor:
        ranges = ProgramRanges(model.config.encoder, model.vocabulary.catalog)
        rows = [
            ranges.reference(program)
            for program in model.vocabulary.catalog.printed[definition]
        ]
        table = ranges.table(partial(torch.as_tensor, device=model.words.weight.device))
        states = model.encode_program_tokens(table)
        return model.pool_programs(table, states)[rows].sum(dim=0)

    result = model.encode_printings(definitions)
    reversed_vectors = model.encode_printings(tuple(reversed(definitions))).flip(0)
    expected = torch.stack([reference(definition) for definition in definitions])
    encoder = model.gru if model.gru is not None else model.transformer
    parameters = (
        *model.words.parameters(),
        *model.number.parameters(),
        *encoder.parameters(),
    )
    weights = torch.linspace(-1, 1, result.numel(), device=result.device).reshape_as(
        result
    )
    gradients = torch.autograd.grad(result, parameters, weights)
    reference_gradients = torch.autograd.grad(expected, parameters, weights)
    comparisons = {
        "printing order": ((result.detach(),), (reversed_vectors.detach(),)),
        "independent printing vectors": ((result.detach(),), (expected.detach(),)),
        "independent printing gradients": (gradients, reference_gradients),
    }
    print(
        f"Scene {model.config.encoder} Adam steps {step}, layout deltas",
        {
            label: max(
                (a.float() - b.float()).abs().max().item()
                for a, b in zip(actual, target, strict=True)
            )
            for label, (actual, target) in comparisons.items()
        },
    )
    bf16 = torch.is_autocast_enabled(result.device.type)
    vector_atol = 5e-3 if bf16 else 2e-6
    grad_atol = 5e-3 if bf16 else 2e-6
    for label, (actual, target) in comparisons.items():
        torch.testing.assert_close(
            actual,
            target,
            msg=lambda message: f"{label}: {message}",
            atol=grad_atol if label.endswith("gradients") else vector_atol,
            rtol=1e-2 if bf16 else 1e-4,
        )


@pytest.mark.experiment_data(POOLS)
@pytest.mark.parametrize(
    "device",
    (
        "cpu",
        pytest.param(
            "cuda",
            marks=pytest.mark.skipif(
                not torch.cuda.is_available(), reason="requires CUDA"
            ),
        ),
    ),
)
@pytest.mark.parametrize("encoder", ("gru", "transformer"))
def test_scene_printing_layout_cost(device: str, encoder: str) -> None:
    from manabot.eval.tla_trophy_deals import held_out_deal, held_out_pairing

    pairing = held_out_pairing(held_out_deal(0), corpus_path(), corpus_input().sha256)
    left, right = pairing.matchup.lists
    catalog = {
        card["name"]: index
        for index, card in enumerate(json.loads(managym.card_definitions_json()))
    }
    definitions = tuple(sorted({catalog[name] for name in left.main | right.main}))
    runtime = TorchBackend().runtime
    precision = "bf16" if device == "cuda" else "float32"
    with runtime.scoped(1, precision, device), torch.no_grad():
        torch.manual_seed(609)
        model = ScenePolicy(160, 5, depth=8, encoder=encoder).to(device)
        ranges = ProgramRanges(model.config.encoder, model.vocabulary.catalog)
        card_rows = []
        program_rows = []
        for index, definition in enumerate(definitions):
            for program in model.vocabulary.catalog.card_bank[definition]:
                card_rows.append(index)
                program_rows.append(ranges.expanded_reference(program, 0, len(program)))
        array = partial(torch.as_tensor, device=device)
        table = ranges.table(array)
        card = array(card_rows)
        program = array(program_rows)

        def grouped() -> torch.Tensor:
            vectors = model.pool_programs(table, model.encode_program_tokens(table))
            return vectors.new_zeros((len(definitions), model.config.width)).index_add(
                0, card, vectors[program]
            )

        modes = {
            "grouped": grouped,
            "encode_printings": partial(model.encode_printings, definitions),
        }
        samples: dict[str, list[float]] = {name: [] for name in modes}
        with torch.autocast(device, dtype=torch.bfloat16, enabled=device == "cuda"):
            for forward in modes.values():
                forward()
            for order in (tuple(modes), tuple(reversed(modes))) * 3:
                for name in order:
                    runtime.synchronize(device)
                    start = perf_counter()
                    output = modes[name]()
                    runtime.synchronize(device)
                    samples[name].append((perf_counter() - start) * 1000)
                    assert torch.isfinite(output).all()
        print(
            "Scene printing layout cost "
            + json.dumps(
                {
                    "encoder": encoder,
                    "device": torch.cuda.get_device_name()
                    if device == "cuda"
                    else device,
                    "precision": precision,
                    "definitions": len(definitions),
                    "program_references": len(program_rows),
                    "prepared_sha256": parity_digest(definitions),
                    "weights_sha256": parity_digest(tuple(model.state_dict().items())),
                    "samples_ms": samples,
                    "medians_ms": {
                        name: median(times) for name, times in samples.items()
                    },
                }
            ),
            flush=True,
        )


def parity_digest(value: object) -> str:
    digest = sha256()

    def add(item: object) -> None:
        if isinstance(item, torch.Tensor):
            digest.update(repr((item.dtype, tuple(item.shape))).encode())
            digest.update(item.detach().cpu().numpy().tobytes())
        elif is_dataclass(item) and not isinstance(item, type):
            add(
                tuple((field.name, getattr(item, field.name)) for field in fields(item))
            )
        elif isinstance(item, tuple):
            digest.update(f"({len(item)})".encode())
            for part in item:
                add(part)
        else:
            digest.update(repr(item).encode() + b"\0")

    add(value)
    return digest.hexdigest()


def test_tla_scene_scale_bench_declarations() -> None:
    stage_a = tla_scene_scale.training_jobs(stage="bench-a")
    stage_b = tla_scene_scale.training_jobs(stage="bench-b")
    encoder_rows = tla_scene_scale.training_jobs(stage="bench-encoder-rows")
    assert {job.config.scene.encoder for job in stage_a} == {"gru", "transformer"}
    assert [job.config for job in encoder_rows] == [
        job.config.model_copy(update={"rows": 256}) for job in stage_a
    ]
    assert sum(job.max_usd for job in encoder_rows if job.max_usd is not None) == 0.75
    arms = stage_a + stage_b + encoder_rows
    assert len({job.name for job in arms}) == 10
    assert {job.max_hours for job in arms} == {0.8}
    assert sum(job.max_usd for job in stage_a + stage_b if job.max_usd is not None) == 3
    assert {(job.config.streams, job.config.updates) for job in arms} == {(256, 8)}
    wide = SceneConfig(384, 6, 8, "gru")
    assert {job.config.rows for job in arms if job.config.scene == wide} == {64, 256}
    score = tla_scene_scale.report().score
    assert score is not None and score.table == "plays"


def test_tla_scene_scale_pace_uses_endpoint_recipe(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(tla_trophy, "playable", fixture_pools)
    pace = tla_scene_scale.training_jobs(stage="encoder-pace")
    endpoints = tla_scene_scale.training_jobs()
    for probe, endpoint in zip(pace, endpoints, strict=True):
        assert probe.name != endpoint.name
        assert probe.seeds == endpoint.seeds == (40901, 40902)
        assert (endpoint.config.updates, endpoint.config.checkpoint_every) == (300, 50)
        learning = tla_scene_scale.settings(endpoint.config).learning
        assert isinstance(learning, DampedPolicyLearning)
        schedule = learning.iteration_schedule
        assert schedule is not None
        assert (schedule.steps, schedule.reference_steps) == (2000, 10_000)
        assert probe.config == endpoint.config.model_copy(
            update={"updates": 4, "checkpoint_every": 4}
        )
        assert probe.train == endpoint.train
        assert probe.setup == endpoint.setup


def test_scene_scale_rendezvous_waits_for_all_four_writers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("ETUDE_TRACK_DIR", str(tmp_path / "track"))
    monkeypatch.setenv("ETUDE_EXPERIMENT", "tla_scene_scale")
    monkeypatch.setenv("ETUDE_ATTEMPT", "fixture-attempt")
    monkeypatch.setenv("ETUDE_COMMIT", "same-commit")
    shared = tmp_path / "scene-encoders" / "tla_scene_scale"
    pace, *_ = tla_scene_scale.training_jobs(stage="encoder-pace")
    endpoint, *_ = tla_scene_scale.training_jobs()
    first = "gru@40901"
    pace_peers = shared / tla_scene_scale.PACE_COHORT / "same-commit"
    pace_peers.mkdir(parents=True)
    for label in tla_scene_scale.ENCODER_COHORT:
        (pace_peers / label).touch()
    monkeypatch.setenv("ETUDE_JOB_NAME", pace.name)
    assert tla_scene_scale.wait_for_encoder_writers(pace.config, 40901) == pace_peers

    peers = shared / tla_scene_scale.ENDPOINT_COHORT / "same-commit"
    outstanding = ["transformer@40901", "gru@40902", "transformer@40902"]
    expected = {first}

    def start_peer(seconds: float) -> None:
        assert seconds > 0
        assert {path.name for path in peers.iterdir()} == expected
        label = outstanding.pop(0)
        (peers / label).touch()
        expected.add(label)

    monkeypatch.setattr(tla_scene_scale, "sleep", start_peer)
    monkeypatch.setenv("ETUDE_JOB_NAME", endpoint.name)
    assert tla_scene_scale.wait_for_encoder_writers(endpoint.config, 40901) == peers
    assert not outstanding

    with pytest.raises(TimeoutError, match="Scene writers did not start: gru@40902"):
        tla_scene_scale.wait_for_encoders(tmp_path / "another-commit", first, timeout=0)


def test_shared_pace_excludes_warmup_and_updates_straddling_the_window() -> None:
    pace = tla_scene_scale.PaceUpdate
    writers = [
        [
            pace(
                label,
                update,
                start + (update - 1) * step,
                start + update * step,
                16,
                0.6,
                0.4,
            )
            for update in range(1, 5)
        ]
        for label, start, step in (
            ("gru@40901", 0, 10),
            ("gru@40902", 5, 10),
            ("transformer@40901", 15, 20),
            ("transformer@40902", 16, 18),
        )
    ]
    qualifying = tla_scene_scale.shared_pace_updates([0, 5, 15, 16], writers)
    assert [(row.writer, row.update) for row in qualifying] == [
        ("gru@40901", 3),
        ("gru@40901", 4),
        ("gru@40902", 3),
    ]
    assert not tla_scene_scale.shared_pace_updates([0, 5, 15, 16], writers[:3])


@pytest.mark.parametrize(
    ("stage", "name"),
    [
        *[("encoders", job.name) for job in tla_scene_scale.training_jobs()],
        ("bench-b", "bench-w384l8-gru-r256-fp32-critic"),
    ],
)
def test_tla_scene_scale_cpu_smoke(
    stage: tla_scene_scale.Stage,
    name: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    if not corpus_path().is_file():
        pytest.skip("fetch the pinned TLA trophy corpus to run the CPU smoke")
    (job,) = [
        job for job in tla_scene_scale.training_jobs(stage=stage) if job.name == name
    ]
    smoke = job.smoke
    assert smoke is not None
    monkeypatch.setenv("ETUDE_HOME", str(tmp_path / "home"))
    monkeypatch.setenv("ETUDE_TRACK_DIR", str(tmp_path / "track"))
    monkeypatch.setenv("ETUDE_OUT", str(tmp_path / "out"))
    monkeypatch.setenv("ETUDE_EXPERIMENT", "tla_scene_scale")
    monkeypatch.setenv("ETUDE_RUN", f"{job.name}@40901")
    monkeypatch.setenv("ETUDE_JOB_NAME", job.name)
    monkeypatch.setenv("ETUDE_SEED", "40901")

    def reject_v11_model(*args: object, **kwargs: object) -> None:
        raise AssertionError("Scene constructed a v11 ModelConfig")

    with monkeypatch.context() as scoped:
        scoped.setattr(ModelConfig, "__init__", reject_v11_model)
        job.train(smoke)
        original = tla_scene_scale.settings(smoke)
        policy = tmp_path / "out" / "policies" / "00000001-raw.safetensors"
        loaded, _ = TorchBackend().load_policy(policy)
        (record,) = (tmp_path / "out").glob("runs/**/_training/config.json")
        recorded = json.loads(record.read_bytes())["settings"]
        reconstructed = SelfPlay.model_validate(
            {**recorded, "deck_source": original.deck_source}
        )
    assert isinstance(loaded, ScenePolicy)
    assert loaded.config == job.config.scene
    assert (
        loaded.blocks[0].mlp[0].out_features
        == loaded.config.width * loaded.config.heads
    )
    assert loaded.parameter_count == sum(p.numel() for p in loaded.parameters())
    assert recorded["scene"] == smoke.model_dump(mode="json")["scene"]
    assert "model" not in recorded
    assert reconstructed == original and reconstructed.model is None
    with pytest.raises(ValueError, match="complete world policy vocabulary"):
        SelfPlay.model_validate(
            {**recorded, "deck_source": original.deck_source, "scene": None}
        )
    saved = read_state(tmp_path / "out" / "state")
    assert saved is not None and saved.record.at["updates"] == 1
    (evaluation,) = tla_scene_scale.eval_jobs(
        observe(tmp_path / "track", "tla_scene_scale")
    )
    assert len(evaluation.tournament.seatings) == 1
    assert evaluation.tournament.name == f"{name}-smoke-vs-screen-ep2"
    assert evaluation.checkpoints[0].at["updates"] == 1
    assert evaluation.checkpoints[0].line == f"{name}@40901"


@contextmanager
def _deterministic_algorithms(enabled: bool) -> Iterator[None]:
    previous = torch.are_deterministic_algorithms_enabled()
    warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
    torch.use_deterministic_algorithms(enabled)
    try:
        yield
    finally:
        torch.use_deterministic_algorithms(previous, warn_only=warn_only)


@contextmanager
def _scene_block_trace(
    model: ScenePolicy,
) -> Iterator[dict[str, torch.Tensor]]:
    trace: dict[str, torch.Tensor] = {}

    def capture(
        name: str,
        _module: torch.nn.Module,
        args: tuple[torch.Tensor, ...],
        output: torch.Tensor,
    ) -> None:
        trace[f"{name}:input"] = args[0].detach()
        trace[f"{name}:output"] = output.detach()

    def pool(table: ProgramTable[torch.Tensor], states: torch.Tensor) -> torch.Tensor:
        pooled = ScenePolicy.pool_programs(table, states)
        trace["program_pool:input"] = states.detach()
        trace["program_pool:output"] = pooled.detach()
        return pooled

    with ExitStack() as stack:
        stack.enter_context(patch.object(model, "pool_programs", side_effect=pool))
        for name, module in model.named_modules():
            if isinstance(module, (torch.nn.Linear, torch.nn.LayerNorm)):
                hook = module.register_forward_hook(partial(capture, name))
                stack.callback(hook.remove)
        yield trace


def _max_error(left: torch.Tensor, right: torch.Tensor) -> float:
    return (left.float() - right.float()).abs().max().item() if left.numel() else 0.0


@pytest.mark.parametrize(("device", "precision", "atol"), PARITY_DEVICES)
def test_scene_block_attribution(
    device: str,
    precision: Precision,
    atol: float,
) -> None:
    warm, rows = parity_rows()
    with TorchBackend().runtime.scoped(1, precision, device):
        model = _parity_policy(tla_frontier.LARGE).to(device).train()
        learner = Learner(
            model, device, minibatch_rows=16, execution_rows=16, precision=precision
        )
        host = model.prepare_admitted(rows)
        digest = sha256()
        for inputs in (model.prepare_admitted(warm), host):
            for name, array in array_fields(inputs, np.ndarray).items():
                digest.update(f"{name} {array.shape} {array.dtype}\0".encode())
                digest.update(array.tobytes())
        print(
            f"w{model.config.width}l{model.config.depth}, {device} {precision}, "
            f"inputs {digest.hexdigest()}, weights {tla_scene_timing.weight_digest(model)}"
        )
        admitted = on_device(host, device)
        assert isinstance(admitted, PreparedScene)
        table = admitted.programs
        with torch.no_grad(), learner.forward_precision():
            previous_tf32 = torch.backends.cudnn.allow_tf32
            torch.backends.cudnn.allow_tf32 = False
            try:
                printings = model.encode_printings(table.card_definitions)
            finally:
                torch.backends.cudnn.allow_tf32 = previous_tf32

        with patch.object(model, "encode_printings", return_value=printings) as encode:
            for deterministic in (False, True):
                with _deterministic_algorithms(deterministic):
                    _compare_block_forwards(model, learner, admitted, atol)
        assert encode.call_args_list
        assert all(
            call.args == (table.card_definitions,) for call in encode.call_args_list
        )


def _compare_block_forwards(
    model: ScenePolicy,
    learner: Learner,
    admitted: PreparedScene[torch.Tensor],
    atol: float,
) -> None:
    runs: list[dict[str, torch.Tensor]] = []
    for grad in (True, True, False, False):
        with (
            torch.set_grad_enabled(grad),
            learner.forward_precision(),
            _scene_block_trace(model) as trace,
        ):
            logits, values = model.forward_distribution(admitted)
            assert values.requires_grad == grad
        logs = policy_logs(logits.detach().float(), admitted.legal, check_numerics=True)
        trace["legal_logs"] = logs[admitted.legal]
        trace["values"] = values.detach().flatten()
        runs.append(trace)
    print("deterministic algorithms", torch.are_deterministic_algorithms_enabled())
    modules = dict(model.named_modules())
    for label, left, right in (
        ("grad repeat", runs[0], runs[1]),
        ("no-grad repeat", runs[2], runs[3]),
        ("grad vs no-grad (first)", runs[0], runs[2]),
        ("grad vs no-grad (second)", runs[1], runs[3]),
    ):
        assert list(left) == list(right)
        errors = {key: _max_error(left[key], right[key]) for key in left}
        assert all(torch.isfinite(values).all() for values in right.values())
        print(
            label,
            "score max errors",
            {key: errors[key] for key in ("legal_logs", "values")},
        )
        print(
            label,
            "first stage differences",
            [(key, error) for key, error in errors.items() if error][:10],
        )
        print(
            label,
            "block-0 MLP errors",
            {
                key: error
                for key, error in errors.items()
                if key.startswith("blocks.0.mlp")
            },
        )
        print(
            label,
            "per-position [left value, right value, max legal log error]",
            [
                (a, b, diff.max().item())
                for a, b, diff in zip(
                    left["values"].tolist(),
                    right["values"].tolist(),
                    (left["legal_logs"] - right["legal_logs"])
                    .abs()
                    .split(admitted.legal.sum(dim=1).tolist()),
                    strict=True,
                )
            ],
        )
        suspect = next((name for name in modules if errors.get(f"{name}:output")), None)
        for name in dict.fromkeys(("blocks.0.mlp.0", "blocks.0.mlp.2", suspect)):
            if name is None:
                continue
            inputs = left[f"{name}:input"]
            repeated = []
            for grad in (True, True, False, False):
                with torch.set_grad_enabled(grad), learner.forward_precision():
                    repeated.append(modules[name](inputs).detach())
            print(
                label,
                name,
                "identical-input errors [grad repeat, no-grad repeat, cross-mode]",
                [
                    _max_error(repeated[0], repeated[1]),
                    _max_error(repeated[2], repeated[3]),
                    _max_error(repeated[0], repeated[2]),
                ],
            )
        if admitted.legal.device.type == "cpu":
            assert errors["legal_logs"] <= atol and errors["values"] <= atol


def test_learner_trace_uses_first_execution_chunk_after_filtering(
    tmp_path: Path,
) -> None:
    config = tla_scene_timing.reading(
        tla_scene_timing.TimingConfig(device="cpu"),
        tla_scene_timing.Arm("v11", 1, 4),
    ).model_copy(update={"trace_out": tmp_path})
    learning = DampedPolicyLearning(
        gradient="damped_policy", filter_scope="actor_critic"
    )
    with TorchBackend().runtime.scoped(1, "float32", "cpu"):
        agent = _agent()
        collector = _collector(agent)
        try:
            batch = collect(collector, agent, 1)
        finally:
            close_collector(collector)
        learner = Learner(agent, "cpu", minibatch_rows=4, execution_rows=4)
        targets = compute_batch_targets(
            learner, AdmittedRollout(agent, batch), learning
        )
        # Admission sees [1, 4, 7] together. The original window ends before 4.
        targets = replace(targets, retained=np.array([1, 4, 7], dtype=np.int64))
        with (
            patch.object(tla_scene_timing, "trace_minibatch") as trace,
            tla_scene_timing.trace_learner(config),
        ):
            result = update_damped_iteration(
                learner,
                batch,
                learning,
                1,
                targets=targets,
            )
        assert result["numerical"]["optimizer_steps"] == 2
        trace.assert_called_once()
        np.testing.assert_array_equal(trace.call_args.args[3], [1])


def test_scene_trains_on_complete_tla_games(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    settings = tla_frontier.settings(
        tla_frontier.FrontierConfig(
            size=tla_frontier.SMALL,
            device="cpu",
            streams=2,
            workers=2,
            updates=1,
            policy_input="scene",
        )
    )
    scene = settings.scene
    assert scene is not None and settings.model is None
    with TorchBackend().runtime.scoped(1, settings.precision, "cpu"):
        torch.manual_seed(40902)
        agent = ScenePolicy(
            scene.width,
            scene.heads,
            depth=scene.depth,
        )
        learner = Learner(agent, "cpu", minibatch_rows=32, execution_rows=16)
        numerics = CollectionSession(device="cpu", seed=50902)
        errors = GameErrorPolicy(unreadable_threshold=0.01, recover_capacity=True)
        ledger, _ = open_ledger(tmp_path / "attempts.jsonl", errors)
        collector = open_collector(
            SceneSpace.from_config(settings.observation),
            Match(root_match(settings)),
            Reward(RewardConfig()),
            num_envs=settings.streams,
            execution_rows=1,
            seed=50902,
            opponent_mode="self",
            deck_source=settings.deck_source,
            workers=settings.workers,
            numerics=numerics,
            game_errors=errors,
            record_attempt=partial(append_attempt, ledger, context={}),
        )
        unreadable_slots(collector._env, monkeypatch, {2: 1})
        try:
            batch = collect(collector, agent, settings.transitions)
            assert collector.stats.games >= settings.streams
        finally:
            close_collector(collector)
        rows = batch.observation_selection
        assert isinstance(rows, SceneRows)
        assert batch.trajectories is not None
        assert {span.seat for span in batch.trajectories} == {0, 1}
        assert not len(batch.next_done)
        for span in batch.trajectories:
            assert batch.dones[span.stop - 1, 0]
            assert all(
                scene.viewer == span.seat
                for scene in rows.scenes[span.start : span.stop]
            )
        np.testing.assert_array_equal(batch.rewards[~batch.dones], 0)
        np.testing.assert_array_equal(
            rows.action_counts, batch.action_data.legal_counts
        )
        assert all(
            np.count_nonzero(scene.edges["offered"] == action) == 1
            for scene, action in zip(rows.scenes, batch.actions.ravel(), strict=True)
        )
        critic = learner.agent.value_node.weight
        before = critic.detach().clone()
        result = update_damped_iteration(
            learner, batch, tla_frontier.learning(tla_frontier.SMALL), 1
        )
        assert result["numerical"]["optimizer_steps"] > 0
        assert result["numerical"]["nonfinite_count"] == 0
        assert critic.isfinite().all()
        assert not torch.equal(critic, before)
        attempts = [
            GameAttempt.model_validate(json.loads(line)["attempt"])
            for line in ledger.path.read_text().splitlines()
        ]
        assert attempts[0].outcome == "unreadable"
        assert attempts[0].stream == 1
        assert attempts[0].seed == 50903
        assert len(attempts[0].actions) == 1
        assert attempts[0].discarded_samples == 1
        assert attempts[0].unreadable_site == WORD
        assert attempts[0].error == ERROR
        assert attempts[0].frame_json
        assert {a.seed for a in attempts[1:] if a.outcome == "completed"} >= {
            50902,
            50905,
        }
        assert collector.game_error_state.unreadable_counts == {WORD: 1}


def unreadable_slots(
    env: RecordedVectorEnv,
    monkeypatch: pytest.MonkeyPatch,
    reads: dict[int, int],
    *,
    required_card_frames: bool = False,
) -> None:
    """Substitute one native result in chosen calls, keeping healthy rows native."""
    native = env.native
    calls = 0

    class FailingProjection:
        def __getattr__(self, name: str) -> Any:
            return getattr(native, name)

        def _scene_rows(
            self, mask: list[bool], capacity: int, overflow: str, card_frames: bool
        ) -> tuple[dict[str, bytes], list[tuple[int, str, str]]]:
            nonlocal calls
            calls += 1
            slot = reads.get(calls)
            if slot is None or card_frames != required_card_frames:
                return native._scene_rows(mask, capacity, overflow, card_frames)
            assert mask[slot]
            readable = mask.copy()
            readable[slot] = False
            tables, failures = native._scene_rows(
                readable, capacity, overflow, card_frames
            )
            return tables, [*failures, (slot, WORD, ERROR)]

    monkeypatch.setattr(env, "native", FailingProjection())


def test_scene_replays_unreadable_decision_with_captured_layout(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    space = SceneSpace(card_frames=True)
    errors = GameErrorPolicy()
    ledger, _ = open_ledger(tmp_path / "attempts.jsonl", errors)
    record = Mock(wraps=partial(append_attempt, ledger, context={}))
    with TorchBackend().runtime.scoped(1, "float32", "cpu"):
        agent = ScenePolicy(16, 2, depth=1, space=space, card_frames=True)
        collector = open_collector(
            space,
            Match(),
            Reward(RewardConfig()),
            num_envs=1,
            seed=609,
            opponent_mode="self",
            numerics=CollectionSession(device="cpu", seed=609),
            game_errors=errors,
            record_attempt=record,
        )
        try:
            unreadable_slots(
                collector._env, monkeypatch, {2: 0}, required_card_frames=True
            )
            with pytest.raises(GameErrorLimit, match="unreadable_game_rate_exceeded"):
                collect(collector, agent, 2)
        finally:
            close_collector(collector)

    entry = json.loads(ledger.path.read_bytes())
    attempt = GameAttempt.model_validate(entry["attempt"])
    assert len(attempt.actions) == 1
    assert attempt.outcome == "unreadable"

    projected_layouts: list[bool] = []

    def reject_word(env: managym.Env, count: int, *, card_frames: bool) -> _Scene:
        projected_layouts.append(card_frames)
        if card_frames:
            raise managym.AgentError(ERROR)
        return _scene(env, count, card_frames=card_frames)

    monkeypatch.setattr(scene_rows, "_scene", reject_word)
    _, captured = record.call_args.args
    assert game_errors.replay_attempt(captured)["matches_error"]
    monkeypatch.setattr(
        sys, "argv", ["game_errors", str(ledger.path), "--attempt", "1", "--worker"]
    )
    game_errors.main()
    replay = json.loads(capsys.readouterr().out)
    assert projected_layouts == [True, True]
    assert replay["status"] == "failed"
    assert replay["matches_runtime"]
    assert replay["at_retained_failure"]
    assert replay["matches_binding"]
    assert replay["matches_error"]
    assert replay["error"] == ERROR

    legacy = tmp_path / "legacy.jsonl"
    legacy.write_text(json.dumps({**entry, "context": {}}) + "\n")
    monkeypatch.setattr(
        sys, "argv", ["game_errors", str(legacy), "--attempt", "1", "--worker"]
    )
    game_errors.main()
    replay = json.loads(capsys.readouterr().out)
    assert projected_layouts == [True, True, False]
    assert replay["status"] == "advanced"
    assert replay["matches_binding"]


@pytest.mark.parametrize(("threshold", "failures"), [(0, 1), (0.01, 2)])
def test_scene_stops_past_unreadable_bound_and_reopens_receipts(
    threshold: float, failures: int, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    space = SceneSpace()
    agent = ScenePolicy(16, 2, depth=1, space=space)
    errors = GameErrorPolicy(unreadable_threshold=threshold)
    ledger, _ = open_ledger(tmp_path / "first.jsonl", errors)
    collector = open_collector(
        space,
        Match(),
        Reward(RewardConfig()),
        num_envs=1,
        seed=609,
        opponent_mode="self",
        numerics=CollectionSession(device="cpu", seed=609),
        game_errors=errors,
        record_attempt=partial(append_attempt, ledger, context={}),
    )
    unreadable_slots(
        collector._env, monkeypatch, dict.fromkeys(range(1, failures + 1), 0)
    )
    try:
        with pytest.raises(
            GameErrorLimit, match=rf"unreadable_game_rate_exceeded.*{WORD[1:-1]}"
        ):
            collect(collector, agent, 2)
        assert collector.game_error_state.unreadable_counts == {WORD: failures}
    finally:
        close_collector(collector)
    _, reopened = open_ledger(
        tmp_path / "second.jsonl", errors, parents=[str(ledger.path)]
    )
    assert reopened == collector.game_error_state
    assert reopened.attempted == failures
    assert reopened.discarded_samples == 0


def test_scene_projection_error_aborts_update_with_current_decision(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    scope = CaptureScope(tmp_path)
    space = SceneSpace()
    agent = ScenePolicy(16, 2, depth=1, space=space)
    numerics = CollectionSession(device="cpu", seed=609)
    with capture_scope(scope):
        collector = open_collector(
            space,
            Match(),
            Reward(RewardConfig()),
            num_envs=1,
            seed=609,
            opponent_mode="self",
            numerics=numerics,
        )
        env = collector._env
        unreadable_slots(env, monkeypatch, {2: 0})
        try:
            with pytest.raises(
                managym.AgentError, match="unadmitted Scene program word"
            ):
                collect(collector, agent, 2)
            (receipt,) = scope.paths
            (game,) = GameRecord.model_validate_json(receipt.read_bytes()).games
            assert game.seed == 609
            assert len(game.actions) == 1
            assert game.frame == env.native.semantic_decision_frames_json([True])[0]
        finally:
            close_collector(collector)
