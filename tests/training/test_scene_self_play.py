"""Exercise Scene through native self-play, rollout admission and Adam."""

from functools import partial
from hashlib import sha256
import json
from pathlib import Path
import sys
from typing import Any
from unittest.mock import Mock, patch

from etude.train.state import read_state
import numpy as np
from pydantic import ValidationError
import pytest
import torch

from experiments import tla_frontier
from manabot.backends.torch import learner as torch_learner
from manabot.backends.torch.arrays import on_device
from manabot.backends.torch.checkpoint import TorchBackend
from manabot.backends.torch.collection import CollectionSession
from manabot.backends.torch.learner import Learner
from manabot.backends.torch.rl import policy_logs
from manabot.backends.torch.scene_policy import ScenePolicy
from manabot.env.failures import CaptureScope, RecordedVectorEnv, capture_scope
from manabot.env.match import Match, Reward
from manabot.infra.config import RewardConfig
from manabot.infra.profiler import Profiler
from manabot.recipes.builders import gray_ogre_self_play
from manabot.scene import rows as scene_rows
from manabot.scene.config import SceneConfig
from manabot.scene.rows import PackedScenes, SceneRows, SceneSpace
from manabot.training.learning import DampedPolicyLearning, Precision
from manabot.training.loops.self_play import CLOCKS, SelfPlay, root_match, self_play
from manabot.training.rollout.collection import close_collector, collect, open_collector
from manabot.training.rollout.numerics import SampledRows
from manabot.training.state import game_errors
from manabot.training.state.game_errors import (
    GameAttempt,
    GameErrorLimit,
    GameErrorPolicy,
    append_attempt,
    open_ledger,
)
from manabot.training.updates.damped_policy import update_damped_iteration
from manabot.verify.scene_modes import choose, pay
from manabot.verify.text_observation import priority_root
import managym
from managym._managym import _Scene, _scene
from managym.recording import GameRecord
from tests.fixtures.training_records import recording

WORD = "(1, 1234567)"
ERROR = f"unadmitted Scene program word {WORD}"


@pytest.mark.parametrize("card_frames", [False, True])
def test_scene_publishes_and_resumes_without_learner_milestones(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, card_frames: bool
) -> None:
    base = gray_ogre_self_play(horizon=4)
    assert base.checkpoint_learner is True
    values = base.model_dump(exclude={"checkpoint_learner"}) | {
        "scene": SceneConfig(16, 2, depth=1, card_frames=card_frames),
        "learning": DampedPolicyLearning(gradient="damped_policy", ema=0.999),
        "transitions": 4,
        "checkpoint_every": 1,
    }
    with pytest.raises(ValidationError, match="Scene has no fork reader"):
        SelfPlay.model_validate(values | {"checkpoint_learner": True})
    settings = SelfPlay.model_validate(values)
    assert settings.model_dump()["checkpoint_learner"] is False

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
        assert isinstance(space, SceneSpace) and space.card_frames is card_frames
        assert not list(policy.parent.glob("*-learner.safetensors"))
        saved = read_state(out / "state")
        assert saved is not None and saved.record.at["updates"] == update
        assert (saved.path / "learner.safetensors").is_file()


CUDA_BF16 = pytest.mark.skipif(
    not torch.cuda.is_available() or not torch.cuda.is_bf16_supported(),
    reason="requires CUDA BF16",
)
MPS_BF16 = pytest.mark.skipif(
    not torch.backends.mps.is_available()
    or not torch.backends.mps.is_macos_or_newer(14, 0),
    reason="requires MPS BF16",
)


def parity_errors(
    before: tuple[torch.Tensor, torch.Tensor],
    after: tuple[torch.Tensor, torch.Tensor],
    legal: torch.Tensor,
    decision_ids: np.ndarray,
) -> str:
    log_errors = (before[0] - after[0]).abs().masked_fill(~legal, 0)
    value_errors = (before[1] - after[1]).abs()
    row, slot = divmod(int(log_errors.argmax()), legal.shape[1])
    value_row = int(value_errors.argmax())
    return (
        f"legal_log_error={log_errors[row, slot].item():.8g}"
        f" decision={decision_ids[row]} slot={slot}"
        f" value_error={value_errors[value_row].item():.8g}"
        f" decision={decision_ids[value_row]}"
        f" values={before[1][value_row].item():.8g}/{after[1][value_row].item():.8g}"
    )


@pytest.mark.parametrize(
    ("device", "precision", "width", "heads", "depth", "seed", "atol"),
    [
        pytest.param("cpu", "float32", 64, 4, 2, 509, 2e-6, id="cpu-small"),
        pytest.param(
            "mps", "bf16", 64, 4, 2, 509, 2e-3, marks=MPS_BF16, id="mps-small"
        ),
        pytest.param(
            "cuda", "bf16", 64, 4, 2, 509, 2e-3, marks=CUDA_BF16, id="cuda-small"
        ),
        pytest.param(
            "cuda", "bf16", 160, 8, 8, 609, 2e-3, marks=CUDA_BF16, id="cuda-frontier"
        ),
        pytest.param(
            "cuda", "bf16", 160, 5, 8, 699, 2e-3, marks=CUDA_BF16, id="cuda-grouped"
        ),
    ],
)
@pytest.mark.parametrize("card_frames", [False, True])
def test_train_mode_collection_and_learner_agree_before_and_after_update(
    device: str,
    precision: Precision,
    width: int,
    heads: int,
    depth: int,
    seed: int,
    atol: float,
    monkeypatch: pytest.MonkeyPatch,
    card_frames: bool,
) -> None:
    if device == "cpu":
        monkeypatch.setattr(torch_learner, "_use_fused_adam", lambda *_: True)
    observe = partial(_scene, card_frames=card_frames)
    warm = SceneRows.from_scene(observe(priority_root((), ("Island",))), 64)
    env = priority_root(("Opt", "Unsummon"), ("Island", "Island", "Hill Giant"))
    opening = observe(env)
    choose(env, "(Opt)")
    pay(env)
    packed = PackedScenes.from_scenes([observe(env), opening])
    rows = SceneRows((packed.row(0), packed.row(1)) * 8, 64)
    layouts = {
        "same": np.arange(len(rows)),
        "short": np.array([13, 3, 8, 1, 15]),
        "single": np.array([8]),
    }
    legal = (
        torch.arange(rows.action_capacity)
        < torch.from_numpy(rows.action_counts)[:, None]
    )
    with TorchBackend().runtime.scoped(1, precision, device):
        torch.manual_seed(seed)
        model = ScenePolicy(
            width, heads, depth=depth, encoder="gru", card_frames=card_frames
        )
        learner = Learner(
            model, device, minibatch_rows=16, execution_rows=16, precision=precision
        )
        assert learner.optimizer.param_groups[0]["fused"]
        session = CollectionSession(device=device, seed=609, precision=precision)
        repeats = CollectionSession(device=device, seed=609, precision=precision)
        profiler = Profiler()
        original = model.words.weight.detach().clone()

        def collection_scores(
            sampling: CollectionSession,
        ) -> dict[str, SampledRows]:
            with (
                sampling.scope(model) as collection,
                patch.object(
                    model, "encode_printings", wraps=model.encode_printings
                ) as encode,
            ):
                collection.sample(warm, profiler)
                partial_sample = collection.sample(rows, profiler)
                warm_sample = collection.sample(rows, profiler)
                warm_definitions, missing = [
                    call.args[0] for call in encode.call_args_list
                ]
                assert len(warm_definitions) == 1
                assert missing
                assert set(warm_definitions).isdisjoint(missing)
            # Preserve the partial-cache action draws used in the original probe.
            with repeats.scope(model) as cold:
                cold_sample = cold.sample(rows, profiler)
            return {"cold": cold_sample, "partial": partial_sample, "warm": warm_sample}

        def learner_scores(
            selected: SceneRows,
        ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            admitted = on_device(model.prepare_admitted(selected), device)
            with learner.forward_precision():
                logits, values = model.forward_distribution(admitted)
            logs = policy_logs(logits.float(), admitted.legal, check_numerics=True)
            return logs, values[:, 0].float(), admitted.legal.cpu()

        def compare(step: int, saved: dict[str, SampledRows]) -> list[str]:
            weights = sha256()
            for parameter in model.parameters():
                weights.update(parameter.detach().cpu().numpy().tobytes())
            label = (
                f"{device} {precision} {width}/{heads}/{depth} seed={seed}"
                f" card_frames={card_frames}"
                f" adam_steps={step} weights={weights.hexdigest()}"
            )
            errors = []
            repeated = collection_scores(repeats)
            for cache, sample in saved.items():
                before = (
                    torch.from_numpy(sample.log_probabilities),
                    torch.from_numpy(sample.values),
                )
                after = repeated[cache]
                scores = (
                    torch.from_numpy(after.log_probabilities),
                    torch.from_numpy(after.values),
                )
                print(
                    f"{label} collection repeat {cache} {parity_errors(before, scores, legal, layouts['same'])}"
                )
            for layout, indexes in layouts.items():
                selected = rows.select(indexes)
                logs, values, support = learner_scores(selected)
                again_logs, again_values, _ = learner_scores(selected)
                assert torch.equal(support, legal[indexes])
                learned = (logs.detach().cpu(), values.detach().cpu())
                again = (again_logs.detach().cpu(), again_values.detach().cpu())
                print(
                    f"{label} learner repeat {layout} {parity_errors(learned, again, support, indexes)}"
                )
                for cache, sample in saved.items():
                    collected = (
                        torch.from_numpy(sample.log_probabilities[indexes]),
                        torch.from_numpy(sample.values[indexes]),
                    )
                    report = f"{label} {cache}/{layout} {parity_errors(collected, learned, support, indexes)}"
                    print(report)
                    if not (
                        torch.allclose(
                            collected[0][support],
                            learned[0][support],
                            atol=atol,
                            rtol=0,
                        )
                        and torch.allclose(collected[1], learned[1], atol=atol, rtol=0)
                    ):
                        errors.append(report)
            return errors

        failures: list[str] = []
        for step in range(4):
            saved = collection_scores(session)
            if step in (0, 1, 3):
                failures.extend(compare(step, saved))
            if step < 3:
                logs, values, _ = learner_scores(rows)
                actions = torch.from_numpy(saved["partial"].actions).to(device)
                loss = (
                    values.square().mean()
                    - logs[torch.arange(len(rows), device=device), actions].mean()
                )
                learner.step(loss, 1.0)
                assert not torch.equal(original, model.words.weight)
        assert not failures, "\n".join(failures)


@pytest.mark.parametrize(
    ("device", "column_dtype"),
    [
        pytest.param("cpu", torch.bfloat16, id="cpu"),
        pytest.param("cuda", torch.float32, marks=CUDA_BF16, id="cuda"),
    ],
)
def test_scene_forward_precision_under_bf16_autocast(
    device: str, column_dtype: torch.dtype
) -> None:
    scene = _scene(priority_root(("Opt",), ("Island", "Island")))
    with TorchBackend().runtime.scoped(1, "float32", device):
        model = ScenePolicy(16, 2, depth=1).to(device)
        inputs = model.prepare(scene)
        projected_dtypes: list[torch.dtype] = []

        def record_projection(
            _layer: torch.nn.Module,
            _inputs: tuple[torch.Tensor, ...],
            output: torch.Tensor,
        ) -> None:
            projected_dtypes.append(output.dtype)

        with (
            model.columns[0].register_forward_hook(record_projection),
            torch.autocast(device, dtype=torch.bfloat16),
        ):
            logits, values = model(inputs)
    assert projected_dtypes == [column_dtype]
    assert logits.dtype == torch.bfloat16
    assert values.dtype == torch.float32


def test_scene_trains_on_complete_tla_games(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    settings = tla_frontier.settings(
        tla_frontier.FrontierConfig(
            size=tla_frontier.SMALL, device="cpu", streams=2, workers=2, updates=1
        )
    )
    with TorchBackend().runtime.scoped(1, settings.precision, "cpu"):
        torch.manual_seed(40902)
        agent = ScenePolicy(
            settings.model.hidden_dim,
            settings.model.num_attention_heads,
            depth=settings.model.attention_layers,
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
