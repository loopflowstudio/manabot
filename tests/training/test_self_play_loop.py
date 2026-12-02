"""Self-play uses real Etude saves and preserves published policy evidence."""

from collections.abc import Iterator
from contextlib import contextmanager
import hashlib
import json
from pathlib import Path
from shutil import copyfile, copytree, ignore_patterns, rmtree
from typing import BinaryIO, Literal
from unittest.mock import Mock, call

from etude.errors import EtudeError, LauncherError
from etude.launch.storage.files import select_output
from etude.out import MEMBERSHIP, OutFiles
from etude.records import Continuation
from etude.run import sync
from etude.spec import Input
from etude.storage import DirectoryStorage, run_prefix
from etude.train.read import read
from etude.train.state import read_state
from etude.train.tracking import Stopped, track
import numpy as np
import pytest
import torch

from manabot.backends import resolve
from manabot.backends.torch import policy as policy_module
from manabot.backends.torch.checkpoint import load_checkpoint, load_metadata
from manabot.backends.torch.learner import Learner
from manabot.backends.torch.policy import ActorCritic
from manabot.backends.torch.rl import NumericalError
from manabot.belief.deck_hypothesis import (
    DeckBeliefTraining,
    read_deck_hypothesizer_metadata,
)
from manabot.env.decision_memory import MEMORY_FIELDS
from manabot.env.match import Match
from manabot.env.observation import ObservationSpace
from manabot.infra.config import ModelConfig, ObservationConfig, RewardConfig
from manabot.infra.identity import canonical_json, canonical_sha256, file_sha256
from manabot.infra.run_settings import RunSettings
from manabot.infra.source import source_commit, source_dirty
from manabot.model.architecture import architecture_identity
from manabot.policy.checkpoint import (
    read_safetensor_metadata,
    read_safetensors,
    write_safetensors,
)
from manabot.policy.protocol import BackendName, BackendPolicy
from manabot.policy.readings import Reading, fresh_readings, legacy_readings
from manabot.recipes.builders import SelfPlayRecipe, gray_ogre_self_play
from manabot.reports.time_sources import load_time_sources
from manabot.training.decks import UniformDecks
from manabot.training.learning import (
    DampedPolicyLearning,
    IterationSchedule,
    Kickstart,
    Learning,
)
from manabot.training.loops import self_play as loop
from manabot.training.loops.self_play import CLOCKS, Counts, SelfPlay, self_play
from manabot.training.rollout import collection
from manabot.training.rollout.collection import Collector, RolloutBatch
from manabot.training.rollout.snapshot_vector import RecordedSnapshotVector
from manabot.training.rollout.snapshots import (
    CaptureDecision,
    EntrySignals,
    SnapshotBank,
    SnapshotConfig,
)
from manabot.training.state import run_record
from manabot.training.state.backend import SelfPlayBackend, SelfPlayLearner
from manabot.training.state.game_errors import GameErrorPolicy
from manabot.training.state.run_record import learner_digest
from manabot.training.updates.selection import UpdateDiagnostics
from manabot.training.updates.targets import BatchTargets
from managym import WORLD_SETUP, Deck
from managym.recording import runtime_identities
from tests.fixtures.training_records import recording
from tests.training.game_error_fixtures import replay_receipt

SEED = 197


def _settings(learning: Learning | DampedPolicyLearning) -> SelfPlay:
    values = gray_ogre_self_play(horizon=2).model_dump()
    values["learning"] = learning
    return SelfPlay.model_validate(values)


@pytest.mark.parametrize(
    ("fields", "refusal"),
    [
        ({"precision": "tf32"}, "precision tf32 requires CUDA"),
        ({"precision": "bf16"}, "precision bf16 requires CUDA or MPS"),
        ({"behavior": "random"}, "both learning seats"),
        (
            {
                "learning_seats": "one",
                "batch_closure": "exact-quota",
                "games_per_stream": 2,
            },
            "requires complete games",
        ),
        (
            {
                "learning_seats": "both",
                "batch_closure": "exact-quota",
                "games_per_stream": 2,
            },
            "requires complete games",
        ),
        (
            {
                "learning_seats": "both",
                "batch_closure": "exact-quota",
                "model": {
                    "world": "elemental-world-v2",
                    "recent_events": True,
                },
            },
            "recent_events with both learning seats requires complete games",
        ),
    ],
)
def test_settings_refuse_what_the_loop_cannot_run(
    fields: dict[str, object], refusal: str
) -> None:
    values = gray_ogre_self_play(horizon=2).model_dump()
    with pytest.raises(ValueError, match=refusal):
        SelfPlay.model_validate({**values, **fields})


def test_one_seat_exact_quota_keeps_recent_events() -> None:
    values = gray_ogre_self_play(horizon=2).model_dump()
    settings = SelfPlay.model_validate(
        {
            **values,
            "learning_seats": "one",
            "batch_closure": "exact-quota",
            "model": {
                **values["model"],
                "world": "elemental-world-v2",
                "recent_events": True,
            },
        }
    )
    assert settings.model.recent_events


def test_self_play_ledger_replay_checks_the_recorded_runtime(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    out = tmp_path / "out"
    monkeypatch.setenv("ETUDE_OUT", str(out))
    base = gray_ogre_self_play(horizon=2)
    policy = GameErrorPolicy(recover_capacity=True, warmup=50, window=50)
    settings = base.model_copy(
        update={
            "device": "cpu",
            "games_per_stream": 1,
            "observation": base.observation.model_copy(
                update={"max_permanents_per_player": 11}
            ),
            "game_errors": policy,
        }
    )
    with recording(
        experiment="test",
        run="ledger",
        seed=SEED,
        clocks=CLOCKS,
        directory=tmp_path / "track",
    ) as run:
        self_play(settings, run, updates=1)

    path = out / "game-attempts/0000.jsonl"
    entries = [json.loads(line) for line in path.read_text().splitlines()]
    identities = runtime_identities()
    outcome_lines: dict[str, int] = {}
    for line, entry in enumerate(entries, start=1):
        outcome = entry["attempt"]["outcome"]
        outcome_lines[outcome] = line
        assert entry["context"] == {"out": str(out), "seed": SEED, "update": 0}
        if outcome == "completed":
            assert "identities" not in entry
        else:
            assert entry["identities"] == identities
    assert outcome_lines.keys() == {"completed", "resource_limit"}

    replay = replay_receipt(path, outcome_lines["resource_limit"])
    assert replay["status"] == "failed"
    assert replay["matches_binding"] is True
    assert replay["at_retained_failure"] is True
    assert replay["matches_error"] is True


@pytest.mark.parametrize(
    ("averaging", "weights"), [(None, "ema"), (0.9, "ema"), (0.9, "raw")]
)
def test_resume_keeps_adam_ema_counts_and_immutable_policies(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    averaging: float | None,
    weights: Literal["raw", "ema"],
) -> None:
    settings = gray_ogre_self_play(horizon=2).model_copy(
        update={
            "checkpoint_every": 1,
            "checkpoint_weights": weights,
            "learning": Learning(horizon=2, epochs=1, minibatches=1, ema=averaging),
        }
    )
    monkeypatch.setenv("ETUDE_OUT", str(tmp_path / "out"))
    monkeypatch.setenv("ETUDE_SEED", str(SEED))
    with recording(
        experiment="test", run="policy", clocks=CLOCKS, directory=tmp_path / "track"
    ) as run:
        earlier = self_play(settings, run, updates=1)
    before = earlier.read_bytes()
    with recording(
        experiment="test",
        run="policy",
        clocks=CLOCKS,
        directory=tmp_path / "track",
        resume=True,
    ) as run:
        final = self_play(settings, run, updates=2)
    assert earlier.read_bytes() == before
    selected = "raw" if averaging is None else weights
    assert final.name == f"00000002-{selected}.safetensors"
    (reported,) = load_time_sources([str(tmp_path / "track")]).runs
    with recording(
        experiment="test",
        run="policy",
        clocks=CLOCKS,
        directory=tmp_path / "track",
        resume=True,
    ) as run:
        learner, ema = loop.create(settings, seed=run.seed)
        counts, _ = loop.resume_training(
            settings, run, loop.default_backend(), learner, ema
        )
        assert counts.updates == 2 and counts.optimizer_updates > 0
        assert counts.training_seconds > 0 and learner.optimizer.state
        saved = load_checkpoint(final.with_name("00000002-raw.safetensors"))[
            0
        ].state_dict()
        for name, value in learner.agent.state_dict().items():
            torch.testing.assert_close(value, saved[name], rtol=0, atol=0)
    if ema is not None:
        averaged = load_checkpoint(final.with_name("00000002-ema.safetensors"))[
            0
        ].state_dict()
        for name, value in ema.state_dict().items():
            torch.testing.assert_close(value, averaged[name], rtol=0, atol=0)
    recorded = read(tmp_path / "track", "test", "policy")
    (population,) = recorded.read_table("training_deck_cards", "updates")
    assert population.x == 0
    assert {row["card"] for row in population.rows} == {
        "lea.gray_ogre",
        "lea.mountain",
        "lea.forest",
        "lea.llanowar_elves",
    }
    assert all(row["board"] == "main" and row["copies"] > 0 for row in population.rows)
    (settings_table,) = recorded.read_table("training_run", "updates")
    assert settings_table.rows[0]["learning_seats"] == settings.learning_seats
    (after_inspection,) = load_time_sources([str(tmp_path / "track")]).runs
    assert after_inspection.updates == reported.updates
    assert after_inspection.learner_transitions == reported.learner_transitions
    assert after_inspection.active_seconds == reported.active_seconds
    assert len(after_inspection.members) == 3
    assert any("observed attempts only" in w for w in after_inspection.warnings)
    assert list(recorded.points("coordinates/updates", "updates").x) == [1, 2]
    assert {cp.at["updates"] for cp in recorded.checkpoints} == {0, 1, 2}
    for checkpoint in recorded.checkpoints:
        update = int(checkpoint.at["updates"])
        export = final.with_name(f"{update:08d}-{selected}.safetensors")
        assert (
            checkpoint.artifact.sha256
            == hashlib.sha256(export.read_bytes()).hexdigest()
        )
    # The training-time report reads work and active time from the loop's clocks.
    assert reported.updates == 2
    assert reported.learner_transitions == counts.learner_transitions > 0
    assert reported.active_seconds is not None and reported.active_seconds > 0


@pytest.mark.parametrize("implicit_clocks", [False, True])
def test_run_record_preserves_settings_and_records_effective_targets(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, implicit_clocks: bool
) -> None:
    settings = _settings(
        DampedPolicyLearning(
            gradient="damped_policy", iteration_schedule=IterationSchedule(steps=800)
        )
    ).model_copy(update={"batch_closure": "exact-quota", "transitions": 4})
    out = tmp_path / "out"
    monkeypatch.setenv("ETUDE_HOME", str(tmp_path / "etude"))
    monkeypatch.setenv("ETUDE_EXPERIMENT", "test")
    monkeypatch.setenv("ETUDE_RUN", "policy")
    monkeypatch.setenv("ETUDE_SEED", str(SEED))
    monkeypatch.setenv("ETUDE_OUT", str(out))
    monkeypatch.setenv("ETUDE_UNTIL_CLOCK", "updates")
    monkeypatch.setenv("ETUDE_UNTIL_VALUE", "1")
    declared_clocks = None if implicit_clocks else CLOCKS
    with track(clocks=declared_clocks, strict=True) as run:
        checkpoint = self_play(settings, run, updates=800, kind="smoke", recipe="test")
        address = run.address
    assert checkpoint.name == "00000001-ema.safetensors"
    records = out / "runs/test/policy/_training"
    config_path = records / "config.json"
    first = config_path.read_bytes()
    config = json.loads(first)
    assert config["etude_run"] == address
    assert config["started_at_update"] == 0
    assert config["backend"] == "torch" and config["seed"] == SEED
    assert config["kind"] == "smoke" and config["recipe"] == "test"
    assert config["learner_digest"] == learner_digest(settings)
    assert config["horizon"] == 800
    assert config["reward"] == RewardConfig().model_dump(mode="json")
    resolved = config["settings"]
    assert resolved.keys() == SelfPlay.model_fields.keys() - {"world", "match"}
    assert resolved["run_settings"].keys() == RunSettings.model_fields.keys()
    assert resolved["model"].keys() == ModelConfig.model_fields.keys()
    assert resolved["observation"].keys() == ObservationConfig.model_fields.keys()
    assert resolved["learning"].keys() == DampedPolicyLearning.model_fields.keys()
    match = config["inputs"]["decks"]
    assert match["decklists"] == "open"
    assert config["inputs"]["collection"] == {
        "learning_seats": settings.learning_seats,
        "batch_closure": settings.batch_closure,
        "games_per_stream": settings.games_per_stream,
        "matchup_curriculum": settings.matchup_curriculum,
    }
    assert resolved["model"]["attention_qk_norm"] is True
    assert resolved["learning"]["logit_z_loss"] == 1e-4
    assert resolved["observation"]["max_stack_objects"] == 32
    assert SelfPlay.model_validate(resolved | {"match": match}) == settings
    attempt = json.loads((records / "attempts/0.json").read_bytes())
    assert attempt == {
        key: value for key, value in config.items() if key != "started_at_update"
    } | {"start_update": 0}
    assert config["target_updates"] == 1
    assert config["source_commit"] == source_commit()
    assert config["source_dirty"] == source_dirty()

    # An admitted attempt can stop at the restored update without advancing.
    monkeypatch.setenv("ETUDE_RESUME", "1")
    with track(clocks=declared_clocks, strict=True) as run:
        self_play(settings, run, updates=800, kind="smoke", recipe="test")
    pointer = out / "state/current.json"
    selected = pointer.read_bytes()
    at_one = records / "attempts/1.json"
    committed = at_one.read_bytes()
    monkeypatch.setenv("ETUDE_UNTIL_VALUE", "2")
    with pytest.raises(ValueError, match="resumed behavior.*current-self -> ema-self"):
        with track(clocks=declared_clocks, strict=True) as run:
            self_play(
                settings.model_copy(update={"behavior": "ema-self"}), run, updates=800
            )
    changed_curriculum = settings.model_copy(
        update={"streams": 4, "matchup_curriculum": "cross-balanced"}
    )
    with pytest.raises(
        ValueError, match="resumed collection setting matchup_curriculum"
    ):
        with track(clocks=declared_clocks, strict=True) as run:
            self_play(changed_curriculum, run, updates=800)
    assert at_one.read_bytes() == committed
    assert pointer.read_bytes() == selected
    assert not (out / "policies/00000002-raw.safetensors").exists()
    changes = {"threads": 2, "transitions": 8, "checkpoint_weights": "raw"}
    changed = settings.model_copy(update=changes)
    with track(clocks=declared_clocks, strict=True) as run:
        checkpoint = self_play(changed, run, updates=800, kind="smoke", recipe="test")
    assert checkpoint.name == "00000002-raw.safetensors"
    assert config_path.read_bytes() == first
    resumed = json.loads((records / "attempts/1.json").read_bytes())
    restored_digest = resumed.pop("restored_state_sha256")
    assert len(restored_digest) == 64
    assert resumed == attempt | {
        "start_update": 1,
        "target_updates": 2,
        "settings": resolved | changes,
        "learner_digest": learner_digest(changed),
        "prior_attempts": [
            attempt | {"start_update": 1, "restored_state_sha256": restored_digest}
        ],
    }


@pytest.mark.parametrize("boundary", ["decks", "attempt", "config"])
def test_run_record_recovers_after_each_admission_write(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, boundary: str
) -> None:
    base = _settings(DampedPolicyLearning(gradient="damped_policy"))
    settings = base.model_copy(
        update={
            "match": None,
            "deck_source": UniformDecks(
                decks=(Deck({"Mountain": 8, "Gray Ogre": 8}),),
                sampling="uniform-independent-v1",
            ),
            "model": base.model.model_copy(update={"world": WORLD_SETUP}),
            "batch_closure": "exact-quota",
            "transitions": 4,
        }
    )
    out = tmp_path / "out"
    track = tmp_path / "track"
    monkeypatch.setenv("ETUDE_OUT", str(out))
    output = run_record.atomic_output
    write_json = run_record.atomic_json

    @contextmanager
    def interrupted_output(path: Path) -> Iterator[BinaryIO]:
        with output(path) as staged:
            yield staged
        if boundary == "decks":
            raise OSError("interrupted after decks")

    def interrupted_json(path: str | Path, value: object) -> None:
        write_json(path, value)
        if (boundary, Path(path).name) in (
            ("attempt", "0.json"),
            ("config", "config.json"),
        ):
            raise OSError(f"interrupted after {boundary}")

    with monkeypatch.context() as patch:
        patch.setattr(run_record, "atomic_output", interrupted_output)
        patch.setattr(run_record, "atomic_json", interrupted_json)
        with pytest.raises(OSError, match=f"interrupted after {boundary}"):
            with recording(
                experiment="test",
                run="policy",
                clocks=CLOCKS,
                directory=track,
                seed=SEED,
            ) as run:
                self_play(settings, run, updates=1)

    (decks,) = (out / "inputs").glob("decks-*.json")
    records = out / "runs/test/policy/_training"
    attempt_path = records / "attempts/0.json"
    config_path = records / "config.json"
    assert attempt_path.exists() == (boundary != "decks")
    assert config_path.exists() == (boundary == "config")
    first_attempt = (
        json.loads(attempt_path.read_bytes()) if attempt_path.exists() else None
    )
    assert not (out / "policies").exists()

    if boundary == "attempt":
        assert settings.deck_source is not None
        attempt_bytes = attempt_path.read_bytes()
        for changed, refusal in (
            (
                {
                    "model": settings.model.model_copy(
                        update={"attention_qk_norm": False}
                    )
                },
                "attention_qk_norm: True -> False",
            ),
            (
                {
                    "observation": settings.observation.model_copy(
                        update={"max_stack_objects": 40}
                    )
                },
                "saved observation config differs",
            ),
            (
                {
                    "learning": settings.learning.model_copy(
                        update={"logit_z_loss": 0.0}
                    )
                },
                "resumed learning settings differ",
            ),
            ({"learning_seats": "one"}, "resumed collection setting learning_seats"),
            (
                {"batch_closure": "complete-games"},
                "resumed collection setting batch_closure",
            ),
            (
                {
                    "deck_source": settings.deck_source.model_copy(
                        update={
                            "decks": (Deck({"Mountain": 7, "Gray Ogre": 9}),),
                        }
                    )
                },
                "resumed deck population differs",
            ),
        ):
            with pytest.raises(ValueError, match=refusal):
                with recording(
                    experiment="test",
                    run="policy",
                    clocks=CLOCKS,
                    directory=track,
                    seed=SEED,
                    resume=True,
                ) as run:
                    self_play(settings.model_copy(update=changed), run, updates=1)
            assert attempt_path.read_bytes() == attempt_bytes
            assert not config_path.exists()
            assert not (out / "policies").exists()
            assert not (out / "state/current.json").exists()

    with recording(
        experiment="test",
        run="policy",
        clocks=CLOCKS,
        directory=track,
        seed=SEED,
        resume=True,
    ) as run:
        self_play(settings.model_copy(update={"transitions": 8}), run, updates=1)
    config = json.loads(config_path.read_bytes())
    attempt = json.loads(attempt_path.read_bytes())
    assert attempt["settings"]["transitions"] == 8
    assert out / attempt["inputs"]["decks"]["path"] == decks
    if first_attempt is not None:
        assert attempt["prior_attempts"] == [first_attempt]
    expected = first_attempt if first_attempt is not None else attempt
    assert config == {k: v for k, v in expected.items() if k != "start_update"} | {
        "started_at_update": 0
    }


@pytest.mark.parametrize("move_save", [False, True])
def test_missing_pointer_refuses_restarting_trained_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, move_save: bool
) -> None:
    settings = gray_ogre_self_play(horizon=2).model_copy(
        update={"batch_closure": "exact-quota", "transitions": 4}
    )
    out = tmp_path / "out"
    monkeypatch.setenv("ETUDE_OUT", str(out))

    def train(*, resume: bool = False, updates: int = 1) -> Path:
        with recording(
            experiment="test",
            run="policy",
            clocks=CLOCKS,
            directory=tmp_path / "track",
            seed=SEED,
            resume=resume,
        ) as run:
            return self_play(settings, run, updates=updates)

    policy = train()
    attempt = out / "runs/test/policy/_training/attempts/0.json"
    first = attempt.read_bytes()
    selected = read_state(out / "state")
    assert selected is not None
    selected_digest = canonical_sha256(run_record.state_manifest(selected.path))
    pointer = out / "state/current.json"
    pointer_bytes = pointer.read_bytes()
    pointer.unlink()
    if move_save:
        selected.path.rename(tmp_path / selected.path.name)
    with pytest.raises(ValueError, match="requires .*current.json") as error:
        train(resume=True, updates=2)
    assert str(policy if move_save else selected.path) in str(error.value)
    assert attempt.read_bytes() == first
    assert not (attempt.parent / "1.json").exists()
    assert not policy.with_name("00000002-raw.safetensors").exists()
    assert not pointer.exists()

    if move_save:
        (tmp_path / selected.path.name).rename(selected.path)
    pointer.write_bytes(pointer_bytes)
    assert train(resume=True, updates=2).name == "00000002-raw.safetensors"
    resumed = json.loads((attempt.parent / "1.json").read_bytes())
    assert resumed["restored_state_sha256"] == selected_digest
    assert attempt.read_bytes() == first


@pytest.mark.parametrize("continued", [False, True])
def test_run_record_recovers_initial_config_or_retains_inherited_save(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, continued: bool
) -> None:
    settings = gray_ogre_self_play(horizon=2).model_copy(
        update={"batch_closure": "exact-quota", "transitions": 4}
    )
    track = tmp_path / "track"
    storage = DirectoryStorage(tmp_path / "storage")
    parent_address = "probe"
    child_address = "probe/probe"
    parent_path = Path("runs/probe/_training")
    child_path = Path("runs/probe/probe/_training")

    def membership(address: str) -> OutFiles:
        return OutFiles.model_validate_json(
            storage.get(run_prefix(address) + MEMBERSHIP)
        )

    def fetch_record(address: str, path: Path) -> bytes:
        prefix = run_prefix(address)
        member = select_output(
            address, path.as_posix(), (), lambda: membership(address)
        )
        payload = storage.get(prefix + member.key)
        assert hashlib.sha256(payload).hexdigest() == member.sha256
        return payload

    monkeypatch.delenv("ETUDE_OUT", raising=False)
    with recording(
        experiment="probe",
        run=parent_address,
        clocks=CLOCKS,
        directory=track,
        seed=SEED,
        storages=(storage,),
    ) as run:
        self_play(settings, run, updates=1)
        parent = run.files.run_file()
        assert parent is not None and parent.id == parent_address
        parent_out = run.out
    parent_records = parent_out / parent_path
    initial = (parent_records / "config.json").read_bytes()
    first = (parent_records / "attempts/0.json").read_bytes()
    save_name = json.loads((parent_out / "state/current.json").read_bytes())["save"]
    parent_save = parent_out / "state" / save_name
    original_save = run_record.state_manifest(parent_save)
    continuation = None
    if continued:
        with recording(
            experiment="probe",
            run=parent_address,
            clocks=CLOCKS,
            directory=track,
            seed=SEED,
            resume=True,
            storages=(storage,),
        ) as run:
            self_play(settings, run, updates=1)
        parent_attempt = (parent_records / "attempts/1.json").read_bytes()
        # Etude gives the child a copy of the parent's output, including its save.
        child_out = track / child_address / "out"
        copytree(parent_out, child_out)
        continuation = Continuation(parent=parent.source_key, clock="updates", value=1)
        root_refusal = Mock(side_effect=ValueError("collector root mismatch"))
        with monkeypatch.context() as patch:
            patch.setattr(collection, "reconstruct_roots", root_refusal)
            with pytest.raises(ValueError, match="collector root mismatch"):
                with recording(
                    experiment="probe",
                    run=child_address,
                    clocks=CLOCKS,
                    directory=track,
                    seed=SEED,
                    continues=continuation,
                    storages=(storage,),
                ) as run:
                    assert run.address == child_address
                    self_play(settings, run, updates=2)
        root_refusal.assert_called_once()
        assert not (child_out / child_path).exists()
        assert not list(child_out.glob(".state-*"))
        assert not list((child_out / "inputs").glob("state-*"))
        assert not storage.keys(run_prefix(child_address) + "out/inputs/state-")
        for record in ("config.json", "attempts/0.json", "attempts/1.json"):
            with pytest.raises(LauncherError, match="has no output"):
                fetch_record(child_address, child_path / record)
        assert settings.match is not None
        changed_match = settings.match.model_copy(
            update={"hero_deck": {"Mountain": 7, "Gray Ogre": 9}}
        )
        inherited_pointer = (child_out / "state/current.json").read_bytes()
        with pytest.raises(ValueError, match="resumed match differs"):
            with recording(
                experiment="probe",
                run=child_address,
                clocks=CLOCKS,
                directory=track,
                seed=SEED,
                resume=True,
                storages=(storage,),
            ) as run:
                self_play(
                    settings.model_copy(update={"match": changed_match}), run, updates=2
                )
        assert not (child_out / child_path).exists()
        assert not list((child_out / "inputs").glob("state-*"))
        assert (child_out / "state/current.json").read_bytes() == inherited_pointer
    else:
        (parent_records / "config.json").unlink()
    changed = settings.model_copy(
        update={"run_settings": RunSettings(combat_probe_every=0)}
    )
    with recording(
        experiment="probe",
        run=child_address if continued else parent_address,
        clocks=CLOCKS,
        directory=track,
        seed=SEED,
        resume=True,
        storages=(storage,),
    ) as run:
        self_play(changed, run, updates=2)
        address = run.address
        out = run.out
    assert address == (child_address if continued else parent_address)
    records = out / (child_path if continued else parent_path)
    config_bytes = (records / "config.json").read_bytes()
    config = json.loads(config_bytes)
    assert config["etude_run"] == address
    attempt_bytes = (records / "attempts/1.json").read_bytes()
    attempt = json.loads(attempt_bytes)
    assert attempt["etude_run"] == address
    assert attempt["settings"]["run_settings"]["combat_probe_every"] == 0
    assert attempt["restored_state_sha256"] == canonical_sha256(original_save)
    if continued:
        assert continuation is not None
        assert config["started_at_update"] == 1
        assert config["settings"] == attempt["settings"]
        digest = canonical_sha256(original_save)
        retained = f"inputs/state-{digest}"
        assert (
            attempt["continuation"]
            == config["continuation"]
            == {
                **continuation.model_dump(mode="json"),
                "save": retained,
            }
        )
        assert "prior_attempts" not in attempt
        for record, payload in (
            ("config.json", initial),
            ("attempts/0.json", first),
            ("attempts/1.json", parent_attempt),
        ):
            path = parent_path / record
            assert (parent_out / path).read_bytes() == payload
            assert (out / path).read_bytes() == payload
            assert fetch_record(parent_address, path) == payload
        assert fetch_record(address, child_path / "config.json") == config_bytes
        assert fetch_record(address, child_path / "attempts/1.json") == attempt_bytes
        with pytest.raises(LauncherError, match="has no output"):
            fetch_record(address, child_path / "attempts/0.json")
        with recording(
            experiment="probe",
            run=parent_address,
            clocks=CLOCKS,
            directory=track,
            seed=SEED,
            resume=True,
            storages=(storage,),
        ) as run:
            self_play(settings, run, updates=2)
        assert sync(track, storages=(storage,)) == {}
        assert not parent_save.exists()
        assert not storage.keys(f"{run_prefix(parent.id)}out/state/{save_name}/")
        prefix = run_prefix(address)
        published = {file.key: file.sha256 for file in membership(address).files}
        key = f"out/{retained}/"
        manifest = json.loads(storage.get(prefix + key + "manifest.json"))
        assert manifest == original_save
        assert key + "manifest.json" in published
        for path, checksum in manifest.items():
            assert published[key + path] == checksum
            assert (
                hashlib.sha256(storage.get(prefix + key + path)).hexdigest() == checksum
            )
        with recording(
            experiment="probe",
            run=child_address,
            clocks=CLOCKS,
            directory=track,
            seed=SEED,
            resume=True,
            storages=(storage,),
        ) as run:
            self_play(changed, run, updates=2)
        resumed = json.loads((records / "attempts/2.json").read_bytes())
        assert "continuation" not in resumed
        assert resumed["restored_state_sha256"] != digest
        assert list((out / "inputs").glob("state-*")) == [out / retained]
    else:
        assert "continuation" not in config and "continuation" not in attempt
        assert (records / "config.json").read_bytes() == initial
        assert not (out / "inputs").exists()


def test_run_record_identifies_caller_snapshot_requirements(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = SnapshotConfig(capacity=1, replay_fraction=0, fresh_floor=1)
    settings = gray_ogre_self_play(horizon=1).model_copy(update={"snapshot": config})

    def vector(
        space: ObservationSpace, match: Match, streams: int, seed: int
    ) -> RecordedSnapshotVector:
        return RecordedSnapshotVector(num_envs=streams, seed=seed, threads=1)

    def score(entry: EntrySignals) -> float:
        return 1.0

    def capture(decision: CaptureDecision) -> bool:
        return False

    bank = SnapshotBank(config, scorer=score)
    state = canonical_sha256(bank.state().model_dump(mode="json"))
    reward = RewardConfig(win_reward=2.5)
    reward_config = Mock(return_value=reward)
    monkeypatch.setattr(loop, "RewardConfig", reward_config)
    out = tmp_path / "out"
    monkeypatch.setenv("ETUDE_OUT", str(out))
    with recording(
        experiment="test", run="snapshot", clocks=CLOCKS, directory=tmp_path / "track"
    ) as run:
        self_play(
            settings,
            run,
            updates=1,
            snapshot_vector=vector,
            snapshot_bank=bank,
            snapshot_scorer=score,
            capture_predicate=capture,
        )
    expected = {
        "vector": {"producer": f"{__name__}.{vector.__qualname__}"},
        "bank": {
            "producer": f"{SnapshotBank.__module__}.SnapshotBank",
            "state_sha256": state,
            "scorer": f"{__name__}.{score.__qualname__}",
        },
        "scorer": {"producer": f"{__name__}.{score.__qualname__}"},
        "capture_predicate": {"producer": f"{__name__}.{capture.__qualname__}"},
    }
    reward_config.assert_called_once_with()
    records = out / "runs/test/snapshot/_training"
    for path in (records / "config.json", records / "attempts/0.json"):
        record = json.loads(path.read_bytes())
        assert record["inputs"]["snapshot"] == expected
        assert record["reward"] == reward.model_dump(mode="json")


def test_sampled_run_records_rehydrate_exact_populations(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    base = gray_ogre_self_play(horizon=1)
    decks = (
        Deck({"Mountain": 8, "Gray Ogre": 8}, {"Mountain": 1}),
        Deck({"Forest": 8, "Llanowar Elves": 8}),
    )
    paths = []
    for mode in ("self_play", "fresh_iteration"):
        source = UniformDecks(
            decks=(*decks, decks[0]),
            entry_ids=("first", "second", mode),
            sampling="uniform-independent-v1",
        )
        settings = base.model_copy(
            update={
                "match": None,
                "deck_source": source,
                "model": base.model.model_copy(update={"world": WORLD_SETUP}),
                "batch_closure": "exact-quota",
                "transitions": 4,
            }
        )
        out = tmp_path / mode
        if mode == "self_play":
            monkeypatch.setenv("ETUDE_OUT", str(out))
            with recording(
                experiment="test",
                run="sampled",
                clocks=CLOCKS,
                directory=tmp_path / "track",
                seed=SEED,
            ) as run:
                self_play(settings, run, updates=1)
                address = run.address
            records = out / "runs/test/sampled/_training"
        else:
            loop.fresh_iteration(settings, backend=resolve("torch"), seed=SEED, out=out)
            address = None
            records = out
        config = json.loads((records / "config.json").read_bytes())
        ref = config["inputs"]["decks"]
        assert config["etude_run"] == address
        assert ref == {
            "path": f"inputs/decks-{source.digest}.json",
            "digest": source.digest,
            "deck_count": 3,
            "decklists": "open",
            "sampling": "uniform-independent-v1",
        }
        restored = UniformDecks.model_validate_json((out / ref["path"]).read_bytes())
        assert restored == source and restored.digest == ref["digest"]
        assert (
            SelfPlay.model_validate(config["settings"] | {"deck_source": restored})
            == settings
        )
        attempt = json.loads((records / "attempts/0.json").read_bytes())
        assert attempt["target_updates"] == 1
        paths.append(ref["path"])
    assert len(set(paths)) == 2


@pytest.mark.parametrize("corruption", ["{}", "wrong roster"])
def test_retry_repairs_the_retained_roster(tmp_path: Path, corruption: str) -> None:
    source = UniformDecks(
        decks=(Deck({"Mountain": 8, "Gray Ogre": 8}),),
        sampling="uniform-independent-v1",
    )
    base = gray_ogre_self_play(horizon=2)
    settings = base.model_copy(
        update={
            "match": None,
            "deck_source": source,
            "model": base.model.model_copy(update={"world": WORLD_SETUP}),
            "batch_closure": "exact-quota",
            "transitions": 4,
        }
    )
    track_dir = tmp_path / "track"
    with recording(
        experiment="test", run="sampled", clocks=CLOCKS, directory=track_dir
    ) as run:
        self_play(settings, run, updates=1)
        out = run.out
    records = out / "runs/test/sampled/_training"
    initial = json.loads((records / "attempts/0.json").read_bytes())
    reference = initial["inputs"]["decks"]
    (save,) = (out / "state").glob("save-*/learner.safetensors")
    assert json.loads(read_safetensor_metadata(save)["inputs"])["decks"] == reference
    roster = out / reference["path"]
    if corruption == "wrong roster":
        wrong = source.model_copy(update={"entry_ids": ("other",)})
        corruption = wrong.model_dump_json()
    roster.write_text(corruption)

    with recording(
        experiment="test",
        run="sampled",
        clocks=CLOCKS,
        directory=track_dir,
        resume=True,
    ) as run:
        final = self_play(settings, run, updates=2)
    assert final.name == "00000002-raw.safetensors"
    attempt = json.loads((records / "attempts/1.json").read_bytes())
    assert attempt["inputs"]["decks"] == reference
    restored = UniformDecks.model_validate_json(roster.read_bytes())
    assert restored == source and restored.digest == reference["digest"]


def test_retry_uses_the_first_committed_warm_start(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    base = _settings(DampedPolicyLearning(gradient="damped_policy")).model_copy(
        update={"batch_closure": "exact-quota", "transitions": 4}
    )
    policy = tmp_path / "start.safetensors"
    learner, _ = loop.create(base, seed=SEED)
    loop.write_policy(learner.agent, base, Counts(), policy, "raw", seed=SEED)
    settings = base.model_copy(update={"pretrained": policy})
    track_dir = tmp_path / "track"

    # Interrupt the first update after its initial milestone has been published.
    with monkeypatch.context() as patch:
        patch.setattr(loop, "step", Mock(side_effect=RuntimeError("interrupted")))
        with pytest.raises(RuntimeError, match="interrupted"):
            with recording(
                experiment="test", run="warm", clocks=CLOCKS, directory=track_dir
            ) as run:
                out = run.out
                self_play(settings, run, updates=1)
    assert not (out / "state/current.json").exists()
    milestone = out / "policies/00000000-raw.safetensors"
    initial_policy = milestone.read_bytes()
    records = out / "runs/test/warm/_training"
    starting_attempt = records / "attempts/0.json"
    initial = json.loads(starting_attempt.read_bytes())
    reference = initial["inputs"]["pretrained"]
    digest = reference["sha256"]
    assert digest == file_sha256(out / reference["path"]) == file_sha256(policy)
    config = records / "config.json"
    original_config = config.read_bytes()
    assert settings.match is not None
    for changed, refusal in (
        (
            {"learning": settings.learning.model_copy(update={"logit_z_loss": 0.0})},
            "resumed learning settings differ",
        ),
        (
            {"match": settings.match.model_copy(update={"decklists": "closed"})},
            "resumed match differs",
        ),
    ):
        with pytest.raises(ValueError, match=refusal):
            with recording(
                experiment="test",
                run="warm",
                clocks=CLOCKS,
                directory=track_dir,
                resume=True,
            ) as run:
                self_play(settings.model_copy(update=changed), run, updates=1)
        assert json.loads(starting_attempt.read_bytes()) == initial
        assert milestone.read_bytes() == initial_policy
        assert config.read_bytes() == original_config
        assert not (out / "state/current.json").exists()
    config.unlink()

    other, _ = loop.create(base, seed=SEED + 1)
    replacement = loop.write_policy(
        other.agent,
        base,
        Counts(),
        tmp_path / "replacement.safetensors",
        "raw",
        seed=SEED + 1,
    )
    replacement.replace(policy)
    assert file_sha256(policy) != digest
    with pytest.raises(
        ValueError, match=f"resumed pretrained checkpoint differs.*{digest}"
    ):
        with recording(
            experiment="test",
            run="warm",
            clocks=CLOCKS,
            directory=track_dir,
            resume=True,
        ) as run:
            self_play(settings, run, updates=1)
    assert json.loads(starting_attempt.read_bytes()) == initial
    assert milestone.read_bytes() == initial_policy
    assert not (out / "state/current.json").exists()
    assert not config.exists()

    policy.unlink()
    published = load_checkpoint(milestone)[0].state_dict()
    create = loop.create

    def check_initial_weights(
        settings: SelfPlay,
        *,
        seed: int,
        backend: SelfPlayBackend | None = None,
        pretrained_path: Path | None = None,
    ) -> tuple[SelfPlayLearner, BackendPolicy | None]:
        learner, ema = create(
            settings, seed=seed, backend=backend, pretrained_path=pretrained_path
        )
        assert isinstance(learner.agent, ActorCritic)
        torch.testing.assert_close(
            learner.agent.state_dict(), published, rtol=0, atol=0
        )
        return learner, ema

    with monkeypatch.context() as patch:
        patch.setattr(loop, "create", check_initial_weights)
        with recording(
            experiment="test",
            run="warm",
            clocks=CLOCKS,
            directory=track_dir,
            resume=True,
        ) as run:
            self_play(settings, run, updates=1)
    attempt = json.loads(starting_attempt.read_bytes())
    assert attempt["prior_attempts"] == [initial]
    assert attempt["inputs"]["pretrained"] == reference
    assert milestone.read_bytes() == initial_policy
    assert config.read_bytes() == original_config

    retained = out / reference["path"]
    admitted = retained.read_bytes()
    policy.write_bytes(admitted)
    for damage in (None, b"damaged copy"):
        if damage is None:
            retained.unlink()
        else:
            retained.write_bytes(damage)
        with pytest.raises(
            ValueError, match=f"retained pretrained checkpoint {digest}"
        ):
            with recording(
                experiment="test",
                run="warm",
                clocks=CLOCKS,
                directory=track_dir,
                resume=True,
            ) as run:
                self_play(settings, run, updates=2)
        assert not (records / "attempts/1.json").exists()
    retained.write_bytes(admitted)
    policy.unlink()
    with recording(
        experiment="test", run="warm", clocks=CLOCKS, directory=track_dir, resume=True
    ) as run:
        final = self_play(settings, run, updates=2)
    assert final.name == "00000002-ema.safetensors"
    resumed = json.loads((records / "attempts/1.json").read_bytes())
    assert resumed["inputs"]["pretrained"] == reference
    assert resumed["learner_digest"] == initial["learner_digest"]


@pytest.mark.parametrize(
    "save_format", ["setup", "legacy-setup", "legacy-references", "legacy-save"]
)
def test_continued_child_uses_inputs_bound_to_the_inherited_save(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, save_format: str
) -> None:
    learning = DampedPolicyLearning(gradient="damped_policy")
    base = _settings(learning).model_copy(
        update={"batch_closure": "exact-quota", "transitions": 4}
    )
    start, teacher = tmp_path / "start.safetensors", tmp_path / "teacher.safetensors"
    learner, _ = loop.create(base, seed=SEED)
    loop.write_policy(learner.agent, base, Counts(), start, "raw", seed=SEED)
    other, _ = loop.create(base, seed=SEED + 1)
    loop.write_policy(other.agent, base, Counts(), teacher, "raw", seed=SEED + 1)
    settings = base.model_copy(
        update={
            "pretrained": start,
            "teacher": teacher,
            "learning": learning.model_copy(
                update={"kickstart": Kickstart(policy_weight=0.2, fade_updates=4)}
            ),
        }
    )
    track = tmp_path / "track"
    with recording(
        experiment="test",
        run="parent",
        clocks=CLOCKS,
        directory=track,
        seed=SEED,
    ) as run:
        self_play(settings, run, updates=1)
        parent = run.files.run_file()
        assert parent is not None
        parent_out = run.out

    (save,) = (parent_out / "state").glob("save-*")
    arrays, header = read_safetensors(save / "learner.safetensors")
    inputs = json.loads(header["inputs"])
    saved = json.loads((save / "state.json").read_bytes())
    assert saved["extra"]["inputs_sha256"] == canonical_sha256(inputs)
    assert inputs["pretrained"]["sha256"] == file_sha256(start)
    assert inputs["teacher"]["sha256"] == file_sha256(teacher)
    assert settings.match is not None
    assert inputs["decks"] == run_record.explicit_fields(settings.match)
    assert inputs["behavior"] == "current-self"
    assert "readings" not in saved["extra"]
    assert "buffers" not in header
    assert saved["extra"]["producing_run"] == parent.id
    assert header["counts_sha256"] == canonical_sha256(saved["extra"])
    assert inputs["policy_input"]["readings"] and inputs["policy_input"]["buffers"]

    child_out = track / "test/child/out"
    copytree(parent_out, child_out)
    records = child_out / "runs/test/child/_training"
    inherited = (child_out / "state/current.json").read_bytes()
    lineage = Continuation(parent=parent.source_key, clock="updates", value=1)

    def train_child(recipe: SelfPlay = settings, *, create: bool = False) -> Path:
        with recording(
            experiment="test",
            run="child",
            clocks=CLOCKS,
            directory=track,
            seed=SEED,
            continues=lineage if create else None,
            resume=not create,
        ) as run:
            return self_play(recipe, run, updates=2)

    child_save = child_out / "state" / save.name
    child_weights = child_save / "learner.safetensors"
    if save_format != "setup":
        saved["extra"].pop("producing_run")
        saved["extra"]["readings"] = inputs["policy_input"]["readings"]
        header["buffers"] = canonical_json(inputs["policy_input"]["buffers"]).decode()
        if save_format == "legacy-save":
            del saved["extra"]["inputs_sha256"]
            del header["inputs"]
        else:
            if save_format == "legacy-setup":
                legacy = {
                    key: value for key, value in inputs.items() if key != "collection"
                }
            else:
                legacy = {
                    "decks": None,
                    "pretrained": inputs["pretrained"],
                    "teacher": inputs["teacher"],
                }
            header["inputs"] = canonical_json(legacy).decode()
            saved["extra"]["inputs_sha256"] = canonical_sha256(legacy)
        (child_save / "state.json").write_text(json.dumps(saved))
        header["counts_sha256"] = canonical_sha256(saved["extra"])
        write_safetensors(child_weights, arrays, header)
        assert train_child(create=True).name == "00000002-ema.safetensors"
        attempt = json.loads((records / "attempts/1.json").read_bytes())
        assert attempt["inputs"] == {**inputs, "snapshot": {}}
        return

    write_safetensors(child_weights, arrays, {**header, "inputs": "{}"})
    with pytest.raises(ValueError, match="saved inputs differ from inputs_sha256"):
        train_child(create=True)
    assert not records.exists()
    write_safetensors(child_weights, arrays, header)

    with pytest.raises(ValueError, match="resumed collection setting learning_seats"):
        train_child(settings.model_copy(update={"learning_seats": "one"}))
    assert not records.exists()

    # Another valid update-one save differs only in lineage and execution.
    alternate_out = track / "test/alternate/out"
    with recording(
        experiment="test", run="alternate", clocks=CLOCKS, directory=track, seed=SEED
    ) as run:
        self_play(settings.model_copy(update={"transitions": 8}), run, updates=1)
    alternate = read_state(alternate_out / "state")
    assert alternate is not None and alternate.record.at["updates"] == 1

    supplied = start.read_bytes()
    copyfile(teacher, start)
    with pytest.raises(ValueError, match="resumed pretrained checkpoint differs"):
        train_child()
    assert not records.exists()
    assert (child_out / "state/current.json").read_bytes() == inherited
    start.unlink()
    teacher.unlink()

    with monkeypatch.context() as patch:
        patch.setattr(loop, "step", Mock(side_effect=RuntimeError("interrupted child")))
        with pytest.raises(RuntimeError, match="interrupted child"):
            train_child()
    assert (child_out / "state/current.json").read_bytes() == inherited
    attempt_path = records / "attempts/1.json"
    first = json.loads(attempt_path.read_bytes())
    config = (records / "config.json").read_bytes()
    assert first["inputs"] == {**inputs, "snapshot": {}}
    archived = child_out / first["continuation"]["save"]
    assert (
        read_safetensor_metadata(archived / "learner.safetensors")["inputs"]
        == header["inputs"]
    )
    assert (child_out / inputs["pretrained"]["path"]).read_bytes() == supplied

    pointer = child_out / "state/current.json"
    pointer.unlink()
    with pytest.raises(ValueError) as error:
        train_child()
    assert "requires a selected save at update 1 or later" in str(error.value)
    assert str(archived) in str(error.value)
    assert not pointer.exists()
    assert list((records / "attempts").iterdir()) == [attempt_path]
    assert json.loads(attempt_path.read_bytes()) == first
    assert (records / "config.json").read_bytes() == config
    replacement = child_save.with_name("save-00000099")
    copytree(alternate.path, replacement)
    pointer.write_text(json.dumps({"save": replacement.name}))
    with pytest.raises(
        ValueError, match="selected save differs from the admitted inherited save"
    ) as error:
        train_child()
    assert str(archived) in str(error.value)
    assert json.loads(attempt_path.read_bytes()) == first
    # Etude may prune the original after selecting the replacement.
    copytree(
        archived,
        child_save,
        dirs_exist_ok=True,
        ignore=ignore_patterns("manifest.json"),
    )
    pointer.write_bytes(inherited)
    rmtree(replacement)

    # A stop before the first child update can commit its own save at update one.
    stop = tmp_path / "stop"
    monkeypatch.setenv("ETUDE_STOP_FILE", str(stop))
    stop.touch()
    with pytest.raises(Stopped):
        train_child()
    stop.unlink()
    planned = read_state(child_out / "state")
    assert planned is not None and planned.record.extra is not None
    assert planned.record.at["updates"] == 1
    assert planned.record.extra["producing_run"] == "test/child"
    planned_digest = canonical_sha256(run_record.state_manifest(planned.path))
    assert planned_digest != first["restored_state_sha256"]
    planned_attempt = json.loads(attempt_path.read_bytes())
    assert planned_attempt.pop("prior_attempts") == [first]
    assert planned_attempt["restored_state_sha256"] == first["restored_state_sha256"]

    assert train_child().name == "00000002-ema.safetensors"
    assert (records / "config.json").read_bytes() == config
    retried = json.loads(attempt_path.read_bytes())
    assert retried["prior_attempts"] == [first, planned_attempt]
    assert retried["restored_state_sha256"] == planned_digest
    assert retried["inputs"] == first["inputs"]
    assert (child_out / "state/current.json").read_bytes() != inherited


def test_fresh_iteration_retains_local_policy_once_for_both_roles(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("ETUDE_EXPERIMENT", raising=False)
    monkeypatch.delenv("ETUDE_RUN", raising=False)
    settings = _settings(DampedPolicyLearning(gradient="damped_policy"))
    learner, _ = loop.create(settings, seed=SEED)
    policy = loop.write_policy(
        learner.agent,
        settings,
        Counts(),
        tmp_path / "policy.safetensors",
        "raw",
        seed=SEED,
    )
    settings = settings.model_copy(
        update={
            "pretrained": policy,
            "teacher": policy,
            "learning": settings.learning.model_copy(
                update={"kickstart": Kickstart(policy_weight=0.1, fade_updates=1)}
            ),
        }
    )
    out = tmp_path / "warm"
    loop.fresh_iteration(settings, backend=resolve("torch"), seed=SEED, out=out)
    config = json.loads((out / "config.json").read_bytes())
    assert (
        config["settings"]["learning"]["kickstart"].keys()
        == Kickstart.model_fields.keys()
    )
    ref = config["inputs"]["pretrained"]
    assert ref == config["inputs"]["teacher"]
    digest = file_sha256(policy)
    assert ref["sha256"] == digest and ref["run"] is None and ref["update"] == 0
    (companion,) = (out / "inputs").iterdir()
    assert companion == out / ref["path"]
    assert companion.name == f"policy-{digest}.safetensors"
    assert file_sha256(companion) == digest


def test_run_record_retains_the_exact_raw_and_ema_inputs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    track_dir = tmp_path / "track"
    monkeypatch.setenv("ETUDE_TRACK_DIR", str(track_dir))
    monkeypatch.setenv("ETUDE_HOME", str(tmp_path / "etude"))
    monkeypatch.setenv("ETUDE_EXPERIMENT", "test")
    monkeypatch.setenv("ETUDE_RUN", "producer")
    monkeypatch.setenv("ETUDE_SEED", str(SEED))
    settings = _settings(DampedPolicyLearning(gradient="damped_policy")).model_copy(
        update={"batch_closure": "exact-quota", "transitions": 4}
    )
    with track(clocks=CLOCKS, strict=True) as run:
        ema = self_play(settings, run, updates=1)
        producer = run.address
        producer_out = run.out
    raw = ema.with_name("00000001-raw.safetensors")
    assert ema.name == "00000001-ema.safetensors"

    staging = tmp_path / "staged"
    staging.mkdir()
    monkeypatch.setenv("ETUDE_INPUTS_DIR", str(staging))
    copyfile(ema, staging / "start")
    copyfile(raw, staging / "teacher")
    replacement = raw.with_name("00000000-raw.safetensors")
    loaded: dict[str, str] = {}
    load_policy = loop.load_published_policy

    def replace_before_loading(
        settings: SelfPlay,
        space: ObservationSpace,
        backend: SelfPlayBackend,
        path: Path,
        *,
        role: Literal["pretrained", "teacher"],
    ) -> BackendPolicy:
        # Replace the caller's path after admission but before either load.
        new_file = staging / f"{role}-replacement"
        copyfile(replacement, new_file)
        original = settings.pretrained if role == "pretrained" else settings.teacher
        assert original is not None
        new_file.replace(original)
        loaded[role] = file_sha256(path)
        return load_policy(settings, space, backend, path, role=role)

    monkeypatch.setenv("ETUDE_RUN", "consumer")
    with monkeypatch.context() as patch, track(clocks=CLOCKS, strict=True) as run:
        patch.setattr(loop, "load_published_policy", replace_before_loading)
        warm = settings.model_copy(
            update={
                "pretrained": run.input("start"),
                "teacher": run.input("teacher"),
                "learning": settings.learning.model_copy(
                    update={"kickstart": Kickstart(policy_weight=0.1, fade_updates=1)}
                ),
            }
        )
        self_play(warm, run, updates=1)
        out = run.out

    records = out / "runs/test/consumer/_training"
    config = json.loads((records / "config.json").read_bytes())
    attempt = json.loads((records / "attempts/0.json").read_bytes())
    assert attempt["inputs"] == config["inputs"]
    initial, _ = load_checkpoint(str(out / "policies/00000000-raw.safetensors"))
    expected, _ = load_checkpoint(str(ema))
    for name, tensor in expected.state_dict().items():
        torch.testing.assert_close(initial.state_dict()[name], tensor, rtol=0, atol=0)
    for role, policy in (("pretrained", ema), ("teacher", raw)):
        assert role not in config["settings"]
        ref = config["inputs"][role]
        assert (ref["experiment"], ref["run"], ref["update"]) == ("test", "producer", 1)
        assert ref["sha256"] == loaded[role] == file_sha256(policy)
        assert ref["path"] == f"inputs/policy-{ref['sha256']}.safetensors"
        assert file_sha256(out / ref["path"]) == ref["sha256"]
        artifact = Input.model_validate(ref["artifact"])
        assert (artifact.run, artifact.key) == (producer, f"out/policies/{policy.name}")
        assert artifact.uri == policy.as_uri()
        assert artifact.sha256 == ref["sha256"]
    assert (
        config["inputs"]["teacher"]["sha256"]
        != config["inputs"]["pretrained"]["sha256"]
    )
    save_name = json.loads((out / "state/current.json").read_bytes())["save"]
    saved = json.loads((out / "state" / save_name / "state.json").read_bytes())
    assert saved["extra"]["teacher_sha256"] == loaded["teacher"]
    pretrained = config["inputs"]["pretrained"]
    teacher = config["inputs"]["teacher"]
    replay = warm.model_copy(
        update={
            "pretrained": out / pretrained["path"],
            "teacher": out / teacher["path"],
        }
    )
    assert (
        learner_digest(replay.model_copy(update={"teacher": ema}))
        != config["learner_digest"]
    )

    # The same run, key and size cannot identify different bytes.
    content = raw.read_bytes()
    different = tmp_path / "different.safetensors"
    different.write_bytes(content[:-1] + bytes([content[-1] ^ 1]))
    different.replace(raw)
    assert run_record.stored_policy(teacher, "raw", len(content)) is None

    rmtree(producer_out.parent)
    assert not ema.exists() and not raw.exists()
    assert config["learner_digest"] == learner_digest(replay)
    fresh_out = tmp_path / "fresh"
    loop.fresh_iteration(replay, backend=resolve("torch"), seed=SEED, out=fresh_out)
    fresh = json.loads((fresh_out / "config.json").read_bytes())
    assert fresh["learner_digest"] == config["learner_digest"]
    for role in ("pretrained", "teacher"):
        retained = fresh["inputs"][role]
        assert "artifact" not in retained
        assert file_sha256(fresh_out / retained["path"]) == loaded[role]


def test_fresh_iteration_trains_and_publishes_deck_belief(tmp_path: Path) -> None:
    source = UniformDecks(
        decks=(
            Deck({"Forest": 18, "Badgermole Cub": 22}),
            Deck({"Mountain": 18, "Combustion Technique": 22}),
        ),
        decklists="closed",
    )
    belief = DeckBeliefTraining(
        sem_dim=8,
        card_dim=16,
        hidden_dim=32,
        context_dim=16,
        warmup_games=1,
        steps_per_update=1,
        batch_size=4,
        prefixes_per_row=1,
        roots_per_seat=2,
    )
    settings = SelfPlay(
        deck_source=source,
        model=ModelConfig(hidden_dim=16, num_attention_heads=2, world=WORLD_SETUP),
        learning=Learning(horizon=1, epochs=1, minibatches=1),
        streams=2,
        transitions=16,
        games_per_stream=1,
        run_settings=RunSettings(record_games=1.0, combat_probe_every=0),
        deck_belief=belief,
    )
    out = tmp_path / "fresh"
    result = loop.fresh_iteration(
        settings, backend=resolve("torch"), seed=SEED, out=out
    )
    assert result.metrics["deck_belief/steps"] == 1
    checkpoint = read_deck_hypothesizer_metadata(out / "beliefs/00000001.safetensors")
    assert checkpoint.seen_games == result.metrics["deck_belief/games_ingested"] > 0
    assert checkpoint.fit_metrics["steps"] == 1.0


@pytest.mark.parametrize("field", ["focus_film", "stream_norm"])
def test_resume_refuses_changed_model_settings(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, field: str
) -> None:
    settings = gray_ogre_self_play(horizon=2)
    out = tmp_path / "out"
    monkeypatch.setenv("ETUDE_OUT", str(out))
    with recording(
        experiment="test", run="policy", clocks=CLOCKS, directory=tmp_path / "track"
    ) as run:
        self_play(settings, run, updates=1)
    (state,) = (out / "state").glob("save-*/state.json")
    saved = json.loads(state.read_text())
    initial = out / "policies/00000000-raw.safetensors"
    assert "model" not in load_metadata(initial)["bc"]["counts"]
    assert saved["extra"]["model"] == settings.model.checkpoint_payload()
    initial.unlink()  # A run with recorded settings is self-contained.
    changed = settings.model_copy(
        update={"model": settings.model.model_copy(update={field: True})}
    )
    with recording(
        experiment="test",
        run="policy",
        clocks=CLOCKS,
        directory=tmp_path / "track",
        resume=True,
    ) as run:
        with pytest.raises(ValueError, match=f"{field}: False -> True"):
            self_play(changed, run, updates=2)


def test_resume_requires_the_saved_learning_settings(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    settings = _settings(DampedPolicyLearning(gradient="damped_policy"))
    out = tmp_path / "out"
    track = tmp_path / "track"
    monkeypatch.setenv("ETUDE_OUT", str(out))
    with recording(
        experiment="test", run="policy", clocks=CLOCKS, directory=track
    ) as run:
        self_play(settings, run, updates=1)
        parent = run.files.run_file()
        assert parent is not None
    records = out / "runs/test/policy/_training"
    config_path = records / "config.json"
    config = config_path.read_bytes()
    attempt_path = records / "attempts/0.json"
    attempt = attempt_path.read_bytes()
    (state,) = (out / "state").glob("save-*/state.json")
    saved = json.loads(state.read_text())
    assert saved["extra"]["learning"] == settings.learning.model_dump(mode="json")
    assert "learning" not in Counts().model_dump()

    changed = settings.model_copy(
        update={"learning": settings.learning.model_copy(update={"logit_z_loss": 0})}
    )
    with recording(
        experiment="test", run="policy", clocks=CLOCKS, directory=track, resume=True
    ) as run:
        with pytest.raises(ValueError, match="resumed learning settings differ"):
            self_play(changed, run, updates=2)

    child_out = tmp_path / "child"
    copytree(out, child_out)
    with monkeypatch.context() as patch:
        patch.setenv("ETUDE_OUT", str(child_out))
        with pytest.raises(ValueError, match="resumed learning settings differ"):
            with recording(
                experiment="test",
                run="child",
                clocks=CLOCKS,
                directory=track,
                continues=Continuation(
                    parent=parent.source_key, clock="updates", value=1
                ),
            ) as run:
                self_play(changed, run, updates=2)
    assert not (child_out / "runs/test/child/_training").exists()
    assert not (child_out / "inputs").exists()

    del saved["extra"]["learning"]
    state.write_text(json.dumps(saved))
    with recording(
        experiment="test", run="policy", clocks=CLOCKS, directory=track, resume=True
    ) as run:
        with pytest.raises(
            ValueError,
            match="predates recorded learning settings.*revision that started the run",
        ):
            self_play(settings, run, updates=2)
    assert config_path.read_bytes() == config
    assert attempt_path.read_bytes() == attempt
    assert list((records / "attempts").iterdir()) == [attempt_path]
    assert not list(out.glob(".*"))


def test_resume_accepts_default_omissions_in_saved_declaration_and_observation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    settings = gray_ogre_self_play(horizon=2)
    out = tmp_path / "out"
    track = tmp_path / "track"
    monkeypatch.setenv("ETUDE_OUT", str(out))
    prior = {
        "device": "cpu",
        "record_games": 0.0,
        "diagnostics": "standard",
        "stall_seconds": 600,
        "statistics": False,
    }
    with recording(
        experiment="test", run="policy", clocks=CLOCKS, directory=track, config=prior
    ) as run:
        self_play(settings, run, updates=1)
    (learner,) = (out / "state").glob("save-*/learner.safetensors")
    arrays, header = read_safetensors(learner)
    observation = json.loads(header["observation"])
    assert observation.pop("max_stack_objects") == 32
    assert observation.pop("action_overflow") == "error"
    header["observation"] = json.dumps(observation)
    write_safetensors(learner, arrays, header)

    with pytest.raises(EtudeError, match="backend was None, is 'mlx'"):
        recording(
            experiment="test",
            run="policy",
            clocks=CLOCKS,
            directory=track,
            config=SelfPlayRecipe(backend="mlx"),
            resume=True,
        )
    with pytest.raises(ValueError, match="resumed collection setting games_per_stream"):
        with recording(
            experiment="test",
            run="policy",
            clocks=CLOCKS,
            directory=track,
            config=SelfPlayRecipe(),
            resume=True,
        ) as run:
            self_play(
                settings.model_copy(update={"games_per_stream": 2}), run, updates=2
            )
    with recording(
        experiment="test",
        run="policy",
        clocks=CLOCKS,
        directory=track,
        config=SelfPlayRecipe(),
        resume=True,
    ) as run:
        resumed = self_play(settings, run, updates=2)
    assert resumed.name == "00000002-raw.safetensors"


@pytest.mark.parametrize("boundary", ["attempt", "policy", "save"])
def test_resume_refuses_a_model_that_reads_its_inputs_differently(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, boundary: str
) -> None:
    settings = gray_ogre_self_play(horizon=2).model_copy(
        update={
            "learning": Learning(horizon=2, epochs=1, minibatches=1),
            "batch_closure": "exact-quota",
            "transitions": 4,
        }
    )
    out = tmp_path / "out"
    monkeypatch.setenv("ETUDE_OUT", str(out))

    def train(*, resume: bool = False, updates: int = 1) -> Path:
        with recording(
            experiment="test",
            run="policy",
            clocks=CLOCKS,
            directory=tmp_path / "track",
            seed=SEED,
            resume=resume,
        ) as run:
            return self_play(settings, run, updates=updates)

    write_json = run_record.atomic_json

    def interrupt_after_attempt(path: str | Path, value: object) -> None:
        write_json(path, value)
        if Path(path).name == "0.json":
            raise RuntimeError("interrupted")

    if boundary == "save":
        train()
    else:
        with monkeypatch.context() as patch:
            if boundary == "attempt":
                patch.setattr(run_record, "atomic_json", interrupt_after_attempt)
            else:
                patch.setattr(
                    loop, "step", Mock(side_effect=RuntimeError("interrupted"))
                )
            with pytest.raises(RuntimeError, match="interrupted"):
                train()
    records = out / "runs/test/policy/_training"
    attempt = records / "attempts/0.json"
    committed = attempt.read_bytes()
    milestone = out / "policies/00000000-raw.safetensors"
    baseline = milestone.read_bytes() if boundary != "attempt" else None
    assert milestone.exists() == (baseline is not None)
    assert (out / "state/current.json").exists() == (boundary == "save")

    # The rule changes between the start and the resume: timestamps read as stored.
    def changed(space: ObservationSpace) -> dict[str, tuple[Reading, ...]]:
        readings = fresh_readings(space)
        return {
            key: tuple(
                Reading.AS_IS if value is Reading.RANK else value for value in values
            )
            for key, values in readings.items()
        }

    with monkeypatch.context() as patch:
        patch.setattr(policy_module, "fresh_readings", changed)
        with pytest.raises(
            ValueError, match=r"agent_permanents\.timestamp: rank -> as_is"
        ):
            train(resume=True, updates=2)
    if boundary == "attempt":
        state = resolve("torch").state
        policy_buffers = state.policy_buffers

        def changed_lookup(agent: BackendPolicy) -> dict[str, np.ndarray]:
            buffers = policy_buffers(agent)
            name, value = next(
                (name, value) for name, value in buffers.items() if value.size
            )
            changed = value.copy()
            changed.reshape(-1).view(np.uint8)[0] ^= 1
            return {**buffers, name: changed}

        with monkeypatch.context() as patch:
            patch.setattr(state, "policy_buffers", changed_lookup)
            with pytest.raises(ValueError, match="incompatible buffer"):
                train(resume=True, updates=2)
    assert attempt.read_bytes() == committed
    assert not (records / "attempts/1.json").exists()
    assert not (out / "policies/00000002-raw.safetensors").exists()
    if baseline is None:
        assert not milestone.exists()
    else:
        assert milestone.read_bytes() == baseline

    assert train(resume=True, updates=2).name == "00000002-raw.safetensors"
    if baseline is not None:
        assert milestone.read_bytes() == baseline
    original_inputs = json.loads(committed)["inputs"]
    retried = json.loads(attempt.read_bytes())
    assert retried["inputs"] == original_inputs


def test_resume_refuses_a_state_saved_before_readings_were_recorded(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    settings = gray_ogre_self_play(horizon=2).model_copy(
        update={"learning": Learning(horizon=2, epochs=1, minibatches=1)}
    )
    monkeypatch.setenv("ETUDE_OUT", str(tmp_path / "out"))
    monkeypatch.setenv("ETUDE_SEED", str(SEED))
    with recording(
        experiment="test", run="policy", clocks=CLOCKS, directory=tmp_path / "track"
    ) as run:
        self_play(settings, run, updates=1)
    # As written before readings were recorded: the model read legacy readings.
    (state,) = (tmp_path / "out" / "state").glob("save-*/state.json")
    saved = json.loads(state.read_text())
    saved["extra"].pop("inputs_sha256")
    saved["extra"].pop("producing_run")
    saved["extra"]["readings"] = None
    state.write_text(json.dumps(saved))
    weights = state.with_name("learner.safetensors")
    arrays, header = read_safetensors(weights)
    contract = json.loads(header.pop("inputs"))["policy_input"]
    header["buffers"] = canonical_json(contract["buffers"]).decode()
    header["counts_sha256"] = canonical_sha256(saved["extra"])
    write_safetensors(weights, arrays, header)

    with recording(
        experiment="test",
        run="policy",
        clocks=CLOCKS,
        directory=tmp_path / "track",
        resume=True,
    ) as run:
        with pytest.raises(
            ValueError,
            match=r"written before input readings were recorded.*"
            r"actions\.ability: as_is -> one_hot:15",
        ):
            self_play(settings, run, updates=2)


def test_resume_readings_accepts_a_legacy_state() -> None:
    space = ObservationSpace(gray_ogre_self_play(horizon=2).observation)
    fresh, legacy = fresh_readings(space), legacy_readings(space)
    run_record.resume_readings(None, run_record.named_readings(fresh), space)
    # A run warm-started from a legacy policy was built with legacy readings.
    run_record.resume_readings(
        None, run_record.named_readings(legacy), space, updates=3
    )


def test_resume_accepts_historical_memory_readings() -> None:
    space = ObservationSpace(
        ObservationConfig(
            max_decision_records=8,
            max_decision_references=16,
            max_decision_reference_details=32,
            max_decision_members=16,
        )
    )
    readings = fresh_readings(space)
    historical = {
        key: [str(value) for value in values]
        for key, values in readings.items()
        if key not in MEMORY_FIELDS
    }
    run_record.resume_readings(
        historical, run_record.named_readings(readings), space, updates=3
    )


def test_stop_keeps_registered_counts_at_the_completed_boundary(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    settings = gray_ogre_self_play(horizon=2)
    monkeypatch.setenv("ETUDE_OUT", str(tmp_path / "out"))
    stop = tmp_path / "stop"
    monkeypatch.setenv("ETUDE_STOP_FILE", str(stop))
    original_step = loop.step

    def stop_after_step(
        settings: SelfPlay,
        learner: Learner,
        ema: ActorCritic | None,
        collector: Collector,
        counts: Counts,
        rng: np.random.Generator,
        *,
        out: Path,
        backend: SelfPlayBackend | None = None,
        settings_digest: str | None = None,
    ) -> dict[str, object]:
        row = original_step(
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
        coordinates = {k: v for k, v in row.items() if k.startswith("coordinates/")}
        assert coordinates["coordinates/updates"] == 1
        assert "coordinates/model" not in coordinates
        assert "coordinates/learning" not in coordinates
        assert "coordinates/readings" not in coordinates
        assert all(isinstance(v, (int, float)) for v in coordinates.values())
        stop.touch()
        return row

    with monkeypatch.context() as patch:
        patch.setattr(loop, "step", stop_after_step)
        with pytest.raises(Stopped):
            with recording(
                experiment="test",
                run="stop",
                clocks=CLOCKS,
                directory=tmp_path / "track",
            ) as run:
                self_play(settings, run, updates=2)
    pointer = json.loads((tmp_path / "out/state/current.json").read_text())
    saved = json.loads(
        (tmp_path / "out/state" / pointer["save"] / "state.json").read_text()
    )
    assert saved["extra"]["updates"] == saved["at"]["updates"] == 1
    stop.unlink()
    with recording(
        experiment="test",
        run="stop",
        clocks=CLOCKS,
        directory=tmp_path / "track",
        resume=True,
    ) as run:
        assert self_play(settings, run, updates=2).name == "00000002-raw.safetensors"


@pytest.mark.parametrize("capture_failure", [False, True])
def test_numerical_failure_keeps_previous_policy_and_private_diagnostics(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capture_failure: bool
) -> None:
    settings = gray_ogre_self_play(horizon=2).model_copy(
        update={"learning": Learning(horizon=2, epochs=1, minibatches=1, ema=0.9)}
    )
    monkeypatch.setenv("ETUDE_OUT", str(tmp_path / "out"))
    with recording(
        experiment="test", run="failure", clocks=CLOCKS, directory=tmp_path / "track"
    ) as run:
        policy = self_play(settings, run, updates=1)
    original = policy.read_bytes()
    pointer = (tmp_path / "out/state/current.json").read_bytes()

    def fail(
        settings: SelfPlay,
        learner: Learner,
        ema: ActorCritic | None,
        counts: Counts,
        batch: RolloutBatch,
        rng: np.random.Generator,
        *,
        backend: SelfPlayBackend,
        targets: BatchTargets | None = None,
    ) -> UpdateDiagnostics:
        raise NumericalError(
            "fixture_nonfinite", {"values": torch.tensor([float("nan")])}
        )

    monkeypatch.setattr(loop, "learn", fail)
    if capture_failure:
        (tmp_path / "out/numerical-incident").touch()
    with pytest.raises(NumericalError, match="fixture_nonfinite") as caught:
        with recording(
            experiment="test",
            run="failure",
            clocks=CLOCKS,
            directory=tmp_path / "track",
            resume=True,
        ) as run:
            self_play(settings, run, updates=2)
    assert policy.read_bytes() == original
    assert (tmp_path / "out/state/current.json").read_bytes() == pointer
    assert not (tmp_path / "out/policies/00000002-raw.safetensors").exists()
    if capture_failure:
        assert any("incident capture failed" in note for note in caught.value.__notes__)
    else:
        receipt = next((tmp_path / "out/numerical-incident").glob("*/incident.json"))
        metadata = json.loads(receipt.read_text())
        assert metadata["iteration"] == 2 and metadata["completed_updates"] == 1
        assert "packed_actions/offsets" in metadata["tensors"]
        diagnostic = torch.load(receipt.with_name("state.pt"), weights_only=False)
        assert diagnostic["optimizer"]["state"] and diagnostic["ema"]


def test_live_ppo_requires_a_horizon_but_reads_records_that_omit_it() -> None:
    learning = Learning.model_validate({})
    assert learning.model_dump()["horizon"] is None
    assert json.loads(learning.model_dump_json())["horizon"] is None
    with pytest.raises(ValueError, match="PPO self-play requires a learning horizon"):
        _settings(learning)
    for invalid in (0, -1, True, 1.5):
        with pytest.raises(ValueError):
            Learning.model_validate({"horizon": invalid})
    fixed = Learning(horizon=2)
    assert Learning.model_validate_json(fixed.model_dump_json()) == fixed
    assert fixed.learning_rate.at(1) == fixed.learning_rate.at(2)
    assert fixed.tau.at(1) == fixed.tau.at(2)


def test_device_memory_observations(monkeypatch: pytest.MonkeyPatch) -> None:
    runtime = resolve("torch").runtime
    reset = Mock()
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda: 123)
    monkeypatch.setattr(torch.cuda, "max_memory_reserved", lambda: 456)
    monkeypatch.setattr(torch.cuda, "reset_peak_memory_stats", reset)
    monkeypatch.setattr(torch.mps, "current_allocated_memory", lambda: 12)
    monkeypatch.setattr(torch.mps, "driver_allocated_memory", lambda: 45)
    cuda = loop.resource_metrics(runtime, "cuda")
    assert cuda["memory/peak_allocated_cuda_bytes"] == 123
    assert cuda["coordinates/vram_peak_bytes"] == 456
    assert "memory/peak_reserved_cuda_bytes" not in cuda
    mps = loop.resource_metrics(runtime, "mps")
    assert mps["memory/allocated_mps_bytes"] == 12
    assert mps["memory/driver_allocated_mps_bytes"] == 45
    assert "coordinates/vram_peak_bytes" not in mps
    assert "coordinates/vram_peak_bytes" not in loop.resource_metrics(runtime, "cpu")
    runtime.reset_peak_memory("mps")
    runtime.reset_peak_memory("cpu")
    reset.assert_not_called()
    runtime.reset_peak_memory("cuda")
    reset.assert_called_once_with()


@pytest.mark.parametrize("device", ["mps", "gpu"])
def test_mlx_memory_observations(monkeypatch: pytest.MonkeyPatch, device: str) -> None:
    mx = pytest.importorskip("mlx.core")
    backend = resolve("mlx")
    runtime = backend.runtime
    monkeypatch.setattr(mx, "get_active_memory", lambda: 123)
    monkeypatch.setattr(mx, "get_peak_memory", lambda: 456)
    reset = Mock()
    monkeypatch.setattr(mx, "reset_peak_memory", reset)
    assert "coordinates/vram_peak_bytes" not in loop.resource_metrics(runtime, "cpu")
    runtime.reset_peak_memory("cpu")
    reset.assert_not_called()
    gpu = loop.resource_metrics(runtime, device)
    assert gpu["coordinates/vram_peak_bytes"] == 456
    assert gpu["memory/active_mlx_bytes"] == 123
    runtime.reset_peak_memory(device)
    reset.assert_called_once_with()
    monkeypatch.setattr(mx, "get_active_memory", lambda: 12)
    monkeypatch.setattr(mx, "get_peak_memory", lambda: 45)
    next_window = loop.resource_metrics(backend.runtime, device)
    assert next_window["coordinates/vram_peak_bytes"] == 123
    assert next_window["memory/active_mlx_bytes"] == 12


def test_self_play_reads_peak_before_resetting_each_update(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    backend = resolve("torch")
    counter = Mock()
    counter.read.side_effect = [456, 123]
    monkeypatch.setattr(backend.runtime, "vram_peak_bytes", counter.read)
    monkeypatch.setattr(backend.runtime, "reset_peak_memory", counter.reset)
    monkeypatch.setenv("ETUDE_OUT", str(tmp_path / "out"))
    track = tmp_path / "track"
    with recording(
        experiment="test", run="vram", clocks=CLOCKS, directory=track
    ) as run:
        self_play(gray_ogre_self_play(horizon=2), run, updates=2, backend=backend)

    points = read(track, "test", "vram").points(
        "coordinates/vram_peak_bytes", "updates"
    )
    assert list(points.x) == [1, 2]
    assert list(points.y) == [456, 123]
    assert counter.mock_calls == [call.read("cpu"), call.reset("cpu")] * 2


def test_damped_forward_floor_records_two_updates(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    default = DampedPolicyLearning(gradient="damped_policy")
    assert default.model_dump()["reference_forward_kl"] == 0.0
    with pytest.raises(ValueError):
        DampedPolicyLearning(gradient="damped_policy", reference_forward_kl=-1)
    learning = DampedPolicyLearning(
        gradient="damped_policy",
        reference_forward_kl=0.002,
        advantage_quantile=0,
        min_advantage=0,
    )
    assert learning.model_dump()["reference_forward_kl"] == 0.002
    monkeypatch.setenv("ETUDE_OUT", str(tmp_path / "out"))
    monkeypatch.setenv("ETUDE_SEED", str(SEED))
    with recording(
        experiment="test", run="floor", clocks=CLOCKS, directory=tmp_path / "track"
    ) as run:
        self_play(_settings(learning), run, updates=2)
    data = read(tmp_path / "track", "test", "floor")
    assert list(
        data.points("reference_forward_kl_coefficient", "updates").y
    ) == pytest.approx([0.002] * 2)
    measured = data.points("reference_forward_kl", "updates")
    assert list(measured.x) == [1, 2]
    assert np.isfinite(measured.y).all() and np.any(np.asarray(measured.y) > 0)
    assert list(data.points("logit_z_loss_coefficient", "updates").y) == [1e-4, 1e-4]
    assert np.all(np.asarray(data.points("logit_z_loss", "updates").y) > 0)


@pytest.mark.parametrize("backend_name", ["torch", "mlx"])
def test_stabilization_switches_record_one_self_play_update(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, backend_name: BackendName
) -> None:
    if backend_name == "mlx":
        pytest.importorskip("mlx.core")
    backend = resolve(backend_name)
    default = DampedPolicyLearning(gradient="damped_policy")
    assert default.model_dump()["logit_z_loss"] == 1e-4
    with pytest.raises(ValueError):
        DampedPolicyLearning(gradient="damped_policy", logit_z_loss=-1)
    learning = DampedPolicyLearning(
        gradient="damped_policy",
        advantage_quantile=0,
        min_advantage=0,
    )
    base = _settings(learning)
    model = ModelConfig.model_validate(
        {
            **base.model.model_dump(),
            "attention_layers": 2,
            "attention_qk_norm_scale": 1.5,
            "attention_exclusive": True,
        }
    )
    settings = base.model_copy(update={"model": model, "bucketed_shapes": True})
    monkeypatch.setenv("ETUDE_OUT", str(tmp_path / "out"))
    with recording(
        experiment="test",
        run="stabilization",
        clocks=CLOCKS,
        seed=SEED,
        directory=tmp_path / "track",
    ) as run:
        checkpoint = self_play(settings, run, updates=1, backend=backend)
    data = read(tmp_path / "track", "test", "stabilization")
    assert list(data.points("logit_z_loss_coefficient", "updates").y) == [1e-4]
    (measured,) = data.points("logit_z_loss", "updates").y
    assert np.isfinite(measured) and measured > 0
    assert list(data.points("numerical/nonfinite_count", "updates").y) == [0]
    assert list(data.points("numerical/rejected_steps", "updates").y) == [0]
    for layer in ("attention_0", "attention_1"):
        (norm,) = data.points(f"numerical/module_gradient_norm/{layer}", "updates").y
        assert np.isfinite(norm) and norm > 0
    policy, space = backend.load_policy(str(checkpoint))
    assert policy.config == model
    control = model.model_copy(
        update={
            "attention_qk_norm": False,
            "attention_exclusive": False,
            "attention_qk_norm_scale": 1.3,
        }
    )
    assert architecture_identity(policy.config, space) != architecture_identity(
        control, space
    )


def test_combat_probe_cadence_and_training_state(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    settings = _settings(Learning(horizon=4, epochs=1, minibatches=1, ema=0.9))
    states = []
    for every in (0, 1, 2):
        name = f"probe-{every}"
        config = settings.model_copy(
            update={
                "run_settings": RunSettings(
                    combat_probe_every=every, combat_probe_rows=4
                )
            }
        )
        monkeypatch.setenv("ETUDE_OUT", str(tmp_path / name))
        track = tmp_path / "track"
        with recording(
            experiment="test", run=name, clocks=CLOCKS, directory=track, seed=SEED
        ) as run:
            self_play(config, run, updates=4)
        recorded = read(track, "test", name)
        expected = list(range(every, 5, every)) if every else []
        for key in (
            "combat/attack/gap",
            "combat/attack/shift/my_creatures_9_9",
            "time/combat_probe",
        ):
            assert list(recorded.points(key, "updates").x) == expected
        for sample in recorded.points("combat/attack/decisions", "updates").y:
            assert 1 <= sample <= 4
        seconds = sum(
            recorded.points(key, "updates").y
            for key in ("time/collection", "time/learning")
        )
        np.testing.assert_allclose(
            recorded.points("coordinates/training_seconds", "updates").y,
            np.cumsum(seconds),
        )
        with recording(
            experiment="test",
            run=name,
            clocks=CLOCKS,
            directory=track,
            resume=True,
            seed=SEED,
        ) as run:
            learner, ema = loop.create(config, seed=SEED)
            assert ema is not None
            loop.resume_training(config, run, loop.default_backend(), learner, ema)
            states.append(
                (
                    learner.agent.state_dict(),
                    ema.state_dict(),
                    learner.optimizer.state_dict(),
                )
            )
    for state in states[1:]:
        torch.testing.assert_close(state, states[0], rtol=0, atol=0)


def test_combat_probe_run_settings_preserve_default_serialization() -> None:
    assert (
        not {"combat_probe_rows", "combat_probe_every"}
        & RunSettings().model_dump().keys()
    )
    custom = RunSettings(combat_probe_every=0, combat_probe_rows=2)
    assert RunSettings.model_validate_json(custom.model_dump_json()) == custom
