"""Self-play records bind settings and input bytes across interrupted and continued runs."""

from collections.abc import Iterator
from contextlib import contextmanager
from functools import partial
import hashlib
import json
from pathlib import Path
from shutil import copyfile, copytree, ignore_patterns, rmtree
from typing import BinaryIO, Literal
from unittest.mock import Mock

from etude.errors import LauncherError
from etude.launch.storage.files import select_output
from etude.out import MEMBERSHIP, OutFiles
from etude.records import Continuation
from etude.run import sync
from etude.spec import Input
from etude.storage import DirectoryStorage, run_prefix
from etude.train.state import read_state
from etude.train.tracking import Stopped, track
import pytest
import torch

from manabot.backends.torch.checkpoint import load_checkpoint
from manabot.backends.torch.learner import Learner
from manabot.backends.torch.policy import ActorCritic
from manabot.backends.torch.scene_policy import ScenePolicy
from manabot.belief.deck_hypothesis import (
    DeckBeliefTraining,
    read_deck_hypothesizer_metadata,
)
from manabot.env.match import Match
from manabot.env.observation import ObservationSpace
from manabot.infra.config import ModelConfig, ObservationConfig, RewardConfig
from manabot.infra.identity import canonical_json, canonical_sha256, file_sha256
from manabot.infra.run_settings import RunSettings
from manabot.infra.source import source_commit, source_dirty
from manabot.policy.checkpoint import (
    PolicyCheckpoint,
    read_safetensor_metadata,
    read_safetensors,
    write_safetensors,
)
from manabot.recipes.builders import gray_ogre_self_play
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
from manabot.training.rollout.snapshot_vector import RecordedSnapshotVector
from manabot.training.rollout.snapshots import (
    CaptureDecision,
    EntrySignals,
    SnapshotBank,
    SnapshotConfig,
)
from manabot.training.state import policy_sources, run_record, training_setup
from manabot.training.state.policy_sources import learner_digest
from managym import WORLD_SETUP, Deck
from tests.fixtures.training_records import recording

SEED = 197


def record_settings(
    learning: Learning | DampedPolicyLearning | None = None,
) -> SelfPlay:
    return gray_ogre_self_play(horizon=2).model_copy(
        update={
            "learning": learning or DampedPolicyLearning(gradient="damped_policy"),
            "batch_closure": "exact-quota",
            "transitions": 4,
        }
    )


@pytest.mark.parametrize("implicit_clocks", [False, True])
def test_run_record_preserves_settings_and_records_effective_targets(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, implicit_clocks: bool
) -> None:
    settings = record_settings(
        DampedPolicyLearning(
            gradient="damped_policy", iteration_schedule=IterationSchedule(steps=800)
        )
    )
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
    assert config["collection_inference"] == {
        "backend": "torch",
        "device": "cpu",
        "precision": "float32",
        "compiled": False,
        "layout": {
            "bucketed_shapes": True,
            "attention": "used_columns",
            "facts": "padded",
        },
    }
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
    assert resolved["checkpoint_learner"] is True
    assert resolved["collection_rows"] is None
    assert resolved["learning"]["decision_schedule"] is None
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
    base = record_settings()
    settings = base.model_copy(
        update={
            "match": None,
            "deck_source": UniformDecks(
                decks=(Deck({"Mountain": 8, "Gray Ogre": 8}),),
                sampling="uniform-independent-v1",
            ),
            "model": base.model.model_copy(update={"world": WORLD_SETUP}),
        }
    )
    out = tmp_path / "out"
    track = tmp_path / "track"
    monkeypatch.setenv("ETUDE_OUT", str(out))
    open_run = partial(
        recording,
        experiment="test",
        run="policy",
        clocks=CLOCKS,
        directory=track,
        seed=SEED,
    )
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
            with open_run() as run:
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
                with open_run(resume=True) as run:
                    self_play(settings.model_copy(update=changed), run, updates=1)
            assert attempt_path.read_bytes() == attempt_bytes
            assert not config_path.exists()
            assert not (out / "policies").exists()
            assert not (out / "state/current.json").exists()

    with open_run(resume=True) as run:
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


@pytest.mark.parametrize("surviving_milestone", [None, "raw", "learner"])
def test_missing_pointer_refuses_restarting_trained_run(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    surviving_milestone: Literal["raw", "learner"] | None,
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
    evidence = selected.path
    if surviving_milestone is not None:
        selected.path.rename(tmp_path / selected.path.name)
        sibling = "learner" if surviving_milestone == "raw" else "raw"
        (out / policy_sources.policy_path(1, sibling)).unlink()
        evidence = out / policy_sources.policy_path(1, surviving_milestone)
    with pytest.raises(ValueError, match="requires .*current.json") as error:
        train(resume=True, updates=2)
    assert str(evidence) in str(error.value)
    assert attempt.read_bytes() == first
    assert not (attempt.parent / "1.json").exists()
    assert not policy.with_name("00000002-raw.safetensors").exists()
    assert not pointer.exists()

    if surviving_milestone is not None:
        (tmp_path / selected.path.name).rename(selected.path)
    pointer.write_bytes(pointer_bytes)
    assert train(resume=True, updates=2).name == "00000002-raw.safetensors"
    resumed = json.loads((attempt.parent / "1.json").read_bytes())
    assert resumed["restored_state_sha256"] == selected_digest
    assert attempt.read_bytes() == first


def test_child_retains_inherited_save_after_parent_recovery(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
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

    open_run = partial(
        recording,
        experiment="probe",
        clocks=CLOCKS,
        directory=track,
        seed=SEED,
        storages=(storage,),
    )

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
    with open_run(run=parent_address) as run:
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
    (parent_records / "config.json").unlink()
    with open_run(run=parent_address, resume=True) as run:
        self_play(settings, run, updates=1)
    parent_attempt = (parent_records / "attempts/1.json").read_bytes()
    assert (parent_records / "config.json").read_bytes() == initial
    assert "continuation" not in json.loads(initial)
    parent_retry = json.loads(parent_attempt)
    assert "continuation" not in parent_retry
    assert parent_retry["restored_state_sha256"] == canonical_sha256(original_save)
    assert not (parent_out / "inputs").exists()

    # Etude gives the child a copy of the parent's output, including its save.
    child_out = track / child_address / "out"
    copytree(parent_out, child_out)
    continuation = Continuation(parent=parent.source_key, clock="updates", value=1)
    root_refusal = Mock(side_effect=ValueError("collector root mismatch"))
    with monkeypatch.context() as patch:
        patch.setattr(collection, "reconstruct_roots", root_refusal)
        with pytest.raises(ValueError, match="collector root mismatch"):
            with open_run(run=child_address, continues=continuation) as run:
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
        with open_run(run=child_address, resume=True) as run:
            self_play(
                settings.model_copy(update={"match": changed_match}), run, updates=2
            )
    assert not (child_out / child_path).exists()
    assert not list((child_out / "inputs").glob("state-*"))
    assert (child_out / "state/current.json").read_bytes() == inherited_pointer
    changed = settings.model_copy(
        update={"run_settings": RunSettings(combat_probe_every=0)}
    )
    with open_run(run=child_address, resume=True) as run:
        self_play(changed, run, updates=2)
        address = run.address
        out = run.out
    assert address == child_address
    records = out / child_path
    config_bytes = (records / "config.json").read_bytes()
    config = json.loads(config_bytes)
    assert config["etude_run"] == address
    attempt_bytes = (records / "attempts/1.json").read_bytes()
    attempt = json.loads(attempt_bytes)
    assert attempt["etude_run"] == address
    assert attempt["settings"]["run_settings"]["combat_probe_every"] == 0
    assert attempt["restored_state_sha256"] == canonical_sha256(original_save)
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
    with open_run(run=parent_address, resume=True) as run:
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
        assert hashlib.sha256(storage.get(prefix + key + path)).hexdigest() == checksum
    with open_run(run=child_address, resume=True) as run:
        self_play(changed, run, updates=2)
    resumed = json.loads((records / "attempts/2.json").read_bytes())
    assert "continuation" not in resumed
    assert resumed["restored_state_sha256"] != digest
    assert list((out / "inputs").glob("state-*")) == [out / retained]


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
            loop.fresh_iteration(settings, seed=SEED, out=out)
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
    base = record_settings()
    policy = tmp_path / "start.safetensors"
    learner, _ = loop.create(base, seed=SEED)
    loop.write_policy(learner.agent, base, Counts(), policy, "raw", seed=SEED)
    settings = base.model_copy(update={"pretrained": policy})
    track_dir = tmp_path / "track"

    open_run = partial(
        recording, experiment="test", run="warm", clocks=CLOCKS, directory=track_dir
    )
    # Interrupt the first update after its initial milestone has been published.
    with monkeypatch.context() as patch:
        patch.setattr(loop, "step", Mock(side_effect=RuntimeError("interrupted")))
        with pytest.raises(RuntimeError, match="interrupted"):
            with open_run() as run:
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
            with open_run(resume=True) as run:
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
        with open_run(resume=True) as run:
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
        checkpoint: PolicyCheckpoint | None = None,
    ) -> tuple[Learner[ActorCritic | ScenePolicy], ActorCritic | ScenePolicy | None]:
        learner, ema = create(settings, seed=seed, checkpoint=checkpoint)
        assert isinstance(learner.agent, ActorCritic)
        torch.testing.assert_close(
            learner.agent.state_dict(), published, rtol=0, atol=0
        )
        return learner, ema

    with monkeypatch.context() as patch:
        patch.setattr(loop, "create", check_initial_weights)
        with open_run(resume=True) as run:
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
            with open_run(resume=True) as run:
                self_play(settings, run, updates=2)
        assert not (records / "attempts/1.json").exists()
    retained.write_bytes(admitted)
    policy.unlink()
    with open_run(resume=True) as run:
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
    base = record_settings(learning)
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
    assert inputs["decks"] == training_setup.explicit_fields(settings.match)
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
    settings = gray_ogre_self_play(horizon=2).model_copy(
        update={"learning": DampedPolicyLearning(gradient="damped_policy")}
    )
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
    loop.fresh_iteration(settings, seed=SEED, out=out)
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
    settings = record_settings()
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
        *,
        role: Literal["pretrained", "teacher"],
        source: Path | PolicyCheckpoint,
    ) -> ActorCritic:
        # Replace the caller's path after admission but before either load.
        new_file = staging / f"{role}-replacement"
        copyfile(replacement, new_file)
        new_file.replace(staging / ("start" if role == "pretrained" else "teacher"))
        assert isinstance(source, Path)
        loaded[role] = file_sha256(source)
        return load_policy(settings, space, role=role, source=source)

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
    assert policy_sources.stored_policy(teacher, "raw", len(content)) is None

    rmtree(producer_out.parent)
    assert not ema.exists() and not raw.exists()
    assert config["learner_digest"] == learner_digest(replay)
    fresh_out = tmp_path / "fresh"
    loop.fresh_iteration(replay, seed=SEED, out=fresh_out)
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
    result = loop.fresh_iteration(settings, seed=SEED, out=out)
    assert result.metrics["deck_belief/steps"] == 1
    checkpoint = read_deck_hypothesizer_metadata(out / "beliefs/00000001.safetensors")
    assert checkpoint.seen_games == result.metrics["deck_belief/games_ingested"] > 0
    assert checkpoint.fit_metrics["steps"] == 1.0


def test_active_training_configs_serialize_without_exclude_if() -> None:
    """Active model/training fields serialize explicitly; exclude_if stays on wire allowlist."""
    import ast

    from manabot.infra.config import ModelConfig, ObservationConfig
    from manabot.training.learning import DampedPolicyLearning, Kickstart, Learning
    from manabot.training.loops.self_play import SelfPlay

    active_configs = (
        ModelConfig,
        ObservationConfig,
        DampedPolicyLearning,
        Learning,
        Kickstart,
        SelfPlay,
    )
    violations: list[str] = []
    for cls in active_configs:
        for name, field in cls.model_fields.items():
            if cls is SelfPlay and name == "world":
                continue
            if field.exclude_if is not None:
                violations.append(f"{cls.__name__}.{name}")
    assert violations == [], f"Active training fields must not use exclude_if: {violations}"

    allowed_exclude_if = {
        "AuthoredMatchup",
        "BaselineReport",
        "Counts",
        "Deal",
        "DecisionInput",
        "DeckMatchup",
        "EvaluationKey",
        "EvaluationResult",
        "GameAttempt",
        "GameErrorPolicy",
        "GameErrorState",
        "GameInputs",
        "LocalSearchConfig",  # Historical receipt and registration fields.
        "MatchConfig",
        "MatchRow",
        "MonitorProtocol",
        "MonitorResult",
        "OpponentDeckHypothesizerMetadata",
        "PlayerRegistration",
        "RunSettings",
        "SelfPlay",
        "SelfPlayRecipe",
        "SnapshotRecipe",
        "StreamRootState",
        "TrainingCoordinates",
        "UniformDecks",
    }
    unexpected: list[str] = []
    repo_root = Path(__file__).resolve().parents[2]
    for path in sorted((repo_root / "manabot").rglob("*.py")):
        tree = ast.parse(path.read_text(), str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.ClassDef):
                for sub in ast.walk(node):
                    if isinstance(sub, ast.keyword) and sub.arg == "exclude_if":
                        if node.name not in allowed_exclude_if:
                            unexpected.append(
                                f"{path.relative_to(repo_root)}:{node.lineno}: {node.name}"
                            )
                        break
    assert unexpected == [], f"Unexpected exclude_if outside wire/identity allowlist: {unexpected}"
