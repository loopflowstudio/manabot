"""Independent stateful adapters exercise the shared Play/Watch authority."""

from collections.abc import Iterator, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path

from fastapi import HTTPException
from fastapi.testclient import TestClient
import pytest

import managym
from managym.academy import server
from managym.academy.analysis import offer_estimates
from managym.academy.opponent import opponent_catalog, set_policy_registry
from managym.academy.watch import WatchRequest, create_watch, step_watch
from managym.policy import (
    JSONValue,
    PolicyDecision,
    PolicyDescriptor,
    PolicyRegistry,
    PolicySpec,
    PolicyView,
)
from managym.search import SearchConfig
from tests.academy.recordings import choice_at, recording_index
from tests.academy.socket_messages import play_frame, settled_message


@dataclass
class IndependentSession:
    seat: int
    seen: list[PolicyView] = field(default_factory=list)
    closed: bool = False
    stale: bool = False

    def observe(self, view: PolicyView) -> None:
        assert int(view.observation.agent.player_index) == self.seat
        self.seen.append(view)

    def choose(self, view: PolicyView) -> PolicyDecision:
        # No Env, hidden world or other seat's private hand is supplied.
        assert not hasattr(view, "env")
        return PolicyDecision(view.choices[0], "stale" if self.stale else view.binding)

    def close(self) -> None:
        self.closed = True


@dataclass
class IndependentFactory:
    name: str = "Independent"
    runner: str = "test-source-1"
    sessions: list[IndependentSession] = field(default_factory=list)

    def describe(self) -> PolicyDescriptor:
        return PolicyDescriptor(self.name, self.name, self.runner, recurrent=True)

    def admit(self, setup: Sequence[managym.PlayerConfig]) -> None:
        assert len(setup) == 2

    def load(self, *, seat: int, seed: int) -> IndependentSession:
        del seed
        session = IndependentSession(seat)
        self.sessions.append(session)
        return session


@pytest.fixture
def registry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> Iterator[PolicyRegistry]:
    monkeypatch.setattr(server.trace_store, "TRACES_DIR", tmp_path)
    registry = PolicyRegistry(providers={})
    set_policy_registry(registry)
    yield registry
    for key in list(server.LIVE_GAMES):
        server.end_game(key, "test")
    set_policy_registry(None)


def test_independent_policies_watch_both_seats_and_cleanup(
    registry: PolicyRegistry,
) -> None:
    first, second = IndependentFactory(), IndependentFactory("Other")
    keys = [registry.register(factory) for factory in (first, second)]
    assert len(opponent_catalog()["opponents"]) == 2
    created = create_watch(
        WatchRequest(players=[f"policy:{key}" for key in keys], seed=42)
    )
    for revision in range(8):
        step_watch(created["id"], revision)
        row = choice_at(created["id"], revision)
        assert row["outputs"]["probabilities"] == []
        assert row["outputs"]["value"] is None
        assert row["observation"]["opponent"]["hand"] == []
    assert first.sessions[0] is not second.sessions[0]
    assert all(factory.sessions[0].seen for factory in (first, second))
    game = server.LIVE_GAMES[created["id"]].game
    before = game.revision
    first.sessions[0].stale = second.sessions[0].stale = True
    with pytest.raises(HTTPException) as refused:
        step_watch(created["id"], before)
    assert refused.value.status_code == 422
    assert refused.value.detail["code"] == "policy_failed"
    assert (
        refused.value.detail["message"] == "Policy returned a stale decision binding."
    )
    assert game.revision == before
    calls = sum(
        len(session.seen) for factory in (first, second) for session in factory.sessions
    )
    with pytest.raises(HTTPException) as implicit:
        step_watch(created["id"], before)
    assert implicit.value.detail["code"] == "explicit_retry_required"
    assert (
        sum(
            len(session.seen)
            for factory in (first, second)
            for session in factory.sessions
        )
        == calls
    )
    first.sessions[0].stale = second.sessions[0].stale = False
    assert step_watch(created["id"], before, retry=True)["revision"] == before + 1
    server.end_game(created["id"], "test")
    assert all(factory.sessions[0].closed for factory in (first, second))
    # Replay needs neither registry nor a reconstructed policy.
    set_policy_registry(PolicyRegistry(providers={}))
    positions = recording_index(created["id"])["positions"]
    assert sum(position["kind"] == "choice" for position in positions) == 9


@pytest.mark.parametrize("card_frames", [False, True])
def test_scene_checkpoint_watch_scores_the_complete_native_offer_set(
    registry: PolicyRegistry,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    card_frames: bool,
) -> None:
    from manabot.backends import inference
    from manabot.backends.torch.checkpoint import BACKEND
    from manabot.backends.torch.scene_policy import ScenePolicy
    from manabot.env.decision_settings import DecisionSettings
    from manabot.scene.rows import SceneSpace
    from manabot.sim.policy_provider import BaselineFactory

    device = "mlx" if inference.mlx_available() else "cpu"
    monkeypatch.setenv("MANABOT_EVAL_DEVICE", device)
    path = tmp_path / "scene.safetensors"
    space = SceneSpace(
        DecisionSettings(max_actions=1, action_overflow="first-legal"), card_frames
    )
    BACKEND.save_policy(
        ScenePolicy(
            160 if card_frames else 16, 2, depth=1, space=space, card_frames=card_frames
        ),
        space,
        path,
        player_configs=None,
    )
    factory = BaselineFactory(
        PolicySpec("manabot", artifact=str(path), config={"deterministic": True})
    )
    key = registry.register(factory)
    descriptor = registry.descriptor(key)
    assert descriptor.incompatibility is None
    assert descriptor.supports_search
    assert descriptor.search_reason is None
    precision = "bf16" if device == "mlx" and card_frames else "float32"
    assert descriptor.runner.endswith(f":{device}:{precision}")
    created = create_watch(WatchRequest(players=[f"policy:{key}", "random"], seed=609))
    for revision in range(12):
        step_watch(created["id"], revision)
        row = choice_at(created["id"], revision)
        probabilities = row["outputs"]["probabilities"]
        if row["decision"]["viewer"] == 0 and len(probabilities) > 1:
            assert sum(probabilities) == pytest.approx(1)
            assert min(probabilities) > 0
            assert probabilities[row["outputs"]["action"]] == max(probabilities)
            assert row["outputs"]["value"] is not None
            assert not row["observation"]["opponent"]["hand"]
            break
    else:
        pytest.fail("Scene never scored a decision with multiple native offers")


@pytest.mark.parametrize("card_frames", [False, True])
def test_scene_checkpoint_searches_and_analyses_past_its_training_offer_limit(
    registry: PolicyRegistry,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    card_frames: bool,
) -> None:
    from manabot.backends import inference
    from manabot.backends.torch.checkpoint import BACKEND
    from manabot.backends.torch.scene_policy import ScenePolicy
    from manabot.env.decision_settings import DecisionSettings
    from manabot.scene.rows import SceneSpace
    from manabot.sim.policy_provider import BaselineFactory

    device = "mlx" if inference.mlx_available() else "cpu"
    monkeypatch.setenv("MANABOT_EVAL_DEVICE", device)
    path = tmp_path / "scene.safetensors"
    # One trained slot and strict overflow: any capped read would raise.
    space = SceneSpace(DecisionSettings(max_actions=1), card_frames)
    BACKEND.save_policy(
        ScenePolicy(
            160 if card_frames else 16, 2, depth=1, space=space, card_frames=card_frames
        ),
        space,
        path,
        player_configs=None,
    )
    factory = BaselineFactory(PolicySpec("manabot", artifact=str(path)))
    key = registry.register(factory)
    assert factory.load(seat=0, seed=0).runner_identity == factory.describe().runner
    spec = SearchConfig(rollouts=64, worlds=None, depth=2, prior_floor=0)
    created = create_watch(
        WatchRequest(
            players=[f"policy:{key}", f"policy:{key}"], mirror=[spec, spec], seed=609
        )
    )
    for revision in range(12):
        step_watch(created["id"], revision)
        row = choice_at(created["id"], revision)
        probabilities = row["outputs"]["probabilities"]
        assert len(probabilities) == len(row["decision"]["frame"]["offers"])
        if len(probabilities) > 1:
            assert sum(probabilities) == pytest.approx(1)
            assert row["outputs"]["mirror"]["rollouts"] >= 64
            break
    else:
        pytest.fail("Scene never searched a decision with multiple native offers")

    decks = [
        managym.authored_deck_setup("ur-lessons-vs-gw-allies", name)
        for name in ("ur_lessons", "gw_allies")
    ]
    env = managym.Env(seed=609, skip_trivial=True)
    env.reset(decks)
    while env.action_count() < 2:
        env.step(0)
    seat = env.current_agent_index()
    assert seat is not None
    runner = registry.load(key, decks, seat=seat, seed=0)
    try:
        estimates = offer_estimates(
            env, env.action_count(), seat, runner, "signed_outcome", seed=1
        )
    finally:
        runner.close()
    assert all(value is not None and 0 <= value <= 1 for value in estimates)


def test_policy_identity_rejects_runner_change(registry: PolicyRegistry) -> None:
    factory = IndependentFactory()
    key = registry.register(factory)
    config = server._parse_game_config({"villain_type": "random"})
    factory.runner = "changed-source"
    with pytest.raises(ValueError, match="changed"):
        registry.load(key, config.to_rust(), seat=1, seed=2)
    assert not factory.sessions


def test_failed_opponent_policy_preserves_commitment_until_explicit_retry(
    registry: PolicyRegistry,
) -> None:
    @dataclass
    class StaleFactory(IndependentFactory):
        def load(self, *, seat: int, seed: int) -> IndependentSession:
            session = super().load(seat=seat, seed=seed)
            session.stale = True
            return session

    factory = StaleFactory()
    key = registry.register(factory)
    config = {
        "villain_type": "policy",
        "opponent_sha256": key,
        "seed": 3,
        "auto_pass": False,
    }
    with TestClient(server.app) as client:
        with client.websocket_connect("/ws/play") as websocket:
            websocket.send_json({"type": "new_game", "config": config})
            payload = settled_message(websocket)
            for attempt in range(20):
                if payload.get("mirror_retry"):
                    break
                frame = play_frame(payload)
                command = {
                    "command_id": f"human.{attempt}",
                    "match_id": frame["match_id"],
                    "expected_revision": frame["revision"],
                    "prompt_id": frame["prompt"]["id"],
                    "offer_id": frame["offers"][-1]["id"],
                    "answers": [],
                }
                websocket.send_json({"type": "command", "command": command})
                payload = settled_message(websocket)
            else:
                pytest.fail("Never reached the failing bot")
            assert payload["type"] == "command_outcome"
            assert payload["status"] == "accepted"
            receipt = payload["update"]["receipt"]
            assert receipt["command_id"] == command["command_id"]
            assert receipt["resulting_revision"] == command["expected_revision"] + 1
            pending = payload["mirror_retry"]
            assert pending["message"] == "Policy returned a stale decision binding."
            game = next(
                record.game
                for record in server.LIVE_GAMES.values()
                if record.game.match_id == command["match_id"]
            )
            assert game.env is not None and game.trace is not None
            digest = game.env.state_digest()
            events = len(game.trace.events)
            websocket.send_json({"type": "command", "command": command})
            duplicate = settled_message(websocket)
            assert duplicate["status"] == "duplicate"
            assert duplicate["receipt"] == receipt
            assert duplicate["recovery"]["frame"]["prompt"] is None
            assert game.env.state_digest() == digest
            assert len(game.trace.events) == events
            # Resume and settings do not call choose or clear the failure.
            calls = len(factory.sessions[0].seen)
            websocket.send_json({"type": "set_stops", "auto_pass": False})
            recovered = settled_message(websocket)
            assert recovered["mirror_retry"]["code"] == "policy_failed"
            assert game.env.state_digest() == digest
            assert len(factory.sessions[0].seen) == calls
            factory.sessions[0].stale = False
            websocket.send_json(
                {
                    "type": "retry_mirror",
                    "match_id": game.match_id,
                    "expected_revision": game.revision,
                }
            )
            retried = settled_message(websocket)
            assert retried["mirror_retry"] is None
            assert len(game.trace.events) > events
            assert game.accepted_commands[command["command_id"]] == receipt
            assert len(factory.sessions) == 1


def test_class_entry_point_is_refused_with_its_fix() -> None:
    class Provider:
        def policy(self, spec: PolicySpec) -> IndependentFactory:
            return IndependentFactory()

    registry = PolicyRegistry(providers={"mine": Provider})  # type: ignore[dict-item]
    with pytest.raises(
        ValueError, match="names a class; point it at a provider instance"
    ):
        registry.register(PolicySpec("mine"))
    registry.discover()
    assert registry.discovery_errors[0].startswith("mine: its managym.bots entry point")


def test_bad_probabilities_and_bindings_leave_game_pending(
    registry: PolicyRegistry,
) -> None:
    factory = IndependentFactory()
    key = registry.register(factory)
    config = server._parse_game_config({"villain_type": "random"})
    env = managym.Env(seed=42)
    obs, _ = env.reset(config.to_rust())
    runner = registry.load(
        key, config.to_rust(), seat=int(obs.agent.player_index), seed=0
    )
    original = runner.session.choose
    runner.session.choose = lambda view: replace(original(view), probabilities=(1.0,))
    before = env.state_digest()
    with pytest.raises(ValueError, match="complete legal set"):
        runner(env, obs)
    assert env.state_digest() == before
    runner.close()


def test_independent_adapter_without_training_installation(tmp_path: Path) -> None:
    import subprocess
    import sys

    probe = """
import importlib.abc
import sys
class Refuse(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] in {'manabot', 'torch', 'etude', 'gymnasium'}:
            raise ImportError(fullname)
sys.meta_path.insert(0, Refuse())
from pathlib import Path
from tests.academy.test_policy_runtime import IndependentFactory
from managym.policy import PolicyRegistry
from managym.academy.opponent import set_policy_registry
from managym.academy import server
from managym.academy.analysis import offer_estimates
from managym.academy.watch import create_watch, WatchRequest, step_watch
registry = PolicyRegistry(providers={})
key = registry.register(IndependentFactory())
set_policy_registry(registry)
server.trace_store.TRACES_DIR = Path(sys.argv[1])
watch = create_watch(WatchRequest(players=[f'policy:{key}', f'policy:{key}']))
for revision in range(6):
    step_watch(watch['id'], revision)
server.end_game(watch['id'], 'test')
assert 'manabot' not in sys.modules and 'torch' not in sys.modules
"""
    subprocess.run([sys.executable, "-c", probe, str(tmp_path)], check=True, timeout=30)


def test_factory_cannot_share_a_mutable_session_between_games(
    registry: PolicyRegistry,
) -> None:
    class ReusingFactory(IndependentFactory):
        def load(self, *, seat: int, seed: int) -> IndependentSession:
            return (
                self.sessions[0]
                if self.sessions
                else super().load(seat=seat, seed=seed)
            )

    factory = ReusingFactory()
    key = registry.register(factory)
    setup = server._parse_game_config({"villain_type": "random"}).to_rust()
    first = registry.load(key, setup, seat=0, seed=0)
    try:
        with pytest.raises(ValueError, match="reused a live mutable session"):
            registry.load(key, setup, seat=1, seed=1)
        assert not factory.sessions[0].closed
    finally:
        first.close()


def test_watch_load_failure_closes_previously_loaded_seats(
    registry: PolicyRegistry,
) -> None:
    class FailingFactory(IndependentFactory):
        def load(self, *, seat: int, seed: int) -> IndependentSession:
            raise RuntimeError("model allocation failed")

    first = IndependentFactory()
    keys = [registry.register(first), registry.register(FailingFactory("Failed"))]
    with pytest.raises(RuntimeError, match="model allocation failed"):
        create_watch(WatchRequest(players=[f"policy:{key}" for key in keys]))
    assert len(first.sessions) == 1
    assert first.sessions[0].closed


def test_completed_independent_game_replays_without_a_provider(
    registry: PolicyRegistry,
) -> None:
    import random

    class RandomSession(IndependentSession):
        def __init__(self, seat: int, seed: int) -> None:
            super().__init__(seat)
            self.rng = random.Random(seed)

        def choose(self, view: PolicyView) -> PolicyDecision:
            return PolicyDecision(self.rng.choice(view.choices), view.binding)

    class RandomFactory(IndependentFactory):
        def load(self, *, seat: int, seed: int) -> IndependentSession:
            session = RandomSession(seat, seed)
            self.sessions.append(session)
            return session

    factory = RandomFactory()
    key = registry.register(factory)
    created = create_watch(
        WatchRequest(players=[f"policy:{key}", f"policy:{key}"], seed=42)
    )
    for revision in range(2000):
        if step_watch(created["id"], revision)["finished"]:
            break
    else:
        pytest.fail("Independent game did not finish in its decision budget.")
    assert all(session.closed for session in factory.sessions)
    server.end_game(created["id"], "test")
    set_policy_registry(PolicyRegistry(providers={}))
    retained = choice_at(created["id"], 0)
    index = recording_index(created["id"])
    assert index["status"] == "completed"
    assert retained["outputs"]["probabilities"] == []
    assert index["players"][0]["inference"]["runtime"]["id"] == key


def test_provider_presentation_alias_and_additive_discovery(
    registry: PolicyRegistry,
) -> None:
    from managym.policy import JSONValue, PolicyDetail, PolicySource, PolicySpec

    class Factory(IndependentFactory):
        def describe(self) -> PolicyDescriptor:
            return replace(
                super().describe(),
                group="Language agents",
                details=(PolicyDetail("Context", "8192 tokens"),),
                alias=self.name,
            )

    class Provider:
        ambient_seen: bool = False

        def policy(self, spec: PolicySpec) -> Factory:
            return Factory(str(spec.artifact))

        def discover(self, config: dict[str, JSONValue] | None) -> list[Factory]:
            if config is None:
                if self.ambient_seen:
                    raise ValueError("Ambient discovery repeated")
                self.ambient_seen = True
            return [Factory("Ambient" if config is None else str(config["name"]))]

    registry.providers = {"example": Provider()}
    registry.discover([PolicySource("example", {"name": "Explicit"})])
    assert {d.name for d in registry.descriptors()} == {"Ambient", "Explicit"}
    assert registry.descriptor("Ambient").alias == "Ambient"
    entry = opponent_catalog()["opponents"][0]
    assert entry["group"] == "Language agents"
    assert entry["details"] == [{"label": "Context", "value": "8192 tokens"}]
    assert "updates" not in entry and "model" not in entry
    # A later explicit discovery does not reread the provider's environment.
    registry.discover([PolicySource("example", {"name": "Another"})])
    assert registry.discovery_errors == []
    assert {d.name for d in registry.descriptors()} == {
        "Ambient",
        "Explicit",
        "Another",
    }


def test_presentation_does_not_change_execution_identity() -> None:
    from managym.policy import PolicyDetail

    original = IndependentFactory().describe()
    assert (
        replace(
            original,
            group="Other",
            alias="stable",
            details=(PolicyDetail("Note", "value"),),
        ).id
        == original.id
    )


def test_ambient_alias_collision_keeps_later_policies() -> None:
    class AliasedFactory(IndependentFactory):
        def describe(self) -> PolicyDescriptor:
            return replace(super().describe(), alias="shared")

    class Provider:
        def policy(self, spec: PolicySpec) -> IndependentFactory:
            raise NotImplementedError

        def discover(
            self, config: dict[str, JSONValue] | None
        ) -> list[IndependentFactory]:
            return [AliasedFactory("Collision"), IndependentFactory("Later")]

    registry = PolicyRegistry(providers={"example": Provider()})
    original = AliasedFactory("Original")
    original_id = registry.register(original)
    registry.discover()
    assert registry.descriptor("shared").id == original_id
    assert {d.name for d in registry.descriptors()} == {"Original", "Later"}
    assert registry.discovery_errors == [
        "example: Policy alias 'shared' is already registered."
    ]
    with pytest.raises(ValueError, match="already registered"):
        registry.register(AliasedFactory("Explicit"))
    assert {d.name for d in registry.descriptors()} == {"Original", "Later"}


def test_historical_extension_selection_has_no_named_provider_preference(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from types import SimpleNamespace

    from managym.academy import extensions
    from managym.bots import VerifiedArena

    class Extension:
        name = "Independent replay tools"

        def verify_arena(self, record: dict[str, object]) -> VerifiedArena:
            raise NotImplementedError

    independent = Extension()
    monkeypatch.setattr(
        extensions,
        "entry_points",
        lambda **kwargs: [
            SimpleNamespace(name="manabot", load=lambda: object()),
            SimpleNamespace(name="a-independent", load=lambda: independent),
        ],
    )
    extensions.bot_extension.cache_clear()
    try:
        assert extensions.bot_extension() is independent
    finally:
        extensions.bot_extension.cache_clear()


def test_refused_launch_retains_setup_and_exact_policy(
    registry: PolicyRegistry,
) -> None:
    factory = IndependentFactory()
    key = registry.register(factory, name="chosen-config")
    launch = "test-refused-policy"
    config = {
        "villain_type": "policy",
        "opponent_sha256": key,
        "hero_deck": "gw_allies",
        "villain_deck": "ur_lessons",
        "decklists": "closed",
        "seed": 7,
    }
    server.LAUNCHES[launch] = server.Launch("play", config)
    factory.runner = "changed"
    try:
        with TestClient(server.app) as client:
            with client.websocket_connect("/ws/play") as ws:
                ws.send_json({"type": "new_game", "config": {"launch": launch}})
                refused = settled_message(ws)
        assert refused["type"] == "error"
        assert "restart Academy and explicitly reselect" in refused["message"]
        assert refused["launch_setup"] == {
            k: v for k, v in config.items() if k != "seed"
        }
        assert not factory.sessions
    finally:
        del server.LAUNCHES[launch]


def test_registered_aliases_distinguish_catalog_and_watch_identities(
    registry: PolicyRegistry,
) -> None:
    class ConfiguredFactory(IndependentFactory):
        def describe(self) -> PolicyDescriptor:
            return replace(
                super().describe(),
                runner="same-runner",
                artifacts={"actor": "same-weights"},
                config={"mode": self.runner},
            )

    first, second = ConfiguredFactory(), ConfiguredFactory(runner="other-config")
    keys = [
        registry.register(first, name="uniform"),
        registry.register(second, name="action-only"),
    ]
    assert {entry["name"] for entry in opponent_catalog()["opponents"]} == {
        "Independent · uniform",
        "Independent · action-only",
    }
    created = create_watch(
        WatchRequest(players=[f"policy:{key}" for key in keys], seed=42)
    )
    step_watch(created["id"], 0)
    assert {p["name"] for p in recording_index(created["id"])["players"]} == {
        "Independent · uniform",
        "Independent · action-only",
    }


def test_receipt_and_cached_resume_are_published_before_bot_finishes(
    registry: PolicyRegistry,
) -> None:
    from threading import Event

    entered, release = Event(), Event()

    class WaitingSession(IndependentSession):
        def choose(self, view: PolicyView) -> PolicyDecision:
            entered.set()
            if not release.wait(10):
                raise RuntimeError("Test did not release the controlled bot")
            raise ValueError("Controlled bot failure")

    class WaitingFactory(IndependentFactory):
        def load(self, *, seat: int, seed: int) -> IndependentSession:
            session = WaitingSession(seat)
            self.sessions.append(session)
            return session

    key = registry.register(WaitingFactory())
    try:
        with TestClient(server.app) as client:
            with client.websocket_connect("/ws/play") as socket:
                socket.send_json(
                    {
                        "type": "new_game",
                        "config": {
                            "villain_type": "policy",
                            "opponent_sha256": key,
                            "seed": 3,
                            "auto_pass": False,
                        },
                    }
                )
                payload = settled_message(socket)
                credentials = {"game": payload["game"]}
                receipt = None
                for attempt in range(20):
                    frame = play_frame(payload)
                    command = {
                        "command_id": f"controlled.{attempt}",
                        "match_id": frame["match_id"],
                        "expected_revision": frame["revision"],
                        "prompt_id": frame["prompt"]["id"],
                        "offer_id": frame["offers"][-1]["id"],
                        "answers": [],
                    }
                    socket.send_json({"type": "command", "command": command})
                    # Read the early acknowledgement itself, never a settled helper.
                    while True:
                        early = socket.receive_json()
                        if early["type"] == "command_outcome":
                            break
                    receipt = early["update"]["receipt"]
                    assert receipt["command_id"] == command["command_id"]
                    assert early["work"]["state"] == "running"
                    # Either a choose-stage follows, or this Command settles
                    # without reaching the opponent yet.
                    after = socket.receive_json()
                    if (
                        after["type"] == "work_status"
                        and after["work"]["kind"] == "choose"
                    ):
                        assert entered.wait(5)
                        with client.websocket_connect("/ws/play") as resumed:
                            resumed.send_json({"type": "resume", **credentials})
                            cached = resumed.receive_json()
                            assert cached["work"]["kind"] == "choose"
                            assert cached["work"]["state"] == "running"
                            assert receipt in cached["recovery"]["accepted_commands"]
                            assert (
                                cached["recovery"]["frame"]["revision"]
                                == receipt["resulting_revision"]
                            )
                            release.set()
                            final = settled_message(resumed)
                            assert (
                                final["mirror_retry"]["message"]
                                == "Controlled bot failure"
                            )
                            assert final["update"]["receipt"] == receipt
                        break
                    assert after["type"] == "command_outcome"
                    payload = after
                else:
                    pytest.fail("Never reached the controlled bot")
    finally:
        release.set()


@pytest.mark.parametrize("loading_seat", [0, 1])
def test_watch_setup_reconciles_one_load_through_lost_reply(
    registry: PolicyRegistry, loading_seat: int
) -> None:
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event
    from uuid import uuid4

    from managym.academy.watch import setup_attempt, start_setup

    entered, release = Event(), Event()

    class BarrierFactory(IndependentFactory):
        def load(self, *, seat: int, seed: int) -> IndependentSession:
            if seat == loading_seat:
                entered.set()
                assert release.wait(10)
            return super().load(seat=seat, seed=seed)

    factory = BarrierFactory()
    key = registry.register(factory)
    request = WatchRequest(players=[f"policy:{key}"] * 2, seed=42)
    handle = uuid4().hex
    with ThreadPoolExecutor(max_workers=1) as executor:
        future = executor.submit(start_setup, handle, request)
        try:
            assert entered.wait(10)
            snapshot = setup_attempt(handle).payload()
            assert snapshot["created"] is None
            assert snapshot["work"]["scope"] == "setup"
            assert snapshot["work"]["setup_id"] == handle
            assert snapshot["work"]["loading_seat"] == loading_seat
            assert snapshot["work"]["chooser"] is None
            assert snapshot["work"]["match_id"] is None
            # An unresolved POST and reads reconcile without loading again.
            assert start_setup(handle, request) == snapshot
            with pytest.raises(HTTPException) as changed:
                start_setup(handle, request.model_copy(update={"seed": 43}))
            assert changed.value.status_code == 409
        finally:
            release.set()
        created = future.result(timeout=10)["created"]
    assert setup_attempt(handle).payload()["created"] == created
    assert start_setup(handle, request)["created"] == created
    assert len(factory.sessions) == 2
    client = TestClient(server.app)
    recovered = client.get(f"/api/watch/setups/{handle}").json()
    assert recovered["created"] == created
    assert recovered["work"]["state"] == "complete"
    assert recovered["work"]["scope"] == "setup"


def test_watch_setup_failure_closes_candidates_and_never_retries_a_read(
    registry: PolicyRegistry,
) -> None:
    from uuid import uuid4

    from managym.academy.watch import setup_attempt, start_setup

    class FailingFactory(IndependentFactory):
        def load(self, *, seat: int, seed: int) -> IndependentSession:
            if seat == 1:
                raise OSError("private/local/path")
            return super().load(seat=seat, seed=seed)

    factory = FailingFactory()
    key = registry.register(factory)
    request = WatchRequest(players=[f"policy:{key}"] * 2, seed=42)
    handle = uuid4().hex
    result = start_setup(handle, request)
    assert result["created"] is None
    assert result["work"]["state"] == "failed"
    assert "Seat 2 bot loading failed" in result["error"]
    assert "private/local/path" not in result["error"]
    assert "Start again explicitly" in result["error"]
    assert factory.sessions[0].closed
    assert start_setup(handle, request) == result
    assert setup_attempt(handle).payload() == result
    assert len(factory.sessions) == 1
    assert not server.LIVE_GAMES
    client = TestClient(server.app)
    assert client.get(f"/api/watch/setups/{uuid4().hex}").status_code == 404


def test_register_rejects_distinct_factories_with_same_policy_id(
    registry: PolicyRegistry,
) -> None:
    @dataclass
    class SameProviderFactory(IndependentFactory):
        def describe(self) -> PolicyDescriptor:
            return PolicyDescriptor(self.name, "jace", self.runner)

    first = SameProviderFactory("Baseline")
    second = SameProviderFactory("Candidate")
    first_key = registry.register(first, name="baseline")
    # Re-registering the exact same factory with an alias still works.
    assert registry.register(first, name="baseline-alias") == first_key
    with pytest.raises(ValueError, match="shares Policy ID"):
        registry.register(second, name="candidate")
    assert "candidate" not in registry.aliases
    assert registry.descriptor("baseline").name == "Baseline"


def test_observe_policies_delivers_recent_events_to_waiting_seat(
    registry: PolicyRegistry,
) -> None:
    first, second = IndependentFactory("Seat1"), IndependentFactory("Seat2")
    keys = [registry.register(first), registry.register(second)]
    created = create_watch(
        WatchRequest(players=[f"policy:{key}" for key in keys], seed=7)
    )
    for revision in range(12):
        step_watch(created["id"], revision)
    # Exclude setup so a missing Command event batch cannot pass on the
    # strength of the opening hands alone.
    waiting_with_events = [
        view
        for factory in (first, second)
        for view in factory.sessions[0].seen[1:]
        if not view.choices and view.observation.recent_events
    ]
    opponent_draws = []
    for view in waiting_with_events:
        assert all(
            int(card.zone) != int(managym.enums.ZoneEnum.HAND)
            for card in view.observation.opponent_cards
        )
        opponent_draws.extend(
            event
            for event in view.observation.recent_events
            if event.event_type == managym.EventTypeEnum.CARD_MOVED
            and event.from_zone == managym.ZoneEnum.LIBRARY
            and event.to_zone == managym.ZoneEnum.HAND
            and event.controller_id != view.observation.agent.player_index
        )
    assert opponent_draws
    assert all(
        (event.source_kind, event.source_id, event.source_incarnation)
        == (managym.EventEntityKindEnum.NONE, -1, -1)
        for event in opponent_draws
    )


def test_policy_event_projection_keeps_waiting_seat_mulligan_slots() -> None:
    from managym._managym import _observation_for_player_with_events

    config = server._parse_game_config({"villain_type": "random", "seed": 42})
    players = config.to_rust()
    env = managym.Env(seed=config.seed)
    env.reset(players)

    def hand_moves(
        obs: managym.Observation, controller: int
    ) -> list[managym.EventData]:
        return [
            event
            for event in obs.recent_events
            if event.event_type == managym.EventTypeEnum.CARD_MOVED
            and event.controller_id == controller
            and event.from_zone == managym.ZoneEnum.LIBRARY
            and event.to_zone == managym.ZoneEnum.HAND
        ]

    env.step(1)
    acting, *_ = env.step(1)
    waiting = 1 - int(acting.agent.player_index)
    projected = _observation_for_player_with_events(env, waiting)
    own = hand_moves(projected, waiting)
    opponent = hand_moves(projected, 1 - waiting)
    assert len(own) == len(opponent) == 7
    assert all(event.source_kind == managym.EventEntityKindEnum.CARD for event in own)
    assert all(event.source_id >= 0 for event in own)
    assert all(
        (event.source_kind, event.source_id, event.source_incarnation)
        == (managym.EventEntityKindEnum.NONE, -1, -1)
        for event in opponent
    )
    assert not env.observation_for_player(waiting).recent_events

    # The opening deal is quiet. Reset must not surface the prior game's redraws.
    env.reset(players)
    assert not _observation_for_player_with_events(env, waiting).recent_events


def test_policy_load_observe_and_watch_failures_log_tracebacks(
    registry: PolicyRegistry, caplog: pytest.LogCaptureFixture
) -> None:
    import logging
    from uuid import uuid4

    from managym.academy.watch import start_setup

    class LoadErrorFactory(IndependentFactory):
        def load(self, *, seat: int, seed: int) -> IndependentSession:
            raise RuntimeError("cuda oom loading weights")

    class ObserveErrorSession(IndependentSession):
        def observe(self, view: PolicyView) -> None:
            raise KeyError("missing_program_token")

    class ObserveErrorFactory(IndependentFactory):
        def load(self, *, seat: int, seed: int) -> IndependentSession:
            session = ObserveErrorSession(seat)
            self.sessions.append(session)
            return session

    load_key = registry.register(LoadErrorFactory("LoadErr"))
    obs_factory = ObserveErrorFactory("ObsErr")
    obs_key = registry.register(obs_factory)

    with caplog.at_level(logging.ERROR):
        game = server.GameSession()
        with pytest.raises(ValueError, match=r"RuntimeError.*see the server log"):
            game.new_game(
                {"villain_type": "policy", "opponent_sha256": load_key, "seed": 1}
            )
        assert "cuda oom loading weights" in caplog.text
        caplog.clear()

        with pytest.raises(
            ValueError, match=r"Bot observation failed \(KeyError\); see the server log"
        ):
            game.new_game(
                {"villain_type": "policy", "opponent_sha256": obs_key, "seed": 1}
            )
        assert "missing_program_token" in caplog.text
        assert obs_factory.sessions[0].closed
        caplog.clear()

        result = start_setup(
            uuid4().hex,
            WatchRequest(players=[f"policy:{load_key}", "random"], seed=1),
        )
        assert result["error"] is not None
        assert "cuda oom loading weights" not in result["error"]
        assert "cuda oom loading weights" in caplog.text
