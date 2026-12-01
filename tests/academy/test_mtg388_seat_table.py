"""Tests for MTG-388: Policy rename, callable/file policies, top-level CLI, MTG-399 fit, and partial kept-deck imports."""

from __future__ import annotations

import json
from pathlib import Path

from fastapi.testclient import TestClient
import pytest

import managym
from managym.academy import cli, launch, server
from managym.academy.opponent import policy_registry, set_policy_registry
from managym.policy import (
    Policy,
    PolicyDescriptor,
    PolicyRegistry,
    as_policy,
    is_python_policy_ref,
    load_python_policy,
)
from managym.settings_fit import (
    compare_settings,
    distributions_from_counts,
)


def test_policy_factory_alias_removed_in_0_3_0() -> None:
    import managym.policy as policy_mod

    assert not hasattr(policy_mod, "PolicyFactory")


def test_callable_policy_and_file_loader_play_legal_moves(tmp_path: Path) -> None:
    bot_file = tmp_path / "my_bot.py"
    bot_file.write_text(
        "def choose(obs):\n"
        "    return 0\n"
        "\n"
        "def prob_choose(obs):\n"
        "    n = len(obs.action_space.actions)\n"
        "    return [1.0 / n] * n\n",
        encoding="utf-8",
    )
    assert is_python_policy_ref(f"{bot_file}:choose")
    assert is_python_policy_ref(str(bot_file))

    first_policy = load_python_policy(f"{bot_file}:choose")
    prob_policy = load_python_policy(f"{bot_file}:prob_choose")
    default_policy = load_python_policy(str(bot_file))
    inline_policy = as_policy(lambda obs: 0, name="inline_zero")

    reg = PolicyRegistry(providers={})
    id1 = reg.register(first_policy)
    id2 = reg.register(prob_policy)
    id3 = reg.register(inline_policy)
    assert len({id1, id2, id3}) == 3
    assert default_policy.describe().name == "my_bot"

    setup = [
        managym.authored_deck_setup("two_deck", "ur_lessons"),
        managym.authored_deck_setup("two_deck", "gw_allies"),
    ]
    runner = reg.load(id2, setup, seat=0, seed=1)
    try:
        env = managym.Env(skip_trivial=False)
        obs, _ = env.reset(managym.GameSetup(setup, decklists="open"))
        action = runner(env, obs)
        assert 0 <= action < len(obs.action_space.actions)
        assert runner.last_decision is not None
        assert len(runner.last_decision.probabilities) == len(obs.action_space.actions)
    finally:
        runner.close()


def test_settings_fit_informs_never_refuses_and_marks_unknown() -> None:
    trained = distributions_from_counts(
        {"decklists:closed": 266321, "skip_trivial:true": 266321}
    )
    open_report = compare_settings(
        trained, {"decklists": "open", "mana_payment": "manual"}
    )
    assert open_report.status == "mismatch"
    assert len(open_report.warnings) == 1
    assert "closed" in open_report.warnings[0].phrase()
    assert len(open_report.unknown) == 1
    assert open_report.unknown[0].setting == "mana_payment"

    closed_report = compare_settings(trained, {"decklists": "closed"})
    assert closed_report.status == "match"
    assert closed_report.warnings == ()

    empty_report = compare_settings({}, {"decklists": "closed"})
    assert empty_report.status == "unknown"


def test_policies_check_returns_informational_fit_and_partial_deck_import_resolves(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    class _TaggedPolicy:
        def describe(self) -> PolicyDescriptor:
            return PolicyDescriptor(
                name="TLA Closed",
                provider="test",
                runner="test-runner-v1",
                artifacts={"actor": "a" * 64},
                alias="tla-closed",
                recommended=True,
                summary="78.2% vs Heuristic",
                trained_settings={"decklists:closed": 1000},
            )

        def admit(self, setup: list[managym.PlayerConfig]) -> None:
            del setup

        def load(self, *, seat: int, seed: int):  # type: ignore[no-untyped-def]
            return as_policy(lambda obs: 0).load(seat=seat, seed=seed)

    monkeypatch.setattr(server.trace_store, "TRACES_DIR", tmp_path)
    reg = PolicyRegistry(providers={})
    key = reg.register(_TaggedPolicy())
    set_policy_registry(reg)
    try:
        client = TestClient(server.app)
        cat = client.get("/api/opponents").json()
        assert cat["default_opponent"] == "tla-closed"
        assert any(b["id"] == "random" for b in cat["builtins"])
        assert all(not b["id"].startswith("search-") for b in cat["builtins"])

        resp = client.post(
            "/api/policies/check",
            json={
                "hero_deck": "ur_lessons",
                "villain_deck": "gw_allies",
                "decklists": "open",
                "villain_type": "policy",
                "opponent_sha256": key,
            },
        ).json()
        assert resp["compatible"] is True
        assert resp["fit"]["status"] == "mismatch"
        assert "closed" in resp["fit"]["summary"]

        # Partial one-side kept deck vs bundled deck on the other side resolves cleanly.
        ur_setup = managym.authored_deck_setup("two_deck", "ur_lessons")
        src = "\n".join(f"{c} {n}" for n, c in ur_setup.decklist.items())
        expanded = server.resolve_pool_decks(
            {
                "hero_deck": "kept:my-ur",
                "villain_deck": "gw_allies",
                "deck_import": {
                    "hero": {"source": src, "filename": "my-ur.txt", "name": "My UR"},
                },
            },
            seed=7,
        )
        assert expanded["deck_import"]["hero"]["name"] == "My UR"
        assert expanded["deck_import"]["villain"]["name"] == "GW Allies"
    finally:
        set_policy_registry(None)


def test_top_level_managym_opponents_cli_and_serve_discover_false(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    site = tmp_path / "site"
    site.mkdir()
    (site / "index.html").write_text("Academy")
    monkeypatch.setenv("ACADEMY_FRONTEND_BUILD", str(site))
    rc = cli.main(["opponents", "--json"])
    assert rc == 0
    out = capsys.readouterr().out
    assert '"default_opponent"' in out
    assert '"random"' in out

    # serve(discover=False) ignores ambient providers and serves only explicit policies.
    with launch.serve(
        port=0,
        traces_dir=tmp_path,
        policies={"zero": lambda obs: 0},
        discover=False,
    ) as academy:
        opps = academy.opponents()
        assert [o["name"] for o in opps] == ["zero"]
        launched = academy.new_game(opponent="zero", order="draw")
        assert "/?launch=" in launched.url


def test_opponents_cli_combines_explicit_policies_without_discovery(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    first = tmp_path / "challenger.json"
    first.write_text('{"provider":"manabot","config":{"kind":"heuristic"}}')
    second = tmp_path / "reference.json"
    second.write_text('{"provider":"manabot","config":{"kind":"greedy"}}')
    registry = PolicyRegistry(providers={})
    monkeypatch.setattr("managym.academy.opponent._registry", registry)

    def unexpected_discovery(*args: object) -> None:
        pytest.fail("The listing tried to discover ambient policies")

    monkeypatch.setattr(
        "manabot.sim.policy_provider.BaselineProvider.discover", unexpected_discovery
    )
    assert (
        cli.main(
            [
                "academy",
                "--policy",
                str(first),
                "--no-discover",
                "opponents",
                "--policy",
                str(second),
                "--json",
            ]
        )
        == 0
    )
    catalog = json.loads(capsys.readouterr().out)
    assert {tuple(entry["aliases"]) for entry in catalog["opponents"]} == {
        ("challenger",),
        ("reference",),
    }
    assert all(entry["available"] for entry in catalog["opponents"])
    assert policy_registry() is registry
    assert registry.descriptors() == ()

    assert cli.main(["opponents", "--no-discover", "--policy", str(first)]) == 0
    assert "challenger" in capsys.readouterr().out

    assert (
        cli.main(
            ["opponents", "--no-discover", "--policy", str(tmp_path / "missing.json")]
        )
        == 2
    )
    assert '"code": "policy.unavailable"' in capsys.readouterr().err


def test_file_policy_loader_supports_future_annotations_and_dataclass(
    tmp_path: Path,
) -> None:
    bot_file = tmp_path / "typed_bot.py"
    bot_file.write_text(
        "from __future__ import annotations\n"
        "from dataclasses import dataclass\n"
        "\n"
        "@dataclass(frozen=True, slots=True)\n"
        "class _State:\n"
        "    choice: int\n"
        "\n"
        "STATE = _State(choice=0)\n"
        "\n"
        "def choose(obs) -> int:\n"
        "    return STATE.choice\n",
        encoding="utf-8",
    )
    loaded = load_python_policy(f"{bot_file}:choose")
    assert loaded.describe().name == "typed_bot:choose"
    session = loaded.load(seat=0, seed=1)
    session.close()


def test_launch_player_accepts_policy_spec_json_paths(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import json

    class _FakePolicy:
        def __init__(self, tag: str) -> None:
            self._tag = tag

        def describe(self) -> PolicyDescriptor:
            return PolicyDescriptor(
                name=f"Fake {self._tag}",
                provider="fake",
                runner="fake-runner-v1",
                artifacts={"ckpt": self._tag},
            )

        def admit(self, setup: list[managym.PlayerConfig]) -> None:
            del setup

        def load(self, *, seat: int, seed: int):  # type: ignore[no-untyped-def]
            return as_policy(lambda obs: 0).load(seat=seat, seed=seed)

    class _FakeProvider:
        def policy(self, spec: launch.PolicySpec) -> Policy:
            return _FakePolicy(str(spec.artifact or "default"))

    site = tmp_path / "site"
    site.mkdir()
    (site / "index.html").write_text("Academy")
    monkeypatch.setenv("ACADEMY_FRONTEND_BUILD", str(site))

    spec_a = tmp_path / "run_a" / "iter-0001.policy.json"
    spec_b = tmp_path / "run_b" / "iter-0001.policy.json"
    spec_a.parent.mkdir()
    spec_b.parent.mkdir()
    spec_a.write_text(
        json.dumps({"provider": "fake", "artifact": "a" * 64}), encoding="utf-8"
    )
    spec_b.write_text(
        json.dumps({"provider": "fake", "artifact": "b" * 64}), encoding="utf-8"
    )

    with launch.serve(
        port=0,
        traces_dir=tmp_path,
        discover=False,
    ) as academy:
        set_policy_registry(PolicyRegistry(providers={"fake": _FakeProvider()}))
        launched = academy.new_game(opponent=str(spec_a), order="play")
        assert "/?launch=" in launched.url

        # Two distinct specs sharing a filename must both register without alias collision.
        watched = academy.watch(players=(str(spec_a), str(spec_b)))
        assert watched.url.startswith(f"{academy.url}/?watch=1&")

        with pytest.raises(launch.AcademyLaunchError) as exc_info:
            academy.new_game(opponent=str(tmp_path / "missing.policy.json"))
        assert exc_info.value.code == "opponent.unavailable"
