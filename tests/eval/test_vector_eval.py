"""Vectorized match runner parity, batching, backfill and failure isolation."""

from __future__ import annotations

from collections.abc import Callable, Iterator, Sequence
from contextlib import closing
from copy import deepcopy
from dataclasses import replace
from functools import partial
import json
from pathlib import Path
from threading import Event, Thread
from time import monotonic
from typing import Any, Literal
from unittest.mock import Mock

from etude.checkpoints import CheckpointRef
from etude.errors import RetryRequested
from etude.eval.records import (
    Benchmark,
    CheckpointPlayer,
    Code,
    Environment,
    Match,
    Seating,
    checkpoint_player,
)
from etude.eval.result import Result, Tables
from etude.eval.tournament import evaluating
from etude.records import ArtifactRef
import numpy as np
import pytest
import torch

from experiments import tla_frontier
from experiments.search_sweep import seatings
from manabot.backends import inference
from manabot.backends.torch import policy as torch_policy
from manabot.backends.torch.checkpoint import BACKEND, save_checkpoint
from manabot.backends.torch.policy import ActorCritic
from manabot.env.match import Match as EnvMatch
from manabot.env.observation import ObservationSpace
from manabot.eval import (
    agent_loader,
    agents as agent_module,
    batch_play,
    benchmark as scalar_benchmark,
    search_seat,
    tla_trophy_deals,
    vector as vector_runner,
)
from manabot.eval.admission import register_anchor, register_checkpoint
from manabot.eval.agent_loader import load_with_precision
from manabot.eval.agents import ForwardError, PolicyCache, code_seat, policy_cache
from manabot.eval.batch_play import play_batch
from manabot.eval.card_query import CardSelection, audit, card_data, card_db
from manabot.eval.evaluate import registration_source_paths, source_digest
from manabot.eval.match import build_cell_plan
from manabot.eval.pairing import PairingSpec, admit_pairing, play_pairing
from manabot.eval.vector import play_pairings
from manabot.infra.config import MatchConfig, ModelConfig, ObservationConfig
from manabot.infra.identity import canonical_sha256, file_sha256
from manabot.policy.inference import CriticPolicy, Evaluator, PolicyEvaluator
from manabot.policy.prepare import Prepared
from manabot.policy.spans import ObservationSelection
from manabot.scene.checkpoint import training_input
from manabot.scene.input import program_vocabulary
from manabot.scene.rows import SceneRows, SceneSpace
from manabot.sim.frames import recorded_viewer_frame
from manabot.sim.heuristic import HEURISTIC_VERSION, heuristic_source_paths
from manabot.sim.match import play_game
from manabot.sim.matchup import AuthoredMatchup, DeckMatchup
from manabot.sim.policy_provider import BaselineSession
from manabot.sim.registration import PlayerRegistration
from manabot.sim.replay import (
    read_trace,
    replay_environment,
    replay_failure,
    replay_game,
)
from manabot.sim.search.local_update_receipt import LocalSearchConfig
from manabot.training.loops.self_play import fresh_iteration
from manabot.training.state.run_record import training_admission
from manabot.training.state.training_setup import resume_setup
from manabot.verify.text_observation import reset_to_first_main
import managym
from managym import search
from managym.policy import PolicyDescriptor, PolicyRunner, PolicySpec
from managym.recording import GameRecord, RecordedVectorEnv, read_record
from managym.replay import RecordedDecision, replay_failure_inputs, walk
from managym.search import Evaluate, RolloutValues, Root
from tests.eval.policy_fixture import StubEvaluator, stub_evaluator


@pytest.fixture
def cpu_eval(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """Pin loader to 1-thread CPU for row-pure deterministic float32 parity."""
    monkeypatch.setenv("MANABOT_EVAL_DEVICE", "cpu")
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def _fixture_checkpoint(
    directory: Path,
    seed: int,
    space: ObservationSpace,
    *,
    memory: Literal["none", "gru"] = "none",
    setup: managym.GameSetup | None = None,
    signed_values: bool = False,
) -> CheckpointRef:
    torch.manual_seed(seed)
    model = ActorCritic(
        space,
        ModelConfig(
            world=managym.WORLD_SETUP,
            hidden_dim=8,
            num_attention_heads=2,
            attention_on=True,
            attention_layers=1,
            policy_film=True,
            value_aggregation="masked_mean",
            decision_memory=memory,
        ),
    )
    path = directory / f"ckpt-{seed}-{memory}.safetensors"
    save_checkpoint(
        model,
        space,
        path,
        player_configs=setup,
        extra={"value_semantic": "signed_outcome"} if signed_values else None,
    )
    return CheckpointRef(
        experiment="fixture",
        job="vector",
        seed=seed,
        name=f"fixture-{seed}",
        at={"updates": 0},
        artifact=ArtifactRef(
            uri=path.as_uri(),
            sha256=file_sha256(path),
            size_bytes=path.stat().st_size,
        ),
    )


def observed_forward(forward: Evaluator, batch_sizes: list[int]) -> Evaluator:
    def observe(batch: Prepared[np.ndarray]) -> np.ndarray:
        batch_sizes.append(batch.batch)
        return forward(batch)

    return StubEvaluator(forward.prepare, observe, forward.execution)


def uniform_logits(batch: Prepared[np.ndarray]) -> np.ndarray:
    return np.zeros(batch.legal.shape, dtype=np.float32)


def play_local(
    matches: Sequence[Match],
    spec_for: Callable[[Match], PairingSpec],
    *,
    slots: int,
    output_dir: Path,
    policies: PolicyCache | None = None,
) -> list[tuple[Match, Result | Exception]]:
    return list(
        play_pairings(
            [(match, spec_for(match)) for match in matches],
            policies=policies
            or PolicyCache(
                lambda ref, precision: stub_evaluator(ref, precision, uniform_logits)
            ),
            slots=slots,
            output_dir=output_dir,
        )
    )


def _canonical_decisions(game: dict[str, Any]) -> list[dict[str, Any]]:
    """Deterministic evidence shared by the scalar and vector runners."""
    return [
        {
            k: v
            for k, v in decision.items()
            if k
            not in {
                "latency_seconds",
                "frame_sha256",
                "chosen_offer",
                "action_space_kind",
            }
        }
        for decision in game["decisions"]
    ]


def _canonical_game_summary(game: dict[str, Any]) -> dict[str, Any]:
    record = GameRecord.model_validate(game["record"])
    assert game["game_trace_sha256"] == record.sha256
    inputs = record.games[0]
    return {
        "match_id": game["match_id"],
        "deal_seed": game["deal_seed"],
        "leg": game["leg"],
        "seat_players": game["seat_players"],
        "seat_decks": game.get("seat_decks"),
        "match_hypers": game["match_hypers"],
        "observation_hypers": game["observation_hypers"],
        "registrations": game["registrations"],
        "execution_limits": game["execution_limits"],
        "runtime_identities": game["runtime_identities"],
        "winner": game["winner"],
        "terminated": game["terminated"],
        "truncated": game["truncated"],
        "termination_reason": game["termination_reason"],
        "failure": game["failure"],
        "seed": inputs.seed,
        "players": [p.model_dump(mode="json") for p in inputs.players],
        "actions": inputs.actions,
        "committed": inputs.committed,
        "digests": inputs.digests,
        "end": inputs.end.model_dump(mode="json") if inputs.end else None,
        "decisions": _canonical_decisions(game),
    }


def _strip_record_digests(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [
        {
            k: v
            for k, v in row.items()
            if k
            not in {
                "evidence_sha256",
                "evidence_bytes",
                "trace_sha256",
                "replay_sha256",
            }
        }
        for row in rows
    ]


def _allies_lessons_matchup() -> DeckMatchup:
    roles = ("ur_lessons", "gw_allies")
    first, second = (
        managym.authored_deck_setup("ur-lessons-vs-gw-allies", role) for role in roles
    )
    return DeckMatchup(
        population_sha256="a" * 64,
        entries=roles,
        lists=(
            managym.Deck(first.decklist, first.sideboard),
            managym.Deck(second.decklist, second.sideboard),
        ),
        decklists="closed",
    )


def test_vector_benchmark_records_resident_forward_phases(
    tmp_path: Path, cpu_eval: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    forward = Mock(wraps=torch_policy.forward_inference)
    monkeypatch.setattr(torch_policy, "forward_inference", forward)
    ref = _fixture_checkpoint(tmp_path, 38, ObservationSpace())
    matchup = DeckMatchup(
        population_sha256="a" * 64,
        entries=("red", "green"),
        lists=(
            managym.Deck({"Mountain": 10, "Lightning Bolt": 4}),
            managym.Deck({"Forest": 10, "Llanowar Elves": 4}),
        ),
    )
    match = Match(
        players=(
            checkpoint_player(ref),
            Code(name="heuristic", config={"version": HEURISTIC_VERSION}),
        ),
        games=4,
        config={"deal": 38},
    )
    results: list[Result | Exception] = []
    report = play_batch(
        [(match, PairingSpec(matchup, 38, "cross", 60, "fixture"))],
        lambda _, result: results.append(result),
        policies=policy_cache("cpu", profile_inference=True),
        slots=4,
        output_dir=tmp_path,
    )
    [result] = results
    assert isinstance(result, Result), result
    assert all(row["valid"] for row in result.tables["plays"])
    assert result.execution["inference"] == {
        "candidate": {
            "backend": "torch",
            "device": "cpu",
            "precision": "float32",
            "compiled": False,
            "layout": {
                "bucketed_shapes": False,
                "attention": "used_columns",
                "facts": "used_columns",
            },
        }
    }
    [timing] = report.inference
    assert timing.counters.calls == len(report.forward_rows) > 0
    assert forward.call_count == timing.counters.calls
    assert timing.counters.rows == sum(report.forward_rows)
    for phase in (
        "prepare",
        "forward/transfer",
        "forward/model",
        "forward/readback",
        "forward/mask",
    ):
        assert timing.phases[f"time/{phase}"] > 0


def test_local_update_pools_waiting_paired_legs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, cpu_eval: None
) -> None:
    # Small decks keep a complete paired game cheap while exercising real
    # private draws, casting choices and both native seats.
    matchup = DeckMatchup(
        population_sha256="a" * 64,
        entries=("red", "green"),
        lists=(
            managym.Deck({"Mountain": 6, "Lightning Bolt": 4}),
            managym.Deck({"Forest": 6, "Llanowar Elves": 4}),
        ),
        decklists="open",
    )
    space = ObservationSpace(ObservationConfig(mana_payment="auto"))
    ref = _fixture_checkpoint(tmp_path, 83, space, signed_values=True)
    pilot = checkpoint_player(ref)
    searcher = pilot.model_copy(
        update={
            "config": {
                "local_update": {
                    "worlds": 2,
                    "depth": 2,
                    "decision_seconds": 30,
                    "prior_floor": 0.01,
                    "sampling": "physical_deal",
                }
            }
        }
    )
    heuristic = Code(name="heuristic", config={"version": HEURISTIC_VERSION})
    matches = [
        Match(players=(searcher, opponent), games=4, config={"deal": deal})
        for deal, opponent in enumerate((heuristic, pilot), start=123)
    ]
    calls: list[int] = []
    pooled_frontiers: list[int] = []
    rollout = search_seat.rollout_values

    def count_roots(
        roots: Sequence[Root],
        evaluate: Evaluate,
        layout: managym.ObservationLayout,
        **settings: Any,
    ) -> list[RolloutValues]:
        calls.append(len(roots))
        forwards: list[int] = []

        def count_forward(
            batch: managym.ObservationBatch,
        ) -> tuple[np.ndarray, np.ndarray]:
            forwards.append(batch.batch_size)
            return evaluate(batch)

        results = rollout(roots, count_forward, layout, **settings)
        assert len(forwards) <= settings["depth"]
        if len(roots) > 1:
            pooled_frontiers.extend(forwards)
        return results

    monkeypatch.setattr(search_seat, "rollout_values", count_roots)

    def spec_for(match: Match) -> PairingSpec:
        return PairingSpec(matchup, int(match.config["deal"]), "cross", 90, "search")

    policies = agent_module.policy_cache("cpu")
    evidence: dict[int, dict[str, list[dict[str, Any]]]] = {}
    for slots in (1, 8):
        calls.clear()
        root = tmp_path / str(slots)
        games_by_match = {}
        for match, result in play_local(
            matches,
            spec_for,
            slots=slots,
            output_dir=root,
            policies=policies,
        ):
            assert isinstance(result, Result), result
            assert len(result.blobs) == 4
            retained = root / "arena" / match.key
            assert json.loads((retained / "replay.json").read_bytes())["passed"]
            games = read_trace(retained / "games" / "candidate__opponent.jsonl")
            assert len(games) == 4
            assert all(game["terminated"] and game["failure"] is None for game in games)
            for game in games:
                candidate = next(
                    reg
                    for reg in game["registrations"]
                    if reg["player_id"] == "candidate"
                )
                assert candidate["player_spec"]["kind"] == "local_update"
                assert candidate["player_spec"]["config"]["sampling"] == "physical_deal"
                assert candidate["player_spec"]["config"]["prior_floor"] == 0.01
                assert "prior_floor" not in candidate["player_spec"]
                receipt, _ = replay_game(game)
                assert receipt.passed
            games_by_match[match.key] = [
                _canonical_game_summary(game) for game in games
            ]
        assert len(games_by_match) == len(matches)
        assert calls and (max(calls) == 1 if slots == 1 else max(calls) > 1)
        evidence[slots] = games_by_match
    assert evidence[1] == evidence[8]
    assert pooled_frontiers and max(pooled_frontiers) > 2
    assert policies.loads == 1


def test_pooled_search_requires_physical_deal(
    tmp_path: Path,
) -> None:
    ref = _fixture_checkpoint(tmp_path, 83, ObservationSpace(), signed_values=True)
    panel = seatings(ref, deals=1)[0]
    player = panel.players[0]
    assert isinstance(player, CheckpointPlayer)
    match = _allies_lessons_matchup().match(0).model_copy(update={"decklists": "open"})

    def register(candidate: CheckpointPlayer) -> PlayerRegistration:
        return agent_module.registration(
            candidate,
            name="candidate",
            match=match,
            content_suite="fixture",
            role="challenger",
        )

    registered = register(player).model_dump()
    assert registered["player_spec"]["config"]["sampling"] == "physical_deal"
    config = {**player.config["local_update"], "sampling": "compatible_prior"}
    with pytest.raises(ValueError, match="physical_deal"):
        register(player.model_copy(update={"config": {"local_update": config}}))
    registered["player_spec"]["config"] = config
    with pytest.raises(ValueError, match="physical_deal"):
        PlayerRegistration.model_validate(registered)


@pytest.mark.parametrize("total_rollouts", [None, 31])
def test_quick_search_matches_academy_on_cpu(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    cpu_eval: None,
    total_rollouts: int | None,
) -> None:
    ref = _fixture_checkpoint(tmp_path, 83, ObservationSpace(), signed_values=True)
    quick = LocalSearchConfig(
        worlds=16,
        depth=12,
        prior_floor=0.01,
        alpha=0.02,
        beta=1,
        decision_seconds=120,
        sampling="physical_deal",
    )
    registered = (
        LocalSearchConfig.model_validate(panel.players[0].config["local_update"])
        for panel in seatings(ref, deals=1)
    )
    (config,) = (arm for arm in registered if arm == quick)
    budget = {"worlds": 16} if total_rollouts is None else {"rollouts": total_rollouts}
    if total_rollouts is not None:
        config = LocalSearchConfig.model_validate(
            {**config.model_dump(), "worlds": None, **budget}
        )
    policy = BaselineSession(PolicySpec("manabot", str(ref.path)), seed=0)
    with closing(policy):
        engine = managym.Env(seed=42)
        setup = managym.GameSetup(
            [
                managym.PlayerConfig("a", {"Mountain": 8, "Forest": 8, "Gray Ogre": 8}),
                managym.PlayerConfig("b", {"Forest": 12, "Llanowar Elves": 12}),
            ],
            decklists="open",
        )
        viewer = reset_to_first_main(engine, setup)
        obs = engine.observation_for_player(viewer)
        assert engine.action_count() == 3
        original_forward = PolicyEvaluator._forward

        def fix_root_prior(
            self: PolicyEvaluator[CriticPolicy],
            batch: Prepared[np.ndarray],
            *,
            values: bool,
        ) -> tuple[np.ndarray, np.ndarray | None]:
            logits, critic = original_forward(self, batch, values=values)
            if batch.batch == 1 and batch.legal[0].sum() == 3:
                # The first prior leads by more than any signed value difference.
                # The third offer has positive prior below the floor.
                logits[0, :3] = [2.25, 0.0, -7.0]
            return logits, critic

        monkeypatch.setattr(PolicyEvaluator, "_forward", fix_root_prior)
        resident = policy_cache("cpu").forward(ref, "float32")
        layout = policy.observation_layout()
        batch = managym.encode_observation_batch([obs], layout)
        logits = resident(resident.prepare(batch))
        (base,) = search.policy_probabilities(logits, batch.action_counts)
        prior, actions = search.restrict_prior(base, config.prior_floor)
        assert actions == [0, 1] and base[2] > 0
        # This seed draws above 0.995, past the first offer for all signed values.
        seed = 53
        snapshot = engine.snapshot()
        request = search_seat.SearchRequest(
            config, resident, ref.key, prior, actions, seed, monotonic()
        )
        root = search_seat.prepare_search(request, snapshot)
        assert len(root.worlds) == 16

        def world_digests(root: Root) -> list[str]:
            return [
                world.state_digest()
                if isinstance(world, managym.Env)
                else world.state_digest
                for world in root.worlds
            ]

        def check_worlds(
            roots: Sequence[Root],
            evaluate: Evaluate,
            layout: managym.ObservationLayout,
            **settings: Any,
        ) -> list[RolloutValues]:
            (academy_root,) = roots
            assert academy_root.actions == root.actions
            assert academy_root.rollout_seeds == root.rollout_seeds
            assert list(academy_root.weights) == list(root.weights)
            assert world_digests(academy_root) == world_digests(root)
            return search_seat.rollout_values(roots, evaluate, layout, **settings)

        monkeypatch.setattr(search, "rollout_values", check_worlds)
        runner = PolicyRunner(
            policy,
            PolicyDescriptor("Shared", "test", "cpu", supports_search=True),
            viewer,
        )
        academy = search.search_decision(
            runner, engine, obs, search.SearchConfig(depth=12, **budget), seed=seed
        )

        arena_targets: list[np.ndarray] = []

        def sample(target: np.ndarray, *, seed: int) -> int:
            arena_targets.append(target.copy())
            return search.sample_search_target(target, seed=seed)

        monkeypatch.setattr(search_seat, "sample_search_target", sample)
        [action] = search_seat.search_actions([root], [request], record_forward=None)
        [target] = arena_targets
        # Different batching layouts can round the shared float32 critic differently.
        np.testing.assert_allclose(target, academy.probabilities, rtol=0, atol=1e-7)
        assert target.argmax() == 0
        assert action == academy.action == 1
        assert engine.state_digest() == snapshot.state_digest


def test_scene_only_vector_opens_without_v11_layout() -> None:
    config = ObservationConfig(max_actions=1, action_overflow="first-legal")
    space = SceneSpace.from_config(config)
    game = vector_runner.game_input(space, space, seat_mana=False)
    assert game.v11 is None
    settings = game.replay_config().model_dump()
    assert settings == space.settings.model_dump()
    receipt = {
        "seat_players": ["first", "second"],
        "deal_seed": 609,
        "match_hypers": MatchConfig().model_dump(),
    }
    for serialized in (settings, config.model_dump()):
        replay, _ = replay_environment({**receipt, "observation_hypers": serialized})
        with closing(replay):
            assert replay.game_input.settings == space.settings
            assert (replay.game_input.v11 is None) == (serialized == settings)
    vector, _ = vector_runner.open_vector(1, game)
    try:
        vector.reset_all_into_buffers(
            managym.GameSetup(
                [managym.PlayerConfig(seat, {"Island": 24}) for seat in ("p0", "p1")]
            )
        )
        with pytest.raises(ValueError, match="no registered observation layout"):
            vector.observation_rows()
        rows = space.vector_rows(vector, np.asarray([0]))
        assert rows.action_counts.tolist() == [1]
        assert vector.current_action_summaries()[0][0] == 2
    finally:
        vector.close()


def test_scene_and_v11_share_paired_tla_games(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, cpu_eval: None
) -> None:
    monkeypatch.delenv("MANABOT_EVAL_DEVICE")
    monkeypatch.delenv("ETUDE_EVAL_DEVICE", raising=False)
    if not inference.mlx_available():
        monkeypatch.setattr(
            agent_loader,
            "load_evaluator",
            lambda path, precision, *, device, **kwargs: inference.load_evaluator(
                path, precision, device="cpu", **kwargs
            ),
        )
    available = {"cpu": True, "mps": False, "mlx": True, "cuda": False}
    monkeypatch.setattr(inference, "device_available", available.__getitem__)
    agent_module._worker_policies.cache_clear()

    matchup = _allies_lessons_matchup()
    config = ObservationConfig(max_actions=64, action_overflow="first-legal")
    v11 = _fixture_checkpoint(tmp_path, 609, ObservationSpace(config))
    settings = tla_frontier.settings(
        tla_frontier.FrontierConfig(
            size=tla_frontier.SMALL,
            device="cpu",
            streams=2,
            workers=2,
            updates=1,
            policy_input="scene",
            checkpoint_weights="raw",
        )
    )
    out = tmp_path / "train"
    trained = fresh_iteration(settings, backend=BACKEND, seed=50902, out=out)
    assert trained.counts.updates == 1
    scene_path = trained.checkpoint
    admission = training_admission(out)
    assert admission is not None and settings.scene is not None
    inputs = admission.inputs
    assert "policy_input" in inputs
    space = SceneSpace.from_config(settings.observation)
    resume_setup(inputs, inputs, space)
    vocabulary = program_vocabulary()
    catalog = vocabulary.catalog
    printing, *other_printings = catalog.printed
    changed = replace(
        vocabulary, catalog=replace(catalog, printed=(printing * 2, *other_printings))
    )
    with pytest.raises(ValueError, match="resumed Scene architecture or input"):
        resume_setup(
            inputs,
            {
                **inputs,
                "policy_input": {
                    **inputs["policy_input"],
                    "scene": training_input(settings.scene, changed),
                },
            },
            space,
        )
    scene = CheckpointRef(
        experiment="fixture",
        job="scene",
        seed=609,
        name="fixture-609",
        at={"updates": trained.counts.updates},
        artifact=ArtifactRef(
            uri=scene_path.as_uri(),
            sha256=file_sha256(scene_path),
            size_bytes=scene_path.stat().st_size,
        ),
    )
    benchmark = Benchmark(
        name="mixed-inputs",
        environment=Environment(name="fixture", files="a" * 64),
        seatings=(
            Seating(
                name="deal",
                players=(checkpoint_player(scene), checkpoint_player(v11)),
                config=tla_trophy_deals.held_out_deal(0).model_dump(),
                games=1,
            ),
        ),
    )
    spec = PairingSpec(matchup, 609, "cross", 60, "fixture-mixed", keep_game_logs=True)
    with evaluating(
        benchmark, experiment="mixed-inputs", directory=tmp_path / "track"
    ) as active:
        (match,) = active.matches
        scalar_dir = tmp_path / "scalar"
        monkeypatch.setenv("ETUDE_OUTPUT_DIR", str(scalar_dir))
        scalar = play_pairing(match, spec)
        vector_dir = tmp_path / "vector"
        seen: dict[str, int] = {}

        def compare(
            prepared: Prepared[np.ndarray],
            rows: ObservationSelection | SceneRows,
            policy: agent_module.ResidentPolicy,
            logits: np.ndarray,
        ) -> None:
            if isinstance(rows, SceneRows):
                for i in range(len(rows)):
                    single = policy.prepare(rows.select(slice(i, i + 1)))
                    legal = prepared.legal[i]
                    np.testing.assert_allclose(
                        policy(single)[0, legal], logits[i, legal], atol=2e-6
                    )
                seen["scene"] = max(seen.get("scene", 0), len(rows))
            else:
                seen["v11"] = max(seen.get("v11", 0), prepared.batch)

        monkeypatch.setattr(
            batch_play, "play_pairings", partial(play_pairings, observe_forward=compare)
        )
        monkeypatch.setenv("ETUDE_OUTPUT_DIR", str(vector_dir))
        v11_only = Match(
            players=(
                checkpoint_player(v11),
                tla_trophy_deals.trophy_heuristic(HEURISTIC_VERSION),
            ),
            games=spec.legs,
        )
        missing = v11.model_copy(
            update={
                "artifact": v11.artifact.model_copy(
                    update={"uri": (tmp_path / "missing.safetensors").as_uri()}
                )
            }
        )
        broken = Match(
            players=(checkpoint_player(missing), v11_only.players[1]),
            config={"missing": True},
            games=spec.legs,
        )
        outcomes: dict[str, Tables | Result | Exception] = {}

        def emit(assigned: Match, result: Tables | Result | Exception) -> None:
            assert assigned.key not in outcomes
            outcomes[assigned.key] = result

        report = batch_play.play_deals([match, v11_only, broken], emit, lambda _: spec)
        assert report.matches == 3
        assert report.seconds == pytest.approx(
            report.play_seconds + report.load_seconds
        )
        assert 0 < report.forward_seconds <= report.play_seconds
        assert report.process_peak_rss_bytes > 0
        assert isinstance(outcomes[broken.key], FileNotFoundError)
        mlx = outcomes[v11_only.key]
        assert isinstance(mlx, Result), mlx
        assert mlx.execution["backend"] == "mlx"
        assert mlx.execution["device"] == "mps"
        assert len(mlx.blobs) == 4
        vector = outcomes[match.key]
        assert isinstance(vector, Result), vector
        assert vector.execution["backend"] == "torch"
        assert vector.execution["device"] == "cpu"
        assert scalar.tables["plays"] == vector.tables["plays"]
        assert all(row["valid"] for row in vector.tables["plays"])
        assert min(seen.values()) > 1 and set(seen) == {"scene", "v11"}

        def trace(root: Path) -> list[dict[str, Any]]:
            return read_trace(
                root / "arena" / match.key / "games" / "candidate__opponent.jsonl"
            )

        a, b = trace(scalar_dir), trace(vector_dir)
        assert len(a) == len(b) == 4
        assert {tuple(game["seat_players"]) for game in b} == {
            ("candidate", "opponent"),
            ("opponent", "candidate"),
        }
        assert [_canonical_game_summary(game) for game in a] == [
            _canonical_game_summary(game) for game in b
        ]
        assert all(replay_game(game)[0].passed for game in [*a, *b])

        with monkeypatch.context() as explicit:
            explicit.setenv("MANABOT_EVAL_DEVICE", "mlx")
            with pytest.raises(ValueError, match="Scene.*MLX"):
                play_pairing(match, spec)
            with pytest.raises(ValueError, match="Scene.*MLX"):
                scalar_benchmark.play(match)
            outcomes.clear()
            batch_play.play_deals([match], emit, lambda _: spec)
            error = outcomes[match.key]
            assert isinstance(error, ValueError)
            assert str(error) == "Scene checkpoints require Torch and cannot use MLX"

        # The ordinary registered checkpoint path opens both families in a child.
        admitted = admit_pairing(match, spec, output_dir=tmp_path / "child")
        request = admitted.request
        direct = [
            register_checkpoint(
                ref.path,
                backend=BACKEND,
                match=matchup.match(),
                content_suite=matchup.content_suite,
                player_id=name,
                display_name=name,
                role=role,
            ).registration
            for ref, name, role in (
                (scene, "candidate", "challenger"),
                (v11, "opponent", "incumbent"),
            )
        ]
        assert direct[0].observation_abi_sha256 != direct[1].observation_abi_sha256
        (work,) = build_cell_plan(
            key=request.key,
            player_a=direct[0],
            player_b=direct[1],
            deal_seeds=(609,),
            game_seconds=60,
            max_commands=10_000,
            authored_matchup=matchup,
            legs=(0,),
        ).work
        game = play_game(
            work.game,
            work.registrations,
            request.checkpoint_paths,
            10_000,
            60,
            tmp_path / "child.jsonl",
            keep_completed=True,
        )
        assert game["terminated"] and not game["failure"], game["failure"]
        assert replay_game(game)[0].passed
        assert {row["player_id"] for row in game["decisions"]} == {
            "candidate",
            "opponent",
        }


def test_slot_load_fresh_explicit_seed_matches_scalar_reset() -> None:
    matchup = _allies_lessons_matchup()
    setup_a = EnvMatch(matchup.match(0)).to_rust()
    setup_b = EnvMatch(matchup.match(1)).to_rust()
    space = ObservationSpace(ObservationConfig())

    vector = RecordedVectorEnv(
        num_envs=2,
        seed=0,
        skip_trivial=True,
        player_policies=("agent", "agent"),
        record_fraction=1.0,
        record_in_memory=True,
    )
    try:
        state = {
            "rewards": np.zeros(2, dtype=np.float64),
            "terminated": np.zeros(2, dtype=np.uint8),
            "truncated": np.zeros(2, dtype=np.uint8),
        }
        vector.set_observation_layout(state, "error", layout=space.layout)
        policies = [("agent", "heuristic:64"), ("heuristic:64", "agent")]
        vector.reset_each_into_buffers(
            [setup_a, setup_a], seeds=[11, 22], player_policies=policies
        )
        assert vector.current_agent_indices() == [0, 1]
        [_, swapped] = vector.snapshot_slots([False, True])
        assert swapped is not None
        [restored] = vector.load_slots_into_buffers(
            [managym.SlotLoad.snapshot(0, swapped)]
        )
        assert restored.acting_player == 1
        assert vector.game_inputs(0).player_policies == policies[1]
        vector.load_slots_into_buffers(
            [managym.SlotLoad.snapshot(0, swapped, managym.RestoreOptions._rollout())]
        )
        assert vector.current_player_policies() == [("agent", "agent"), policies[1]]

        explicit_seed = 777_123
        loaded = vector.load_slots_into_buffers(
            [managym.SlotLoad.fresh(1, setup_b, seed=explicit_seed)]
        )
        assert len(loaded) == 1 and loaded[0].seed == explicit_seed
        assert vector.current_game_seeds() == [22, explicit_seed]
        assert vector.games[1].seed == explicit_seed
        assert vector.games[1].player_policies is None

        scalar = managym.Env(seed=explicit_seed)
        scalar.reset(setup_b)
        assert vector.state_digests([False, True])[1] == scalar.state_digest()
        raw = vector.decision_observations([False, True])[1]
        assert raw is not None
        code_root = vector_runner.CodeDecisionEnv(raw, vector, 1)._engine
        assert code_root.state_digest() == scalar.state_digest()
    finally:
        vector.close()


def test_swapped_native_seats_survive_vector_failure_snapshot(tmp_path: Path) -> None:
    setup = EnvMatch(_allies_lessons_matchup().match(0)).to_rust()
    space = ObservationSpace(ObservationConfig())
    journal = tmp_path / "games.jsonl"
    vector = RecordedVectorEnv(
        num_envs=2, seed=123, record_fraction=1.0, journal_path=journal
    )
    try:
        state = {
            "rewards": np.zeros(2, dtype=np.float64),
            "terminated": np.zeros(2, dtype=np.uint8),
            "truncated": np.zeros(2, dtype=np.uint8),
        }
        vector.set_observation_layout(state, "error", layout=space.layout)
        pairs = [("agent", "heuristic:64"), ("heuristic:64", "agent")]
        vector.reset_each_into_buffers([setup, setup], player_policies=pairs)
        assert vector.current_player_policies() == pairs
        assert [game.player_policies for game in read_record(journal).games] == pairs

        vector.step_isolated_into_buffers([0, 999_999])
        assert vector.get_last_info()[1]["game_error_seat"] == 1
        snapshot = GameRecord.model_validate_json(
            vector.snapshot().model_dump_json(by_alias=True)
        )
        snapshot.boundary = None  # Explicit diagnostic from the isolated call.
        healthy, rejected = replay_failure_inputs(snapshot)
        assert healthy["status"] == "advanced"
        assert rejected["status"] == "failed"
        assert rejected["at_retained_failure"] is True
        assert rejected["matches_binding"] is True
    finally:
        vector.close()


def test_vector_runner_matches_play_pairing_against_heuristic_and_backfills(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    cpu_eval: None,
) -> None:
    matchup = _allies_lessons_matchup()
    space = ObservationSpace(
        ObservationConfig(mana_payment="auto", mana_floats="usable")
    )
    ref = _fixture_checkpoint(tmp_path, 19, space)
    candidate = checkpoint_player(ref)
    heuristic = Code(
        name="heuristic",
        source=heuristic_source_paths(),
        config={"max_actions": 64, "version": HEURISTIC_VERSION},
    )

    deals = (123, 124)
    benchmark = Benchmark(
        name="vector-parity",
        environment=Environment(name="fixture", files="a" * 64),
        seatings=tuple(
            Seating(
                name=f"deal-{deal}",
                players=(candidate, heuristic),
                config={"deal": deal},
                games=1,
            )
            for deal in deals
        ),
    )

    serial_root = tmp_path / "serial"
    vector_root = tmp_path / "vector"
    track_vector = tmp_path / "track-vector"
    sync_forward = load_with_precision(ref, "float32", device="cpu")

    with evaluating(
        benchmark, experiment="vector-parity", directory=track_vector
    ) as active:
        matches = list(active.matches)
        assert len(matches) == 2

        # 1. Serial baseline via play_pairing.
        monkeypatch.setenv("ETUDE_OUTPUT_DIR", str(serial_root))
        serial_results: dict[str, Result] = {}

        def spec_for(match: Match) -> PairingSpec:
            return PairingSpec(
                matchup, int(match.config["deal"]), "cross", 60, "fixture-vector"
            )

        serial_policies = PolicyCache(lambda ref, precision: sync_forward)
        for match in matches:
            serial_results[match.key] = play_pairing(
                match, spec_for(match), policies=serial_policies
            )

        # 2. Vector runner with 6 slots over 8 total legs (2 matches x 4 legs)
        #    so slots 0..5 start full and the first two finished legs backfill
        #    legs 6 & 7 immediately without waiting for stragglers.
        batch_sizes: list[int] = []
        observed_active_counts: list[int] = []
        forwards_per_step: list[int] = []
        clock = 0.0
        elapsed_per_round = 0.1
        previous_forwards = 0
        original_step = RecordedVectorEnv.step_isolated_into_buffers

        def spy_step(
            self: RecordedVectorEnv,
            actions: list[int],
            active: list[bool] | None = None,
            recover_capacity: bool = False,
            *,
            annotations: list[dict[str, object] | None] | None = None,
        ) -> None:
            nonlocal clock, previous_forwards
            if active is not None:
                observed_active_counts.append(sum(active))
            forwards_per_step.append(len(batch_sizes) - previous_forwards)
            previous_forwards = len(batch_sizes)
            clock += elapsed_per_round
            original_step(
                self,
                actions,
                active,
                recover_capacity,
                annotations=annotations,
            )

        monkeypatch.setattr(RecordedVectorEnv, "step_isolated_into_buffers", spy_step)

        def unexpected_projection(
            self: RecordedVectorEnv, active: list[bool]
        ) -> list[managym.Observation | None]:
            pytest.fail(
                "checkpoint and native seats must not request detached observations"
            )

        monkeypatch.setattr(
            RecordedVectorEnv,
            "decision_observations",
            unexpected_projection,
            raising=False,
        )
        monkeypatch.setattr(vector_runner, "monotonic", lambda: clock)
        reads = 0
        read_checkpoint = agent_module.read_checkpoint_inputs

        def count_checkpoint(ref: CheckpointRef) -> agent_module.CheckpointInputs:
            nonlocal reads
            reads += 1
            return read_checkpoint(ref)

        monkeypatch.setattr(agent_module, "read_checkpoint_inputs", count_checkpoint)
        policies = PolicyCache(
            lambda ref, precision: observed_forward(sync_forward, batch_sizes)
        )
        yielded = play_local(
            matches,
            spec_for,
            policies=policies,
            slots=6,
            output_dir=vector_root,
        )
        assert len(yielded) == 2

        vector_results: dict[str, Result] = {}
        for match, outcome in yielded:
            assert isinstance(outcome, Result), outcome
            vector_results[match.key] = outcome
            active.store(match, outcome)

    assert reads == 1
    assert set(forwards_per_step) == {1}
    assert batch_sizes == observed_active_counts
    # Pre-collated batches carried more than one row.
    assert max(batch_sizes) > 1
    # With eight legs, all six slots start full and only drain after the queue empties.
    assert observed_active_counts[0] == 6
    assert observed_active_counts == sorted(observed_active_counts, reverse=True)

    charged_seconds = 0.0
    # Each vector commitment corresponds to the checkpoint's scalar choice.
    for match in matches:
        serial_res = serial_results[match.key]
        vector_res = vector_results[match.key]
        assert vector_res.tables["plays"] == serial_res.tables["plays"]
        assert vector_res.tables["behaviour"] == serial_res.tables["behaviour"]
        assert vector_res.tables["cards"] == serial_res.tables["cards"]
        assert vector_res.tables["card_counts"] == serial_res.tables["card_counts"]
        assert _strip_record_digests(
            vector_res.tables["card_plays"]
        ) == _strip_record_digests(serial_res.tables["card_plays"])
        assert len(vector_res.blobs) == 4

        serial_games = read_trace(
            serial_root / "arena" / match.key / "games" / "candidate__opponent.jsonl"
        )
        vector_games = read_trace(
            vector_root / "arena" / match.key / "games" / "candidate__opponent.jsonl"
        )
        assert len(vector_games) == len(serial_games) == 4
        for s_game, v_game in zip(serial_games, vector_games, strict=True):
            charged_seconds += v_game["execution_seconds"]
            scalar = s_game["record"]["games"][0]
            native = v_game["record"]["games"][0]
            indices = [
                i
                for i, d in enumerate(s_game["decisions"])
                if d["player_id"] == "candidate"
            ]
            assert native["actions"] == [scalar["actions"][i] for i in indices]
            assert native["digests"] == [scalar["digests"][i] for i in indices]
            assert native["end"] == scalar["end"]
            assert v_game["winner"] == s_game["winner"]
            assert all(d["player_id"] == "candidate" for d in v_game["decisions"])
            expected_fields = {
                "actor",
                "revision",
                "player_id",
                "player_seed",
                "player_decision_ordinal",
                "policy_rng_seed",
                "latency_seconds",
            }
            walker = walk(GameRecord.model_validate(v_game["record"]))

            def verify_scalar_frame(decision: RecordedDecision) -> None:
                index = indices[decision.index]
                frame = recorded_viewer_frame(
                    s_game, decision.observation, walker.env, index
                )
                assert (
                    canonical_sha256(frame)
                    == s_game["decisions"][index]["frame_sha256"]
                )

            for decision in walker.run(before=verify_scalar_frame):
                assert decision.annotation is not None
                assert decision.annotation.extra["evaluation"].keys() == expected_fields
                assert (
                    v_game["decisions"][decision.index]["command"]["offer_id"]
                    == decision.chosen
                )
            expected_policies = [
                "agent" if player == "candidate" else "heuristic:64"
                for player in v_game["seat_players"]
            ]
            assert v_game["record"]["player_policies"] == expected_policies
            if v_game["seat_players"][0] == "candidate":
                assert v_game["match_hypers"]["mana_payment"] == ["auto", "manual"]
                assert v_game["match_hypers"]["mana_floats"] == ["usable", "off"]
            else:
                assert v_game["match_hypers"]["mana_payment"] == ["manual", "auto"]
                assert v_game["match_hypers"]["mana_floats"] == ["off", "usable"]
            receipt, _ = replay_game(v_game)
            assert receipt.passed

        vector_eval = json.loads(
            (vector_root / "arena" / match.key / "evaluation.json").read_bytes()
        )
        assert vector_eval["status"] == "completed"
        assert vector_eval["error"] is None

    assert charged_seconds == pytest.approx(
        len(observed_active_counts) * elapsed_per_round
    )

    altered = deepcopy(vector_games[0]["record"])
    first = altered["games"][0]["annotations"][0]["extra"]["evaluation"]
    first["actor"] = 1 - first["actor"]
    first["frame_sha256"] = "0" * 64
    receipt, _ = replay_game(altered)
    assert receipt.actor_mismatches == receipt.frame_mismatches == 1

    with card_db("vector-parity", track_vector) as db:
        data = card_data(db, CardSelection(experiment="vector-parity"))
        assert data.games == 16 and data.cards
        checked = audit(db, track_vector)
        assert checked.games == 8
        assert checked.problems == ()


def test_registered_code_opens_once_per_leg_in_both_runners(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, cpu_eval: None
) -> None:
    matchup = _allies_lessons_matchup()
    ref = _fixture_checkpoint(tmp_path, 19, ObservationSpace(ObservationConfig()))
    candidate = checkpoint_player(ref)
    spec = PairingSpec(
        matchup=matchup, deal=123, matchup_mode="cross", game_seconds=60, arena="code"
    )
    builtin = Code(name="heuristic", config={"version": HEURISTIC_VERSION})
    candidate_registration = admit_pairing(
        Match(players=(candidate, builtin), games=4), spec
    ).request.candidate
    registration = register_anchor(
        candidate_registration, "random", player_id="opponent"
    )
    registration = registration.model_copy(
        update={"source_sha256": source_digest(registration_source_paths(registration))}
    )
    registered = Code(
        name="random", config={"registration": registration.model_dump(mode="json")}
    )
    match = Match(players=(candidate, registered), games=4)
    seeds: list[int] = []
    build_code_player = agent_module.build_code_player

    def open_code(
        registration: agent_module.PlayerRegistration, *, seed: int
    ) -> agent_module.CodePlayer:
        seeds.append(seed)
        return build_code_player(registration, seed=seed)

    monkeypatch.setattr(agent_module, "build_code_player", open_code)
    policies = PolicyCache(
        lambda ref, precision: load_with_precision(ref, precision, device="cpu")
    )
    serial_root, vector_root = tmp_path / "serial", tmp_path / "vector"
    monkeypatch.setenv("ETUDE_OUTPUT_DIR", str(serial_root))
    play_pairing(match, spec, policies=policies)
    assert len(seeds) == 4
    [(_, result)] = play_local(
        [match],
        lambda _: spec,
        policies=policies,
        slots=4,
        output_dir=vector_root,
    )
    assert isinstance(result, Result), result
    assert seeds[:4] == seeds[4:]
    trace = Path("arena") / match.key / "games" / "candidate__opponent.jsonl"
    for serial, vector in zip(
        read_trace(serial_root / trace), read_trace(vector_root / trace), strict=True
    ):
        assert vector["record"]["player_policies"] == ["agent", "agent"]
        assert _canonical_game_summary(vector) == _canonical_game_summary(serial)

    choose = vector_runner.choose_code_action
    failing_slot = None

    def fail_one_code_choice(
        choice: vector_runner.GameChoice,
        env: vector_runner.CodeDecisionEnv,
        *,
        seed: int,
    ) -> tuple[int, float]:
        nonlocal failing_slot
        if failing_slot is None:
            failing_slot = env.slot
            env._engine.step(999_999)
        return choose(choice, env, seed=seed)

    monkeypatch.setattr(vector_runner, "choose_code_action", fail_one_code_choice)
    failure_root = tmp_path / "code-failure"
    [(_, result)] = play_local(
        [match],
        lambda _: spec,
        slots=4,
        output_dir=failure_root,
    )
    assert isinstance(result, Result), result
    rows = result.tables["plays"]
    assert {row["game"] for row in rows if not row["valid"]} == {failing_slot}
    assert all(row["score"] is None for row in rows if not row["valid"])
    games = read_trace(failure_root / trace)
    [failed] = [game for game in games if game["failure"]]
    assert failed["failed_player_id"] == "opponent"
    record = GameRecord.model_validate(failed["record"])
    assert (
        record.error is None and record.error_class is None and record.traceback is None
    )
    assert record.operation == "step"
    assert record.execution_outcome == "last_command_succeeded"
    assert not record.needs_reproduction
    metadata = record.context["evaluation"]
    assert isinstance(metadata, dict)
    assert metadata["termination_reason"] == "crash"
    assert metadata["failed_player_id"] == "opponent"
    assert metadata["failure"].startswith(f"{metadata['error_class']}: ")
    assert metadata["failure_trace"]
    [inputs] = record.games
    end = inputs.end
    assert end is not None and end.status == "interrupted" and end.reason == "crash"
    assert end.digest is not None and end.failure is None
    assert "terminated" not in metadata and "winner" not in metadata
    assert inputs.committed == len(inputs.actions)
    assert replay_game(failed)[0].passed

    def broken_code_choice(
        choice: vector_runner.GameChoice,
        env: vector_runner.CodeDecisionEnv,
        *,
        seed: int,
    ) -> tuple[int, float]:
        raise RuntimeError("broken code player")

    monkeypatch.setattr(vector_runner, "choose_code_action", broken_code_choice)
    with pytest.raises(RuntimeError, match="broken code player"):
        play_local(
            [match],
            lambda _: spec,
            slots=4,
            output_dir=tmp_path / "broken-code",
        )


@pytest.mark.parametrize("version", [None, "native-v2", "native-v3"])
def test_heuristic_build_and_pairing_require_the_current_version(
    tmp_path: Path, version: str | None
) -> None:
    config = {} if version is None else {"version": version}
    heuristic = Code(name="heuristic", config=config)
    error = "requires version 'native-v4'.*Use a new tournament"
    with pytest.raises(ValueError, match=error):
        code_seat(heuristic)

    ref = _fixture_checkpoint(tmp_path, 19, ObservationSpace())
    match = Match(players=(checkpoint_player(ref), heuristic), games=4)
    spec = PairingSpec(
        matchup=_allies_lessons_matchup(),
        deal=123,
        matchup_mode="cross",
        game_seconds=60,
        arena="version",
    )
    with pytest.raises(ValueError, match=error):
        admit_pairing(match, spec)


def test_vector_runner_matches_play_pairing_with_gru_memory_and_blanking(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    cpu_eval: None,
) -> None:
    matchup = AuthoredMatchup(
        pack_key="mtg122-complexity-v1",
        role_a="l1_swift",
        role_b="l1_heavy",
        decklists="closed",
        world=managym.WORLD_SETUP,
    )
    space = ObservationSpace(
        ObservationConfig(
            max_decision_records=512,
            max_decision_reference_details=16384,
            max_decision_references=256,
            max_decision_members=8192,
        )
    )
    ref = _fixture_checkpoint(tmp_path, 21, space, memory="gru")
    candidate = checkpoint_player(ref)
    opponent = candidate.model_copy(update={"config": {"blank_decision_memory": True}})
    match = Match(players=(candidate, opponent), games=4)

    sync_forward = load_with_precision(ref, "float32", device="cpu")
    serial_root = tmp_path / "serial-mem"
    vector_root = tmp_path / "vector-mem"

    monkeypatch.setenv("ETUDE_OUTPUT_DIR", str(serial_root))
    spec = PairingSpec(matchup, 1, "cross", 60, "fixture-memory")
    serial_res = play_pairing(
        match, spec, policies=PolicyCache(lambda ref, precision: sync_forward)
    )

    batch_sizes: list[int] = []
    policies = PolicyCache(
        lambda ref, precision: observed_forward(sync_forward, batch_sizes)
    )
    [(got_match, got_result)] = play_local(
        [match],
        lambda _: spec,
        policies=policies,
        slots=4,
        output_dir=vector_root,
    )
    assert got_match == match
    assert isinstance(got_result, Result), got_result
    assert batch_sizes[0] == 4
    assert got_result.tables["plays"] == serial_res.tables["plays"]

    serial_games = read_trace(
        serial_root / "arena" / match.key / "games" / "candidate__opponent.jsonl"
    )
    vector_games = read_trace(
        vector_root / "arena" / match.key / "games" / "candidate__opponent.jsonl"
    )
    for s_game, v_game in zip(serial_games, vector_games, strict=True):
        assert _canonical_game_summary(v_game) == _canonical_game_summary(s_game)
        receipt, _ = replay_game(v_game)
        assert receipt.passed


def test_vector_runner_isolates_native_crash_and_keeps_other_legs_valid(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    cpu_eval: None,
) -> None:
    matchup = _allies_lessons_matchup()
    space = ObservationSpace(ObservationConfig())
    ref = _fixture_checkpoint(tmp_path, 31, space)
    candidate = checkpoint_player(ref)
    heuristic = Code(
        name="heuristic",
        source=heuristic_source_paths(),
        config={"max_actions": 64, "version": HEURISTIC_VERSION},
    )
    matches = [
        Match(players=(candidate, heuristic), games=4, config={"deal": deal})
        for deal in (201, 202)
    ]

    # Trigger a real native AgentError on slot 1 (leg 1 of deal 201) on the second
    # vector step by sending an out-of-bounds action index only for that slot.
    original_step = RecordedVectorEnv.step_isolated_into_buffers
    step_count = 0

    def inject_native_error(
        self: RecordedVectorEnv,
        actions: list[int],
        active: list[bool] | None = None,
        recover_capacity: bool = False,
        *,
        annotations: list[dict[str, object] | None] | None = None,
    ) -> None:
        nonlocal step_count
        step_count += 1
        patched = list(actions)
        if step_count == 2:
            patched[1] = 999_999
        original_step(
            self,
            patched,
            active,
            recover_capacity,
            annotations=annotations,
        )

    monkeypatch.setattr(
        RecordedVectorEnv, "step_isolated_into_buffers", inject_native_error
    )

    vector_root = tmp_path / "crash-isolation"
    settled = play_local(
        matches,
        lambda match: PairingSpec(
            matchup=matchup,
            deal=int(match.config["deal"]),
            matchup_mode="cross",
            game_seconds=60,
            arena="fixture-crash",
        ),
        policies=PolicyCache(load_with_precision),
        slots=4,
        output_dir=vector_root,
    )
    results = {match.key: outcome for match, outcome in settled}
    assert len(results) == 2

    crashed_res = results[matches[0].key]
    healthy_res = results[matches[1].key]
    assert isinstance(crashed_res, Result), crashed_res
    assert isinstance(healthy_res, Result), healthy_res

    # Match 0: leg 1 failed with null score, while legs 0, 2, 3 stayed valid.
    leg1_rows = [r for r in crashed_res.tables["plays"] if r["game"] == 1]
    other_rows = [r for r in crashed_res.tables["plays"] if r["game"] != 1]
    assert len(leg1_rows) == 2
    assert all(not r["valid"] and r["score"] is None for r in leg1_rows)
    assert all("AgentError" in str(r["failure"]) for r in leg1_rows)
    assert len(other_rows) == 6 and all(r["valid"] for r in other_rows)

    # Match 1 (backfilled into the poisoned slot 1 too!): all 4 legs valid.
    assert len(healthy_res.tables["plays"]) == 8
    assert all(r["valid"] for r in healthy_res.tables["plays"])

    # Failure evidence on disk replays and matches the injected native error.
    crashed_games = read_trace(
        vector_root / "arena" / matches[0].key / "games" / "candidate__opponent.jsonl"
    )
    failed_leg = next(g for g in crashed_games if g["leg"] == 1)
    assert failed_leg["failure"] is not None
    assert failed_leg["record"]["games"][0]["frame"] is not None
    assert (
        vector_root
        / "arena"
        / matches[0].key
        / "failures"
        / "candidate__opponent.201.1.jsonl"
    ).is_file()
    reproduced = replay_failure(failed_leg)
    assert reproduced["status"] == "failed"
    assert reproduced["at_retained_failure"] is True
    assert reproduced["matches_binding"] is True
    assert reproduced["matches_error"] is True


def test_vector_runner_isolates_admission_and_checkpoint_failures(
    tmp_path: Path,
    cpu_eval: None,
) -> None:
    matchup = _allies_lessons_matchup()
    space = ObservationSpace(ObservationConfig())
    ref = _fixture_checkpoint(tmp_path, 41, space)
    candidate = checkpoint_player(ref)
    heuristic = Code(
        name="heuristic",
        source=heuristic_source_paths(),
        config={"max_actions": 64, "version": HEURISTIC_VERSION},
    )

    # 1. Invalid match yields Exception without breaking sibling valid match.
    bad_match = Match(players=(candidate, heuristic), games=99, config={"deal": 300})
    good_match = Match(players=(candidate, heuristic), games=4, config={"deal": 301})

    def spec_for(match: Match) -> PairingSpec:
        return PairingSpec(
            matchup=matchup,
            deal=int(match.config["deal"]),
            matchup_mode="cross",
            game_seconds=60,
            arena="fixture-mixed",
        )

    mixed = {
        match.key: outcome
        for match, outcome in play_local(
            [bad_match, good_match],
            spec_for,
            slots=4,
            output_dir=tmp_path / "mixed",
        )
    }
    assert isinstance(mixed[bad_match.key], ValueError)
    assert isinstance(mixed[good_match.key], Result)

    failed_ref = _fixture_checkpoint(tmp_path, 42, space)
    failed_match = Match(
        players=(checkpoint_player(failed_ref), heuristic),
        games=4,
        config={"deal": 302},
    )

    def broken_checkpoint(batch: Prepared[np.ndarray]) -> np.ndarray:
        raise RuntimeError("checkpoint unavailable")

    def malformed_logits(batch: Prepared[np.ndarray]) -> np.ndarray:
        return np.full(batch.legal.shape, np.nan)

    retry = RetryRequested("temporary inference failure")

    def retry_checkpoint(batch: Prepared[np.ndarray]) -> np.ndarray:
        raise retry

    for forward, message, error_type in (
        (broken_checkpoint, "checkpoint unavailable", ForwardError),
        (malformed_logits, "forward returned malformed legal logits", ForwardError),
        (retry_checkpoint, str(retry), RetryRequested),
    ):
        policies = PolicyCache(
            lambda ref, precision: stub_evaluator(
                ref, precision, forward if ref.key == failed_ref.key else uniform_logits
            )
        )
        settled = play_local(
            [failed_match, good_match],
            spec_for,
            policies=policies,
            slots=5,
            output_dir=tmp_path / message,
        )
        outcomes = {match.key: outcome for match, outcome in settled}
        assert len(settled) == 2
        failure = outcomes[failed_match.key]
        assert isinstance(failure, error_type)
        if isinstance(failure, ForwardError):
            assert failure.checkpoint == failed_ref.key
        else:
            assert failure is retry
        assert str(failure) == message
        assert failure.__context__ is None
        assert isinstance(outcomes[good_match.key], Result)


def test_vector_runner_yields_replay_error_and_joins_running_replay_on_close(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, cpu_eval: None
) -> None:
    checkpoint = _fixture_checkpoint(tmp_path, 57, ObservationSpace())
    heuristic = Code(name="heuristic", config={"version": HEURISTIC_VERSION})
    matches = [
        Match(
            players=(checkpoint_player(checkpoint), heuristic),
            games=4,
            config={"deal": i},
        )
        for i in (1, 2)
    ]
    matchup = _allies_lessons_matchup()
    error = OSError("cannot retain replay evidence")
    release = Event()
    finished = Event()
    finalize = vector_runner.finalize_match

    def spec_for(match: Match) -> PairingSpec:
        return PairingSpec(
            matchup=matchup,
            deal=int(match.config["deal"]),
            matchup_mode="cross",
            game_seconds=60,
            max_commands=1,
            arena="fixture-replay-close",
        )

    replaying = Event()
    closing_pool = Event()
    pool_class = vector_runner.ThreadPoolExecutor

    class ObservedPool(pool_class):
        def shutdown(self, wait: bool = True, *, cancel_futures: bool = False) -> None:
            closing_pool.set()
            super().shutdown(wait=wait, cancel_futures=cancel_futures)

    def finalize_one(active_match: vector_runner.ActiveMatch) -> Result:
        if active_match.match == matches[0]:
            raise error
        replaying.set()
        assert release.wait(timeout=10), "replay was never released"
        result = finalize(active_match)
        finished.set()
        return result

    def release_on_close() -> None:
        if closing_pool.wait(timeout=10):
            release.set()

    monkeypatch.setattr(vector_runner, "ThreadPoolExecutor", ObservedPool)
    monkeypatch.setattr(vector_runner, "finalize_match", finalize_one)
    releaser = Thread(target=release_on_close)
    releaser.start()
    try:
        with closing(
            play_pairings(
                [(match, spec_for(match)) for match in matches],
                policies=PolicyCache(
                    lambda ref, precision: stub_evaluator(
                        ref, precision, uniform_logits
                    )
                ),
                slots=8,
                output_dir=tmp_path,
            )
        ) as stream:
            assert next(stream) == (matches[0], error)
            assert replaying.wait(timeout=10)
            assert not finished.is_set()
    finally:
        release.set()
        releaser.join(timeout=10)
    assert finished.is_set()


@pytest.mark.parametrize(
    ("action_limits", "capacities"), [([64], [4]), ([64, 64], [8]), ([64, 32], [8, 4])]
)
def test_vector_sizes_to_remaining_games(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    action_limits: list[int],
    capacities: list[int],
) -> None:
    refs = {
        limit: _fixture_checkpoint(
            tmp_path, limit, ObservationSpace(ObservationConfig(max_actions=limit))
        )
        for limit in set(action_limits)
    }
    heuristic = Code(name="heuristic", config={"version": HEURISTIC_VERSION})
    matches = [
        Match(
            players=(checkpoint_player(refs[limit]), heuristic),
            games=4,
            config={"deal": deal},
        )
        for deal, limit in enumerate(action_limits)
    ]
    slot_counts: list[int] = []
    open_vector = vector_runner.open_vector

    def observe_open(
        num_envs: int, space: vector_runner.GamePolicyInput
    ) -> tuple[RecordedVectorEnv, dict[str, np.ndarray]]:
        slot_counts.append(num_envs)
        return open_vector(num_envs, space)

    monkeypatch.setattr(vector_runner, "open_vector", observe_open)
    matchup = _allies_lessons_matchup()

    def spec_for(match: Match) -> PairingSpec:
        return PairingSpec(
            matchup=matchup,
            deal=int(match.config["deal"]),
            matchup_mode="cross",
            game_seconds=60,
            max_commands=1,
            arena="fixture-assignment-size",
        )

    settled = play_local(matches, spec_for, slots=64, output_dir=tmp_path)
    assert {match.key for match, result in settled if isinstance(result, Result)} == {
        match.key for match in matches
    }
    assert slot_counts == capacities


def test_vector_runner_bounds_deferred_layouts_before_play(
    tmp_path: Path,
    cpu_eval: None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    checkpoint = _fixture_checkpoint(tmp_path, 51, ObservationSpace())
    different_layout = _fixture_checkpoint(
        tmp_path, 52, ObservationSpace(ObservationConfig(max_actions=32))
    )
    heuristic = Code(name="heuristic", config={"version": HEURISTIC_VERSION})
    matches = [
        Match(
            players=(checkpoint_player(ref), heuristic),
            games=4,
            config={"deal": deal},
        )
        for deal, ref in enumerate([checkpoint, *([different_layout] * 6)])
    ]

    admitted = 0
    admit = vector_runner.admit_active_match

    def count_admission(*args: Any, **kwargs: Any) -> Any:
        nonlocal admitted
        admitted += 1
        return admit(*args, **kwargs)

    monkeypatch.setattr(vector_runner, "admit_active_match", count_admission)
    matchup = _allies_lessons_matchup()

    def spec_for(match: Match) -> PairingSpec:
        return PairingSpec(
            matchup=matchup,
            deal=int(match.config["deal"]),
            matchup_mode="cross",
            game_seconds=60,
            max_commands=1,
            arena="fixture-layouts",
        )

    settled = []
    for match, outcome in play_pairings(
        [(match, spec_for(match)) for match in matches],
        policies=PolicyCache(
            lambda ref, precision: stub_evaluator(ref, precision, uniform_logits)
        ),
        slots=5,
        replay_workers=1,
        output_dir=tmp_path,
    ):
        assert isinstance(outcome, Result), outcome
        settled.append((match.key, admitted))

    assert settled[0] == (matches[0].key, 6)
    assert {key for key, _ in settled} == {match.key for match in matches}


@pytest.mark.parametrize(
    ("slots", "fail_last_opening"), [(1, False), (1, True), (4, False)]
)
def test_vector_runner_reuses_idle_vector_after_waiting_for_replay(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    cpu_eval: None,
    slots: int,
    fail_last_opening: bool,
) -> None:
    ref = _fixture_checkpoint(tmp_path, 19, ObservationSpace())
    heuristic = Code(name="heuristic", config={"version": HEURISTIC_VERSION})
    matches = [
        Match(players=(checkpoint_player(ref), heuristic), games=4, config={"deal": i})
        for i in (10, 11)
    ]
    release = Event()
    finalize = vector_runner.finalize_match
    open_vector = vector_runner.open_vector
    load_slots = RecordedVectorEnv.load_slots_into_buffers
    opened = []
    loads = 0

    def load_with_optional_opening_failure(
        vector: RecordedVectorEnv,
        requests: Sequence[managym.SlotLoad],
        *,
        isolated: bool = False,
    ) -> list[managym.SlotLoadResult]:
        nonlocal loads
        loads += 1
        if fail_last_opening and loads == 3:
            native = vector.native

            class FailedOpeningReceipt:
                def __getattr__(self, name: str) -> Any:
                    return getattr(native, name)

                def get_last_info(self) -> list[dict[str, object]]:
                    if loads != 3:
                        return native.get_last_info()
                    return [
                        {
                            "game_error": "stalled opening",
                            "game_error_class": "AgentError",
                        }
                    ]

                def current_agent_indices(self) -> list[int]:
                    return [-1] if loads == 3 else native.current_agent_indices()

            monkeypatch.setattr(vector, "native", FailedOpeningReceipt())
        return load_slots(vector, requests, isolated=isolated)

    def observe_open(
        num_envs: int, space: vector_runner.GamePolicyInput
    ) -> tuple[RecordedVectorEnv, dict[str, np.ndarray]]:
        vector, buffers = open_vector(num_envs, space)
        opened.append(vector)
        return vector, buffers

    def spec_for(match: Match) -> PairingSpec:
        return PairingSpec(
            matchup=_allies_lessons_matchup(),
            deal=int(match.config["deal"]),
            matchup_mode="cross",
            game_seconds=60,
            max_commands=1,
            arena="fixture-replay-capacity",
        )

    wait = vector_runner.wait
    waits = 0

    def observe_wait(futures: Any, *, return_when: str) -> Any:
        nonlocal waits
        if waits == 0:
            assert len(opened) == 1 and not opened[0]._closed
            assert loads == (3 if slots == 1 else 0)
            release.set()
        waits += 1
        return wait(futures, return_when=return_when)

    def hold_first(active_match: vector_runner.ActiveMatch) -> Result:
        if active_match.match == matches[0]:
            assert release.wait(timeout=10), "first replay was never released"
        return finalize(active_match)

    monkeypatch.setattr(vector_runner, "open_vector", observe_open)
    monkeypatch.setattr(vector_runner, "finalize_match", hold_first)
    monkeypatch.setattr(vector_runner, "wait", observe_wait)
    monkeypatch.setattr(
        RecordedVectorEnv,
        "load_slots_into_buffers",
        load_with_optional_opening_failure,
    )
    results = play_local(matches, spec_for, slots=slots, output_dir=tmp_path)
    assert waits > 0
    assert len(results) == 2 and all(
        isinstance(result, Result) for _, result in results
    )
    assert len(opened) == 1 and opened[0]._closed


def test_vector_runner_combines_row_limits_and_keeps_seat_mana(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    cpu_eval: None,
) -> None:
    manual = ObservationSpace(ObservationConfig(max_facts=2048))
    auto = ObservationSpace(ObservationConfig(mana_payment="auto", max_facts=512))
    manual_player = checkpoint_player(_fixture_checkpoint(tmp_path, 61, manual))
    auto_player = checkpoint_player(_fixture_checkpoint(tmp_path, 62, auto))
    heuristic = Code(name="heuristic", config={"version": HEURISTIC_VERSION})
    first = Match(players=(manual_player, heuristic), games=4, config={"deal": 1})
    compatible = Match(
        players=(auto_player, manual_player), games=4, config={"deal": 2}
    )
    incompatible: dict[str, Match] = {}
    for deal, (field, value) in enumerate(
        (
            ("action_overflow", "first-legal"),
            ("max_actions", 64),
            ("max_stack_objects", 128),
        ),
        start=3,
    ):
        space = ObservationSpace(manual.config.model_copy(update={field: value}))
        player = checkpoint_player(_fixture_checkpoint(tmp_path, 60 + deal, space))
        incompatible[field] = Match(
            players=(player, manual_player), games=4, config={"deal": deal}
        )

    open_vector = vector_runner.open_vector
    opened: list[ObservationSpace] = []

    def observe_open(
        num_envs: int, space: vector_runner.GamePolicyInput
    ) -> tuple[RecordedVectorEnv, dict[str, np.ndarray]]:
        assert space.v11 is not None
        opened.append(space.v11)
        return open_vector(num_envs, space)

    monkeypatch.setattr(vector_runner, "open_vector", observe_open)
    matchup = _allies_lessons_matchup()
    outcomes = {
        match.key: outcome
        for match, outcome in play_local(
            [first, compatible, *incompatible.values()],
            lambda match: PairingSpec(
                matchup=matchup,
                deal=int(match.config["deal"]),
                matchup_mode="cross",
                game_seconds=60,
                max_commands=1,
                arena="fixture-layout-compatibility",
            ),
            slots=4,
            output_dir=tmp_path,
            policies=PolicyCache(load_with_precision),
        )
    }
    assert isinstance(outcomes[first.key], Result)
    assert isinstance(outcomes[compatible.key], Result)
    for field, match in incompatible.items():
        error = outcomes[match.key]
        assert isinstance(error, ValueError)
        assert str(error) == f"players have different observation layouts ({field})"
    assert len(opened) == 1 and opened[0].config == manual.config
    games = read_trace(
        tmp_path / "arena" / compatible.key / "games" / "candidate__opponent.jsonl"
    )
    assert len(games) == 4
    for game in games:
        assert game["observation_hypers"]["max_facts"] == 2048
        assert game["match_hypers"]["mana_payment"] == [
            "auto" if player == "candidate" else "manual"
            for player in game["seat_players"]
        ]


def test_vector_runner_drains_checkpoint_failures_before_backfill(
    tmp_path: Path,
    cpu_eval: None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    slots = 9
    space = ObservationSpace()
    other_space = ObservationSpace(ObservationConfig(action_overflow="first-legal"))
    broken_ref = _fixture_checkpoint(tmp_path, 61, space)
    healthy_ref = _fixture_checkpoint(tmp_path, 62, space)
    deferred_ref = _fixture_checkpoint(tmp_path, 63, other_space)
    failed_player = checkpoint_player(broken_ref)
    healthy_player = checkpoint_player(healthy_ref)
    deferred_player = checkpoint_player(deferred_ref)
    heuristic = Code(name="heuristic", config={"version": HEURISTIC_VERSION})
    error = RuntimeError("checkpoint unavailable")
    broken_calls = 0

    def broken(batch: Prepared[np.ndarray]) -> np.ndarray:
        nonlocal broken_calls
        broken_calls += 1
        raise error

    # The second broken deal has one seated leg and three queued. The
    # unrelated layout leaves one more grant available when the forward fails.
    live_failures = [
        Match(players=(failed_player, heuristic), games=4, config={"deal": deal})
        for deal in range(2)
    ]
    deferred_matches = [
        Match(players=(deferred_player, heuristic), games=4, config={"deal": deal})
        for deal in range(2, slots + 1)
    ]
    healthy_match = Match(
        players=(healthy_player, heuristic), games=4, config={"deal": slots + 1}
    )
    replacement = Match(
        players=(healthy_player, heuristic), games=4, config={"deal": slots + 2}
    )
    failed_keys = {match.key for match in live_failures}
    delivered_errors: set[str] = set()

    matches = [*live_failures, healthy_match, replacement, *deferred_matches]

    admit = vector_runner.admit_active_match

    def observe_admission(match: Match, *args: Any, **kwargs: Any) -> Any:
        if match == replacement:
            assert delivered_errors == failed_keys
        return admit(match, *args, **kwargs)

    monkeypatch.setattr(vector_runner, "admit_active_match", observe_admission)
    policies = PolicyCache(
        lambda ref, precision: stub_evaluator(
            ref, precision, broken if ref.key == broken_ref.key else uniform_logits
        )
    )
    matchup = _allies_lessons_matchup()

    def spec_for(match: Match) -> PairingSpec:
        return PairingSpec(
            matchup=matchup,
            deal=int(match.config["deal"]),
            matchup_mode="cross",
            game_seconds=60,
            max_commands=10_000 if match == healthy_match else 1,
            arena="fixture-failure-backlog",
        )

    settled: dict[str, Result | Exception] = {}
    for match, outcome in play_pairings(
        [(match, spec_for(match)) for match in matches],
        policies=policies,
        slots=slots,
        output_dir=tmp_path,
    ):
        assert match.key not in settled
        settled[match.key] = outcome
        if isinstance(outcome, ForwardError):
            assert outcome.checkpoint == broken_ref.key
            delivered_errors.add(match.key)

    assert broken_calls == 1
    assert delivered_errors == failed_keys
    healthy_keys = {
        match.key for match in [*deferred_matches, healthy_match, replacement]
    }
    assert {key for key, outcome in settled.items() if isinstance(outcome, Result)} == (
        healthy_keys
    )
    retained = tmp_path / "arena" / healthy_match.key
    games = read_trace(retained / "games" / "candidate__opponent.jsonl")
    assert len(games) == 4
    assert all(game["terminated"] and game["failure"] is None for game in games)
    assert json.loads((retained / "replay.json").read_bytes())["passed"] is True
