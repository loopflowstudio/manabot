"""Authored paired deals preserve disclosure and distinct blanked checkpoint players."""

from collections.abc import Iterator
from dataclasses import replace
import hashlib
from pathlib import Path
from typing import Literal

from etude.checkpoints import CheckpointRef
from etude.eval.query import compare
from etude.eval.records import (
    Benchmark,
    CheckpointPlayer,
    Code,
    Environment,
    Match,
    Seating,
    checkpoint_player,
)
from etude.eval.result import Result
from etude.eval.tournament import evaluating
from etude.records import ArtifactRef
import pytest
import torch

from experiments import mana_taps, native_heuristic_v4, tla_frontier
from manabot.backends.torch.checkpoint import save_checkpoint, save_scene_policy
from manabot.backends.torch.policy import ActorCritic
from manabot.backends.torch.scene_policy import ScenePolicy
from manabot.env.decision_settings import DecisionSettings
from manabot.env.match import Match as EnvMatch
from manabot.env.observation import ObservationSpace
from manabot.eval import agents, pairing
from manabot.eval.agents import blank_decision_memory
from manabot.eval.batch_play import play_deals
from manabot.eval.behaviour import Play, PlayCounts, checkpoint_counts
from manabot.eval.card_query import CardSelection, audit, card_data, card_db
from manabot.infra.config import ModelConfig, ObservationConfig
from manabot.infra.identity import file_sha256
from manabot.scene.rows import SceneSpace
from manabot.sim.card_evidence import EvidenceRef, encode_evidence, read_evidence
from manabot.sim.heuristic import HEURISTIC_VERSION, heuristic_source_paths
from manabot.sim.matchup import AuthoredMatchup, DeckMatchup
from manabot.sim.replay import verify_record
import managym
from managym.recording import GameRecord
from managym.statistics import Reduction
from tests.fixtures.observation_rows import observation_arrays


@pytest.fixture
def cpu_threads() -> Iterator[None]:
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def fixture_checkpoint(
    directory: Path,
    seed: int,
    space: ObservationSpace,
    *,
    memory: Literal["none", "gru"] = "none",
    setup: managym.GameSetup | None = None,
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
    path = directory / f"{seed}.safetensors"
    save_checkpoint(model, space, path, player_configs=setup)
    return CheckpointRef(
        experiment="fixture",
        job="pairing",
        seed=seed,
        name=f"fixture-{seed}",
        at={"updates": 0},
        artifact=ArtifactRef(
            uri=path.as_uri(), sha256=file_sha256(path), size_bytes=path.stat().st_size
        ),
    )


def fixture_scene_checkpoint(
    directory: Path, observation: ObservationConfig, *, card_frames: bool = False
) -> CheckpointRef:
    path = directory / "scene.safetensors"
    space = SceneSpace(DecisionSettings.from_config(observation), card_frames)
    save_scene_policy(
        ScenePolicy(16, 2, depth=1, space=space, card_frames=card_frames),
        space,
        path,
        player_configs=None,
        extra=None,
    )
    return CheckpointRef(
        experiment="fixture",
        job="scene",
        seed=19,
        name="fixture-19",
        artifact=ArtifactRef(
            uri=path.as_uri(), sha256=file_sha256(path), size_bytes=path.stat().st_size
        ),
    )


def test_frontier_pairing_spec_holds_the_frozen_schedule() -> None:
    protocol = tla_frontier.PROTOCOL
    pair = protocol.pairs[0]
    heuristic = tla_frontier.trophy_heuristic(HEURISTIC_VERSION)
    other = tla_frontier.trophy_heuristic(HEURISTIC_VERSION)
    spec = tla_frontier.pairing_spec(
        Match(players=(other, heuristic), config=pair, games=4)
    )
    assert spec.deal == pair.deal and spec.legs == 4
    assert spec.matchup == tla_frontier.deck_matchup(
        tla_frontier.corpus(), protocol, pair
    )
    off_schedule = pair.model_copy(update={"deal": pair.deal + 1})
    with pytest.raises(ValueError, match="frozen schedule"):
        tla_frontier.pairing_spec(
            Match(players=(other, heuristic), config=off_schedule, games=4)
        )
    with pytest.raises(ValueError, match="heuristic support"):
        tla_frontier.pairing_spec(
            Match(
                players=(other, tla_frontier.trophy_heuristic(None)),
                config=pair,
                games=4,
            )
        )


def test_frontier_plays_scene_against_v11_checkpoints(
    tmp_path: Path, cpu_threads: None
) -> None:
    observation = tla_frontier.OBSERVATION
    scene = fixture_scene_checkpoint(tmp_path, observation)
    v11 = fixture_checkpoint(tmp_path, 20, ObservationSpace(observation))
    match = Match(
        players=(checkpoint_player(scene), checkpoint_player(v11)),
        config=tla_frontier.PROTOCOL.pairs[0],
        games=4,
    )
    result = play_deal(match, tla_frontier.pairing_spec(match))
    plays = result.tables["plays"]
    assert len(plays) == 8
    assert all(row["valid"] for row in plays), [row["failure"] for row in plays]


def test_retained_records_feed_spot_checks_and_behaviour(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, cpu_threads: None
) -> None:
    monkeypatch.setenv("ETUDE_OUTPUT_DIR", str(tmp_path / "out"))
    checkpoint = fixture_checkpoint(
        tmp_path, 21, ObservationSpace(tla_frontier.OBSERVATION)
    )
    match = Match(
        players=(
            checkpoint_player(checkpoint),
            tla_frontier.trophy_heuristic(HEURISTIC_VERSION),
        ),
        config=tla_frontier.PROTOCOL.pairs[0],
        games=1,
        index=0,
    )
    spec = replace(tla_frontier.pairing_spec(match), keep_game_logs=True)
    monkeypatch.setattr(mana_taps, "pairing_spec", lambda _: spec)
    results: list[object] = []
    play_deals(
        [match],
        lambda _, result: results.append(result),
        mana_taps.pairing_spec,
        policies=agents.resident_policies("cpu"),
    )
    [result] = results
    assert isinstance(result, Result)
    checked = mana_taps.with_spot_checks(match, result)
    spots = checked.tables["mana_spot_checks"]
    assert sorted((row["game"], row["game_seat"]) for row in spots) == [
        (leg, seat) for leg in range(4) for seat in (0, 1)
    ]
    assert len(checked.blobs) == len(result.blobs) + 4
    assert {row["replay_sha256"] for row in spots} == {
        hashlib.sha256(blob).hexdigest() for blob in checked.blobs[-4:]
    }
    directory = pairing.leg_directory(match, tmp_path / "out")
    counts = native_heuristic_v4.retained_counts(directory, spec)
    assert [tuple(row.seat for row in pair) for pair in counts] == [(0, 1)] * 4


def play_deal(match: Match, spec: pairing.PairingSpec) -> Result:
    """Play one deal through the vector runner and return its Etude result."""
    results: list[Result | Exception] = []
    play_deals(
        [match],
        lambda _, result: results.append(result),
        lambda _: spec,
        policies=agents.resident_policies("cpu"),
    )
    [result] = results
    if isinstance(result, Exception):
        raise result
    return result


@pytest.mark.parametrize(
    "disclosure,blank,world",
    [
        ("open", False, None),
        ("closed", False, None),
        ("open", True, None),
        ("closed", False, managym.WORLD_SETUP),
    ],
)
def test_pairing_plays_native_disclosure_and_blanked_checkpoint(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    cpu_threads: None,
    disclosure: Literal["open", "closed"],
    blank: bool,
    world: Literal["world"] | None,
) -> None:
    """A world matchup admits world-bound checkpoints, as trained recipes write them."""
    # Vanilla decks exercise disclosure, checkpoint identity and all four legs
    # with bounded decision histories for the recurrent test policies.
    matchup = AuthoredMatchup(
        pack_key="mtg122-complexity-v1",
        role_a="l1_swift",
        role_b="l1_heavy",
        decklists=disclosure,
        world=world,
    )
    space = ObservationSpace(
        ObservationConfig(
            max_decision_records=512,
            max_decision_reference_details=16384,
            max_decision_references=256,
            max_decision_members=8192,
        )
    )
    setup = None if world else EnvMatch(matchup.match()).to_rust()
    candidate = checkpoint_player(
        fixture_checkpoint(tmp_path, 19, space, memory="gru", setup=setup)
    )
    if blank:
        opponent = candidate.model_copy(
            update={"config": {"blank_decision_memory": True}}
        )
    else:
        opponent = checkpoint_player(
            fixture_checkpoint(tmp_path, 20, space, memory="gru", setup=setup)
        )
    assert candidate.key != opponent.key
    match = Match(players=(candidate, opponent), games=4)
    monkeypatch.setenv("ETUDE_OUTPUT_DIR", str(tmp_path))
    # Deal 1 bounds each recurrent policy's history to under 300 decisions per leg.
    spec = pairing.PairingSpec(matchup, 1, "cross", 60, "fixture-pairing")
    inputs = pairing.admit_pairing(match, spec)
    assert (inputs["candidate"].sha256 == inputs["opponent"].sha256) == blank
    # Seeds follow the deal and role, never the players' precision.
    reduced = replace(spec, precision="bf16")
    assert [leg.player_seeds for leg in pairing.pairing_legs(match, spec)] == [
        leg.player_seeds for leg in pairing.pairing_legs(match, reduced)
    ]
    result = play_deal(match, spec)
    env = managym.Env(seed=123)
    env.reset(EnvMatch(matchup.match()).to_rust())
    decklists = observation_arrays(space, env.observation_for_player(0))["decklists"]
    assert decklists[0].any()
    assert bool(decklists[1].any()) == (disclosure == "open")

    rows = result.tables["plays"]
    assert "behaviour" not in result.tables
    assert len(rows) == 8
    assert {row["decklists"] for row in rows} == {disclosure}
    assert {row["game"] for row in rows} == set(range(4))
    assert all(row["valid"] for row in rows)
    for game in range(4):
        assert sum(float(row["score"]) for row in rows if row["game"] == game) == 1.0
    # Valid legs leave nothing on disk.
    assert not (tmp_path / "arena").exists()


def test_pairing_plays_a_checkpoint_against_the_heuristic(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, cpu_threads: None
) -> None:
    roles = ("ur_lessons", "gw_allies")
    first, second = (
        managym.authored_deck_setup("ur-lessons-vs-gw-allies", role) for role in roles
    )
    matchup = DeckMatchup(
        population_sha256="a" * 64,
        entries=roles,
        lists=(
            managym.Deck(first.decklist, first.sideboard),
            managym.Deck(second.decklist, second.sideboard),
        ),
    )
    assert "decklists" not in matchup.model_dump()
    closed = matchup.model_copy(update={"decklists": "closed"})
    assert closed.content_suite != matchup.content_suite
    matchup = closed
    assert matchup.match().decklists == "closed"
    ref = fixture_checkpoint(tmp_path, 19, ObservationSpace(ObservationConfig()))
    heuristic = Code(
        name="heuristic",
        source=heuristic_source_paths(),
        config={"max_actions": 64, "version": HEURISTIC_VERSION},
    )
    monkeypatch.setenv("ETUDE_OUTPUT_DIR", str(tmp_path))
    benchmark = Benchmark(
        name="pairing",
        environment=Environment(name="fixture", files="a" * 64),
        seatings=(
            Seating(
                name="fixture", players=(checkpoint_player(ref), heuristic), games=1
            ),
        ),
    )
    track = tmp_path / "track"
    spec = pairing.PairingSpec(matchup, 123, "cross", 60, "fixture-pairing")
    with evaluating(benchmark, experiment="pairing", directory=track) as active:
        [match] = active.matches
        result = play_deal(match, spec)
        active.store(match, result)
    rows = result.tables["plays"]
    assert len(rows) == 8 and all(row["valid"] for row in rows)
    for game in range(4):
        assert sum(float(row["score"]) for row in rows if row["game"] == game) == 1.0
    assert not (tmp_path / "arena").exists()

    # Replay each stored game independently to recount its native-seat play.
    legs = {leg.game: leg for leg in pairing.pairing_legs(match, spec)}
    native: dict[int, tuple[PlayCounts, PlayCounts]] = {}
    for body, play in zip(
        result.blobs,
        [row for row in result.tables["card_plays"] if row["seat"] == 0],
        strict=True,
    ):
        evidence = read_evidence(
            body,
            EvidenceRef(
                path="",
                sha256=str(play["evidence_sha256"]),
                bytes=int(play["evidence_bytes"]),
                game=str(play["game"]),
            ),
        )
        record = GameRecord.model_validate(evidence.trace.data)
        assert record.player_policies is not None
        assert "heuristic:64" in record.player_policies
        reduction = Reduction((Play(),))
        receipt, _ = verify_record(record, failed=False, reduction=reduction)
        assert receipt.passed
        first_row, second_row = reduction.rows[0]
        native[legs[evidence.game].index] = (first_row, second_row)
    behaviour = result.tables["behaviour"]
    assert len(behaviour) == 4
    for leg, row in enumerate(behaviour):
        deck = matchup.decks(leg)[leg % 2]
        opponent_deck = matchup.decks(leg)[1 - leg % 2]
        assert row == {
            **checkpoint_counts(native[leg], leg % 2),
            "game": leg,
            "deck": deck,
            "opponent_deck": opponent_deck,
            "matchup": f"{deck} v {opponent_deck}",
            "on_play": leg % 2 == 0,
            "decklists": "closed",
        }
    with card_db("pairing", track) as db:
        data = card_data(db, CardSelection(experiment="pairing"))
        assert data.games == 8 and data.cards
        assert {row["participant"] for row in result.tables["card_plays"]} == {
            "candidate",
            "opponent",
        }
        checked = audit(db, track, replay=True)
        assert checked.games == len(result.blobs) == 4
        assert checked.problems == ()
        for value, native_value, per in (
            ("lands_played", "lands_played", "land_turns"),
            ("chump_blocks", "blockers_lost_for_nothing", "blockers_committed"),
        ):
            rates = compare(db, table="behaviour", value=value, per=per)
            [rate] = [r for r in rates if r.opponent == (heuristic.key,)]
            assert rate.subject == (match.players[0].key,)
            counted = [native[leg][leg % 2] for leg in range(4)]
            assert rate.value == pytest.approx(
                sum(getattr(row, native_value) for row in counted)
                / sum(getattr(row, per) for row in counted)
            )

    # The replay is the independent check: a corrupted action fails it.
    evidence = read_evidence(
        result.blobs[0],
        EvidenceRef(
            path="",
            sha256=str(result.tables["card_plays"][0]["evidence_sha256"]),
            bytes=int(result.tables["card_plays"][0]["evidence_bytes"]),
            game=str(result.tables["card_plays"][0]["game"]),
        ),
    )
    record = GameRecord.model_validate(evidence.trace.data)
    actions = record.games[0].actions
    actions[len(actions) // 2] = 999
    settled = pairing.settle_leg(legs[evidence.game], record)
    assert not settled.receipt.passed
    assert settled.evidence.outcome == "replay_failed"
    assert settled.score is None and settled.failure == "replay_failed"


def test_stored_pairing_evidence_reads_unchanged() -> None:
    """A blob written before `LegContext` validates and re-encodes byte for byte."""
    body = (Path(__file__).parent / "data" / "pairing_evidence_v1.json.gz").read_bytes()
    reference = EvidenceRef(
        path="",
        sha256=hashlib.sha256(body).hexdigest(),
        bytes=len(body),
        game="fixture-pairing:candidate__opponent:1:2",
    )
    evidence = read_evidence(body, reference)
    context = evidence.trace.context
    assert (context.leg, context.deal_seed, context.winner) == (2, 1, 1)
    assert context.terminated and context.outcome == "win_loss"
    assert encode_evidence(evidence) == (
        body,
        reference.model_copy(update={"path": f"evidence/{reference.sha256}.json.gz"}),
    )


def test_blanking_refuses_ambiguous_values() -> None:
    player = CheckpointPlayer.model_construct(
        name="fixture", config={"blank_decision_memory": "yes"}
    )
    with pytest.raises(ValueError, match="must be a boolean"):
        blank_decision_memory(player)
