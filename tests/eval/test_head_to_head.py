"""Standalone matchups seat checkpoints and code players, and resume by deal."""

from dataclasses import replace
from pathlib import Path

from etude.eval.query import statsdb
from etude.eval.records import Code, Match
from etude.eval.result import Emit, Result
from etude.eval.tournament import evaluating
import pytest

from manabot.env.match import Match as EnvMatch
from manabot.env.observation import ObservationSpace
from manabot.eval import head_to_head as h2h
from manabot.infra.config import ObservationConfig
from manabot.sim.matchup import DeckMatchup
import managym
from tests.eval.test_pairing_play import cpu_threads, fixture_checkpoint

__all__ = ["cpu_threads"]


# Short libraries bound live checkpoint play even when neither policy presses an advantage.
SHORT_MATCHUP = DeckMatchup(
    population_sha256="a" * 64,
    entries=("red", "green"),
    lists=(
        managym.Deck({"Mountain": 6, "Lightning Bolt": 4}),
        managym.Deck({"Forest": 6, "Llanowar Elves": 4}),
    ),
)


def deliveries(out: Path) -> int:
    with statsdb(h2h.EXPERIMENT, out) as db:
        (count,) = db.execute("select count(*) from matches").fetchone()
    return int(count)


def test_checkpoints_against_random_resume_without_replaying(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, cpu_threads: None
) -> None:
    monkeypatch.setenv("MANABOT_EVAL_DEVICE", "cpu")
    space = ObservationSpace(ObservationConfig())
    candidates = [
        h2h.local_player(tmp_path / f"{seed}.safetensors")
        for seed in (3, 4)
        if fixture_checkpoint(tmp_path, seed, space)
    ]
    out = tmp_path / "h2h"
    random = Code(name="random")
    scores = h2h.head_to_head(
        out, candidates, random, (11, 12), SHORT_MATCHUP, workers=1
    )
    assert sorted((s.candidate.name, s.deal) for s in scores) == sorted(
        (c.name, d) for c in candidates for d in (11, 12)
    )
    assert all(len(s.legs) == 4 and set(s.legs) <= {0.0, 0.5, 1.0} for s in scores)
    assert deliveries(out) == 4

    again = h2h.head_to_head(
        out, candidates, random, (11, 12, 13), SHORT_MATCHUP, workers=1
    )
    # Only the new deal is played; the stored deals come back unchanged.
    assert deliveries(out) == 6
    assert all(score in again for score in scores) and len(again) == 6


def test_code_players_play_mirrors_from_the_cli(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    out = tmp_path / "cli"
    status = h2h.main(
        [
            "--candidate",
            "scripted_greedy",
            "--opponent",
            "random",
            "--deal-seed",
            "5",
            "--include-mirrors",
            "--out",
            str(out),
        ]
    )
    assert status == 0
    assert "scripted_greedy: 1/1 deals" in capsys.readouterr().out
    [score] = h2h.head_to_head(
        out, [Code(name="scripted_greedy")], Code(name="random"), (5,), mirrors=True
    )
    assert len(score.legs) == 8


def test_a_checkpoint_bound_to_its_decks_plays_mirrors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, cpu_threads: None
) -> None:
    # A trained checkpoint records its exact two decks; mirror legs repeat one.
    monkeypatch.setenv("MANABOT_EVAL_DEVICE", "cpu")
    setup = EnvMatch(SHORT_MATCHUP.match()).to_rust()
    fixture_checkpoint(tmp_path, 6, ObservationSpace(ObservationConfig()), setup=setup)
    candidate = h2h.local_player(tmp_path / "6.safetensors")
    [score] = h2h.head_to_head(
        tmp_path / "h2h",
        [candidate],
        Code(name="random"),
        (7,),
        SHORT_MATCHUP,
        mirrors=True,
    )
    assert len(score.legs) == 8


def test_a_deal_with_an_invalid_leg_is_played_again(tmp_path: Path) -> None:
    out = tmp_path / "retry"
    greedy, random = Code(name="scripted_greedy"), Code(name="random")
    (match,) = h2h.deal_matches(
        [greedy], random, (9,), h2h.DEFAULT_MATCHUP, game_seconds=60
    )

    def invalidate_leg_one(store: Emit) -> Emit:
        def emit(played: Match, result: Result | Exception) -> None:
            assert isinstance(result, Result)
            plays = [
                {**row, "score": None, "valid": False, "failure": "timeout"}
                if row["game"] == 1
                else row
                for row in result.tables["plays"]
            ]
            store(played, replace(result, tables={**result.tables, "plays": plays}))

        return emit

    with evaluating(
        h2h.environment("float32"),
        experiment=h2h.EXPERIMENT,
        matches=(match,),
        directory=out,
    ) as active:
        h2h.play_batch([match], invalidate_leg_one(active.store))
    assert deliveries(out) == 1

    [score] = h2h.head_to_head(out, [greedy], random, (9,), game_seconds=60)
    assert score.deal == 9 and len(score.legs) == 4
    assert deliveries(out) == 2
