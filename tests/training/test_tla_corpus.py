"""Public trophy selection retains events and rejects whole unsupported lists."""

import csv
import gzip
import io
from pathlib import Path
import sys
import tarfile

import pytest

from experiments.tla_corpus import (
    Corpus,
    Source,
    build_corpus,
    build_reskin_name_map,
    main,
)
from manabot.infra.identity import file_sha256


def _source(tmp_path: Path, rows: list[dict[str, str]]) -> tuple[Path, Source]:
    path = tmp_path / "games.csv.gz"
    with gzip.open(path, "wt", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return path, Source(
        retrieved_at="2026-11-03T00:00:00Z",
        etag=None,
        last_modified=None,
        sha256=file_sha256(path),
        bytes=path.stat().st_size,
    )


def _event(event: str, unsupported: str = "", wins: int = 7) -> list[dict[str, str]]:
    return [
        {
            "expansion": "TLA",
            "event_type": "PremierDraft",
            "draft_id": event,
            "draft_time": "2025-11-18",
            "game_time": f"2025-11-19 00:0{n}:00",
            "build_index": str(int(n > 3)),
            "match_number": str(n),
            "game_number": "1",
            "won": "True",
            "deck_Plains": "20" if n <= 3 else "19",
            "deck_Avatar Enthusiasts": "1" if n <= 3 else "2",
            "sideboard_Island": "1",
            "sideboard_Ally Token": str(int(unsupported == "sideboard")),
            "deck_Not A Card": str(int(unsupported == "main")),
        }
        for n in range(1, wins + 1)
    ]


def test_trophies_freeze_final_build_and_whole_deck_admission(tmp_path: Path) -> None:
    # Two separate events may have identical decks; neither event disappears.
    rows = _event("a") + _event("b", "sideboard") + _event("c", "main") + _event("d")
    path, source = _source(tmp_path, rows)
    corpus = build_corpus(path, source, target=4)
    assert len(corpus.trophies) == 4
    assert [t.event_id for t in corpus.eligible] == ["a", "d"]
    assert corpus.scanned_rows == 28 and not corpus.exhausted
    first = corpus.eligible[0]
    assert first.source_id == "TLA:PremierDraft:a:1"
    assert first.deck is not None
    assert first.deck.main == {"Plains": 19, "Avatar Enthusiasts": 2}
    assert first.deck.sideboard == {"Island": 1}
    assert sum(game.won for game in first.games) == 7
    assert all(entry.key is not None for entry in first.decklist.entries)
    assert {entry.key for entry in first.decklist.entries} >= {
        "lea.plains",
        "lea.island",
    }
    assert "1 Ally Token" in corpus.trophies[1].decklist.source
    assert {issue.code for issue in corpus.trophies[1].decklist.issues} == {
        "unsupported"
    }
    assert {issue.code for issue in corpus.trophies[2].decklist.issues} == {"unknown"}
    restored = Corpus.model_validate_json(corpus.model_dump_json())
    assert restored.digest == corpus.digest


def test_target_is_applied_before_admission_without_resampling(tmp_path: Path) -> None:
    path, source = _source(tmp_path, _event("bad", "main") + _event("good"))
    corpus = build_corpus(path, source, target=1)
    assert [t.event_id for t in corpus.trophies] == ["bad"]
    assert corpus.eligible == ()
    assert corpus.scanned_rows == 7


def test_short_source_reports_actual_count_and_incomplete_events(
    tmp_path: Path,
) -> None:
    path, source = _source(tmp_path, _event("a") + _event("partial", wins=6))
    corpus = build_corpus(path, source, target=1000)
    assert len(corpus.trophies) == 1 and corpus.exhausted
    assert corpus.scanned_rows == 13


def test_duplicate_result_cannot_fabricate_a_trophy(tmp_path: Path) -> None:
    rows = _event("a")
    path, source = _source(tmp_path, rows[:3] + [rows[2]] + rows[3:])
    with pytest.raises(ValueError, match="duplicate match"):
        build_corpus(path, source)


def test_source_tampering_fails_before_admission(tmp_path: Path) -> None:
    path, source = _source(tmp_path, _event("a"))
    path.write_bytes(b"changed")
    with pytest.raises(ValueError, match="digest mismatch"):
        build_corpus(path, source)


def test_seven_observed_wins_establish_trophy_despite_missing_loss(
    tmp_path: Path,
) -> None:
    rows = _event("missing-loss")
    for row in rows:
        row["match_number"] = str(int(row["match_number"]) + 1)
    path, source = _source(tmp_path, rows)
    corpus = build_corpus(path, source, target=1)
    assert len(corpus.eligible) == 1
    assert [g.match_number for g in corpus.trophies[0].games] == list(range(2, 9))


def test_seven_wins_after_three_losses_is_not_a_trophy(tmp_path: Path) -> None:
    rows = _event("contradictory")
    losses = [dict(rows[0], match_number=str(n), won="False") for n in range(1, 4)]
    for row in rows:
        row["match_number"] = str(int(row["match_number"]) + 3)
    path, source = _source(tmp_path, losses + rows)
    with pytest.raises(ValueError, match="after 3 recorded losses"):
        build_corpus(path, source)


def test_cli_derives_from_retained_source(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path, source = _source(tmp_path, _event("a"))
    path.with_name("source.json").write_text(source.model_dump_json())
    output = tmp_path / "derived"
    monkeypatch.setattr(
        sys,
        "argv",
        ["tla_corpus", str(output), "--source-dir", str(tmp_path), "--target", "1"],
    )
    main()
    [snapshot] = output.iterdir()
    assert snapshot.name == "corpus.json"
    corpus = Corpus.model_validate_json(snapshot.read_bytes())
    assert corpus.source == source
    assert [t.event_id for t in corpus.trophies] == ["a"]


def test_full_source_checks_later_results_and_selects_final_winning_build(
    tmp_path: Path,
) -> None:
    valid = _event("valid")
    # The seventh match observed need not be the final match played.
    valid[-1].update(match_number="9", build_index="12", deck_Plains="18")
    last_loss = _event("last-loss")
    extra_win = _event("extra-win", wins=8)
    tenth = _event("tenth")
    tenth[-1]["match_number"] = "10"
    rows = (
        extra_win[:7]
        + valid[:5]
        + [valid[-1]]
        + last_loss
        + tenth
        + [valid[5], dict(last_loss[0], match_number="8", won="False"), extra_win[-1]]
    )
    path, source = _source(tmp_path, rows)
    corpus = build_corpus(path, source, target=None)
    assert corpus.selection == "complete-premier-trophies-v1"
    assert corpus.exhausted and corpus.scanned_rows == len(rows)
    [trophy] = corpus.trophies
    assert trophy.source_id == "TLA:PremierDraft:valid:12"
    assert trophy.deck is not None and trophy.deck.main["Plains"] == 18
    assert [game.match_number for game in trophy.games] == [1, 2, 3, 4, 5, 6, 9]
    first = build_corpus(path, source, target=1)
    assert first.selection == "first-observed-trophies-v1"
    assert [t.event_id for t in first.trophies] == ["extra-win"]


def test_build_corpus_accepts_fdn_expansion(tmp_path: Path) -> None:
    rows = [
        {
            "expansion": "FDN",
            "event_type": "PremierDraft",
            "draft_id": "fdn-a",
            "draft_time": "2024-11-18",
            "game_time": f"2024-11-19 00:0{n}:00",
            "build_index": "0",
            "match_number": str(n),
            "game_number": "1",
            "won": "True",
            "deck_Plains": "17",
            "deck_Llanowar Elves": "4",
            "sideboard_Island": "1",
        }
        for n in range(1, 8)
    ]
    path, source = _source(tmp_path, rows)
    corpus = build_corpus(path, source, target=None, expansion="FDN")
    assert len(corpus.eligible) == 1
    assert corpus.eligible[0].deck is not None
    assert corpus.eligible[0].deck.main == {"Plains": 17, "Llanowar Elves": 4}
    assert corpus.eligible[0].deck.sideboard == {"Island": 1}


def test_build_corpus_accepts_tar_gz_without_match_number(tmp_path: Path) -> None:
    rows = [
        {
            "expansion": "VOW",
            "event_type": "PremierDraft",
            "draft_id": "vow-a",
            "draft_time": "2021-12-08 21:22:04",
            "build_index": "0" if n < 7 else "1",
            "game_number": "1",
            "won": "False" if n == 3 else "True",
            "deck_Plains": "17" if n < 7 else "16",
            "deck_Abrade": "3" if n < 7 else "4",
            "sideboard_Mountain": "1",
        }
        for n in range(1, 9)
    ]
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
    payload = buf.getvalue().encode("utf-8")
    path = tmp_path / "games.csv.gz"
    with tarfile.open(path, "w:gz") as archive:
        info = tarfile.TarInfo(name="game_data_public.VOW.PremierDraft.csv")
        info.size = len(payload)
        archive.addfile(info, io.BytesIO(payload))
    source = Source(
        retrieved_at="2026-12-04T00:00:00Z",
        etag=None,
        last_modified=None,
        sha256=file_sha256(path),
        bytes=path.stat().st_size,
    )
    corpus = build_corpus(path, source, target=None, expansion="VOW")
    assert len(corpus.eligible) == 1
    trophy = corpus.eligible[0]
    assert trophy.deck is not None
    assert trophy.deck.main == {"Plains": 16, "Abrade": 4}
    assert trophy.deck.sideboard == {"Mountain": 1}
    assert [game.match_number for game in trophy.games] == list(range(1, 9))
    assert all(game.game_time == "" for game in trophy.games)


def test_pick_two_trophy_is_four_wins_within_five_matches(tmp_path: Path) -> None:
    def event(name: str, results: str) -> list[dict[str, str]]:
        return [
            dict(
                _event(name)[0],
                event_type="PickTwoDraft",
                match_number=str(n),
                won=str(result == "W"),
            )
            for n, result in enumerate(results, 1)
        ]

    rows = event("clean", "WLWWW") + event("late", "LLWWWW") + event("short", "WWW")
    path, source = _source(tmp_path, rows)
    corpus = build_corpus(path, source, target=None, event_type="PickTwoDraft")
    assert corpus.selection == "complete-pick-two-trophies-v1"
    assert [t.event_id for t in corpus.trophies] == ["clean"]
    with pytest.raises(ValueError, match="unexpected population"):
        build_corpus(path, source, target=None)


@pytest.mark.parametrize("order", [(1, 2), (2, 1)])
def test_rematched_match_counts_its_highest_game(
    tmp_path: Path, order: tuple[int, int]
) -> None:
    rows = _event("a")
    games = {
        1: dict(rows[6], won="False", deck_Plains="18"),
        2: dict(rows[6], game_number="2"),
    }
    rows[6:] = [games[n] for n in order]
    path, source = _source(tmp_path, rows)
    [trophy] = build_corpus(path, source, target=None).trophies
    assert [g.match_number for g in trophy.games] == list(range(1, 8))
    assert trophy.games[-1].row == 7 + order.index(2)
    assert trophy.deck is not None and trophy.deck.main["Plains"] == 19
    path, source = _source(tmp_path, rows + [games[2]])
    with pytest.raises(ValueError, match="duplicate match"):
        build_corpus(path, source, target=None)


def test_cli_applies_the_retained_name_map(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    rows = [dict(row, **{"deck_Not A Card": "1"}) for row in _event("a")]
    path, source = _source(tmp_path, rows)
    path.with_name("source.json").write_text(source.model_dump_json())
    path.with_name("name_map.json").write_text('{"Not A Card": "Llanowar Elves"}')
    output = tmp_path / "derived"
    monkeypatch.setattr(
        sys,
        "argv",
        ["tla_corpus", str(output), "--source-dir", str(tmp_path), "--all-trophies"],
    )
    main()
    corpus = Corpus.model_validate_json((output / "corpus.json").read_bytes())
    [trophy] = corpus.eligible
    assert trophy.deck is not None and trophy.deck.main["Llanowar Elves"] == 1


@pytest.mark.parametrize(
    ("name_map", "error"),
    [({"Not A Card": "Plains"}, "merges"), ({"Absent": "Plains"}, "not source")],
)
def test_name_map_must_match_the_source_header(
    tmp_path: Path, name_map: dict[str, str], error: str
) -> None:
    path, source = _source(tmp_path, _event("a"))
    with pytest.raises(ValueError, match=error):
        build_corpus(path, source, name_map=name_map)


def test_reskin_name_map_uses_front_faces_and_rejects_unknown_cards() -> None:
    cards = [
        {"name": "Agent Venom", "printed_name": "Rhilex", "oracle_id": "a"},
        {
            "name": "Eddie Brock // Venom",
            "card_faces": [{"printed_name": "Viggo"}, {"printed_name": "End"}],
            "oracle_id": "b",
        },
        {"name": "City Pigeon", "oracle_id": "c"},
    ]
    names = {"a": "Agent Venom", "b": "Eddie Brock", "c": "City Pigeon"}
    assert build_reskin_name_map(cards, names) == {
        "Rhilex": "Agent Venom",
        "Viggo": "Eddie Brock",
    }
    with pytest.raises(ValueError, match="not in the catalog"):
        build_reskin_name_map(cards, {})
