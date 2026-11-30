"""Run the coverage source from a retained article and an extractor receipt."""

from collections import Counter
import hashlib
import json
from pathlib import Path
import sys
from urllib.error import HTTPError

from pytest import MonkeyPatch

from manabot.tactics.ingest import coverage, source_cache
from manabot.tactics.ingest.__main__ import main
from manabot.tactics.ingest.coverage import FeatureMatch, RequestPace
from manabot.tactics.ingest.coverage_html import read_coverage_html

FIXTURES = Path(__file__).with_name("fixtures")


def test_cached_coverage_cli_keeps_prose_and_invalid_game_evidence(
    tmp_path: Path, monkeypatch: MonkeyPatch
) -> None:
    match = FeatureMatch(
        "fixture", "https://web.archive.org/example", ("Alice Example", "Bob Example")
    )
    monkeypatch.setattr(coverage, "MATCHES", (match,))

    def uncached(*args: object, **kwargs: object) -> None:
        raise AssertionError("cached run attempted network access or model extraction")

    monkeypatch.setattr(source_cache, "urlopen", uncached)
    monkeypatch.setattr(coverage.subprocess, "run", uncached)
    cache = tmp_path / "cache" / "coverage"
    raw = (FIXTURES / "pro_tour_coverage.html").read_bytes()
    document = (
        cache
        / "documents"
        / f"{hashlib.sha256(match.report.encode()).hexdigest()}.html"
    )
    document.parent.mkdir(parents=True)
    document.write_bytes(raw)
    document.with_suffix(".html.json").write_text('"2026-11-30"\n')

    article, decks = read_coverage_html(raw)
    assert "Unimplemented Example" not in article
    assert decks[0].main["Shock"] == 4
    assert decks[0].sideboard == {"Abrade": 1}
    digest = hashlib.sha256(raw).hexdigest()
    prompt = coverage.extraction_prompt(article, match.players)
    reply = coverage.reply_path(cache, digest, coverage.prompt_digest(prompt))
    reply.parent.mkdir(parents=True)
    cached_reply = (FIXTURES / "pro_tour_coverage_reply.json").read_bytes()
    reply.write_bytes(cached_reply)

    for output in (tmp_path / "first", tmp_path / "second"):
        monkeypatch.setattr(
            sys,
            "argv",
            [
                "ingest",
                "run",
                "--source",
                "coverage",
                "--cache-dir",
                str(cache.parent),
                "--out",
                str(output),
            ],
        )
        assert main() == 0
        assert list((output / "positions").iterdir()) == []

    first = tmp_path / "first"
    second = tmp_path / "second"
    for filename in ("candidates.jsonl", "gaps.json"):
        assert (first / filename).read_bytes() == (second / filename).read_bytes()
    assert reply.read_bytes() == cached_reply

    valid, invalid = map(
        json.loads, (first / "candidates.jsonl").read_text().splitlines()
    )
    turn = valid["turn"]
    assert turn["provenance"]["source_sha256"] == digest
    assert turn["provenance"]["model_id"] == "claude-haiku-example"
    assert turn["provenance"]["input_tokens"] == 42
    assert turn["provenance"]["locator"].endswith("#game=1")
    assert (
        turn["coverage"]["excerpt"] == "Alice cast Shock, dealing the last two points."
    )
    assert turn["hero_deck"] == {"Shock": 4, "Unimplemented Example": 2}
    assert turn["villain_deck"] == {"Island": 20}
    assert turn["villain"]["hand_count"] is None
    assert turn["recorded"]["casts"] == ["Shock"]
    assert valid["verification"]["reason"] == "prose_only"
    assert {(gap["kind"], gap["detail"]) for gap in valid["verification"]["gaps"]} >= {
        ("source", "missing_entry_snapshot"),
        ("missing_card", "Unimplemented Example"),
        ("ambiguous", "counters"),
    }
    assert invalid["verification"]["reason"] == "extractor_invalid"
    counts = json.loads((first / "gaps.json").read_text())["counts"]
    assert counts["coverage_games_read"] == 3
    assert counts["coverage_input_tokens"] == 42
    assert counts["coverage_output_tokens"] == 20


def test_wayback_offline_response_is_counted_and_next_request_is_paced(
    tmp_path: Path, monkeypatch: MonkeyPatch
) -> None:
    clock = 10.0
    request_times: list[float] = []

    def sleep(seconds: float) -> None:
        nonlocal clock
        clock += seconds

    def offline(*args: object, **kwargs: object) -> None:
        request_times.append(clock)
        raise HTTPError("https://web.archive.org/example", 503, "offline", None, None)

    monkeypatch.setattr(coverage, "monotonic", lambda: clock)
    monkeypatch.setattr(coverage, "sleep", sleep)
    monkeypatch.setattr(source_cache, "urlopen", offline)
    pace = RequestPace()
    counts: Counter[str] = Counter()
    for url in ("https://web.archive.org/first", "https://web.archive.org/second"):
        assert coverage.document(url, tmp_path, counts, pace) is None
    assert counts == {"coverage_offline_documents": 2}
    assert request_times == [10, 12]
