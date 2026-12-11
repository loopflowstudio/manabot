"""Freeze 17Lands trophy events and admit whole lists for the TLA pilot.

The public CC BY 4.0 game dump is the source, not the restricted trophy API.
`prefetch` retains its exact compressed bytes; `build_corpus` selects either the first N events
that reach their event type's trophy win count or every completed trophy through EOF. It retains
the final winning main/sideboard through managym's existing counted-list import authority.
A `name_map.json` retained beside the dump translates source card names before import.
No downloading or re-admission occurs in a game/reset/learner hot path.
"""

from __future__ import annotations

import argparse
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
import csv
from datetime import datetime, timezone
import gzip
import io
import json
from pathlib import Path
import subprocess
import tarfile
from typing import Literal, NamedTuple, TextIO

from pydantic import Field

from manabot.infra.files import atomic_json
from manabot.infra.identity import StrictModel, canonical_sha256, file_sha256
import managym
from managym import Deck, DeckImportError, Decklist
from scripts.cards.seventeen_lands import CARD_NAMES

SOURCE_URL = (
    "https://17lands-public.s3.amazonaws.com/analysis_data/game_data/"
    "game_data_public.TLA.PremierDraft.csv.gz"
)
PUBLIC_DATA_HOST = "https://data.17landscapes.com/analysis_data/game_data"
FETCH_BUDGET = 256 * 1024 * 1024


type EventType = Literal["PremierDraft", "PickTwoDraft"]
type Selection = Literal[
    "first-observed-trophies-v1",
    "complete-premier-trophies-v1",
    "complete-pick-two-trophies-v1",
]


class EventRules(NamedTuple):
    wins: int
    max_losses: int
    max_matches: int
    complete_selection: Selection


EVENT_RULES: dict[EventType, EventRules] = {
    "PremierDraft": EventRules(7, 2, 9, "complete-premier-trophies-v1"),
    "PickTwoDraft": EventRules(4, 1, 5, "complete-pick-two-trophies-v1"),
}


def source_url(expansion: str, event_type: EventType = "PremierDraft") -> str:
    """Public 17Lands game dump URL for an expansion and event type."""
    if expansion == "TLA" and event_type == "PremierDraft":
        return SOURCE_URL
    return f"{PUBLIC_DATA_HOST}/game_data_public.{expansion}.{event_type}.csv.gz"


class Source(StrictModel):
    url: str = SOURCE_URL
    attribution: str = "17Lands (https://www.17lands.com/public_datasets)"
    license: str = "https://creativecommons.org/licenses/by/4.0/"
    retrieved_at: str
    etag: str | None
    last_modified: str | None
    sha256: str
    bytes: int = Field(ge=1)


class GameEvidence(StrictModel):
    """The recorded games establishing an event's trophy, without player IDs."""

    row: int = Field(ge=1)
    match_number: int = Field(ge=1)
    game_time: str
    build_index: int = Field(ge=0)
    won: bool


class Trophy(StrictModel):
    event_id: str
    draft_time: str
    games: tuple[GameEvidence, ...]
    # This is the exact counted-list translation. Names are canonical after the
    # CARD_NAMES repairs and source aliases; `GameEvidence.row` recovers the raw ones.
    # Native import resolves canonical names/keys; it alone decides eligibility.
    decklist: Decklist
    deck: Deck | None

    @property
    def eligible(self) -> bool:
        return self.deck is not None


class Corpus(StrictModel):
    schema_version: Literal[1] = 1
    selection: Selection = "first-observed-trophies-v1"
    target: int | None = Field(default=1000, ge=1)
    source: Source
    world: dict[str, object]
    scanned_rows: int = Field(ge=0)
    exhausted: bool
    trophies: tuple[Trophy, ...]

    @property
    def eligible(self) -> tuple[Trophy, ...]:
        return tuple(trophy for trophy in self.trophies if trophy.eligible)

    @property
    def digest(self) -> str:
        return canonical_sha256(self.model_dump(mode="json"))


def prefetch(directory: Path, url: str = SOURCE_URL) -> Source:
    """Fetch once with bounded I/O; existing bytes must match the saved receipt."""
    directory.mkdir(parents=True, exist_ok=True)
    receipt = directory / "source.json"
    destination = directory / "games.csv.gz"
    if receipt.exists():
        source = Source.model_validate_json(receipt.read_text())
        if file_sha256(destination) != source.sha256:
            raise ValueError("retained 17Lands source differs from its receipt")
        return source
    if destination.exists():
        raise ValueError("source bytes exist without provenance; use a new directory")
    partial = directory / "games.csv.gz.partial"
    headers = _download(url, partial)
    total = partial.stat().st_size
    if int(headers.get("content-length", -1)) != total:
        raise ValueError("incomplete public game dump")
    source = Source(
        url=url,
        retrieved_at=datetime.now(timezone.utc).isoformat(),
        etag=headers.get("etag"),
        last_modified=headers.get("last-modified"),
        sha256=file_sha256(partial),
        bytes=total,
    )
    partial.replace(destination)
    atomic_json(receipt, source.model_dump(mode="json"))
    return source


def _download(url: str, path: Path) -> dict[str, str]:
    """Write the body to `path`; return the final response's lowercased headers."""
    # curl: framework Python lacks a CA bundle (managym/cards/AGENTS.md).
    dumped = subprocess.run(
        [
            "curl",
            "-fsSL",
            "--max-filesize",
            str(FETCH_BUDGET),
            "--connect-timeout",
            "60",
            "--speed-limit",
            "1",
            "--speed-time",
            "60",
            "--user-agent",
            "manabot/0.3.0",
            "--dump-header",
            "-",
            "--output",
            str(path),
            url,
        ],
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    # Redirects dump one blank-line-separated block each; the last one is the body's.
    final = dumped.strip().replace("\r\n", "\n").split("\n\n")[-1]
    return {
        name.strip().lower(): value.strip()
        for name, separator, value in (
            line.partition(":") for line in final.splitlines()
        )
        if separator
    }


def _decklist(
    row: dict[str, str], event_id: str, name_map: Mapping[str, str]
) -> Decklist:
    lines: list[str] = []
    for prefix, section in (("deck_", "Main"), ("sideboard_", "Sideboard")):
        lines.append(section)
        for field, value in row.items():
            if field.startswith(prefix):
                # EOE's game file writes copies as "0.0".
                copies = float(value)
                if copies < 0 or not copies.is_integer():
                    raise ValueError(f"bad source count: {event_id} {field}={value}")
                if count := int(copies):
                    name = field.removeprefix(prefix)
                    lines.append(
                        f"{count} {name_map.get(name, CARD_NAMES.get(name, name))}"
                    )
    return Decklist("\n".join(lines) + "\n", f"{event_id}.txt")


def admit_trophy(
    event_id: str,
    row: dict[str, str],
    games: dict[int, GameEvidence],
    name_map: Mapping[str, str],
) -> Trophy:
    imported_source = _decklist(row, event_id, name_map)
    try:
        (admitted,) = managym.admit_decklists([(event_id, imported_source)])
        decklist, deck = admitted.decklist, admitted.deck
    except DeckImportError as error:
        decklist, deck = error.decklists[event_id], None
    return Trophy(
        event_id=event_id,
        draft_time=row["draft_time"],
        games=tuple(games[n] for n in sorted(games)),
        decklist=decklist,
        deck=deck,
    )


@contextmanager
def _open_csv(path: Path) -> Iterator[TextIO]:
    """Open either a plain `.csv.gz` or a single-CSV `.tar.gz` 17Lands dump."""
    if tarfile.is_tarfile(path):
        with tarfile.open(path, "r:gz") as archive:
            csv_members = [
                member
                for member in archive.getmembers()
                if member.isfile() and member.name.endswith(".csv")
            ]
            if len(csv_members) != 1:
                raise ValueError(
                    f"expected exactly one CSV member in tar archive {path}, found {len(csv_members)}"
                )
            extracted = archive.extractfile(csv_members[0])
            if extracted is None:
                raise ValueError(f"failed to extract {csv_members[0].name} from {path}")
            with io.TextIOWrapper(extracted, encoding="utf-8", newline="") as text:
                yield text
        return
    with gzip.open(path, "rt", encoding="utf-8", newline="") as text:
        yield text


def _check_name_map(fields: set[str], name_map: Mapping[str, str]) -> None:
    """Every alias names a source column, and no two columns become one card."""
    columns: set[str] = set()
    for prefix in ("deck_", "sideboard_"):
        names = {f.removeprefix(prefix) for f in fields if f.startswith(prefix)}
        columns |= names
        if len({name_map.get(name, name) for name in names}) != len(names):
            raise ValueError(f"name map merges two {prefix} columns")
    if missing := sorted(set(name_map) - columns):
        raise ValueError(f"name map keys are not source columns: {missing}")


def build_corpus(
    path: Path,
    source: Source,
    target: int | None = 1000,
    *,
    expansion: str = "TLA",
    event_type: EventType = "PremierDraft",
    name_map: Mapping[str, str] | None = None,
) -> Corpus:
    """Freeze whole-deck admission, including sideboards; never repair a list.

    One event contributes once, even if it used several builds. Identical lists
    from different events remain separate population members. The first target
    trophies are selected before admission, so unsupported cards cannot change
    the source population or cause additional fetching/resampling. A target of
    None selects every completed trophy after validating the entire history.

    17Lands occasionally records a second game for one match, which leaves that
    event's record ambiguous. A complete selection leaves the whole event out
    and prints its id; a first-N selection cannot see later rows and refuses.
    """
    if target is not None and target < 1:
        raise ValueError("target must be positive")
    if file_sha256(path) != source.sha256:
        raise ValueError("source digest mismatch")
    rules = EVENT_RULES[event_type]
    name_map = name_map or {}
    events: dict[str, dict[int, GameEvidence]] = {}
    # Insertion order retains source selection order; keys prevent reselection.
    trophies: dict[str, Trophy] = {}
    replayed: set[str] = set()
    scanned = 0
    exhausted = True
    with _open_csv(path) as stream:
        reader = csv.DictReader(stream)
        fields = set(reader.fieldnames or ())
        required = {
            "expansion",
            "event_type",
            "draft_id",
            "draft_time",
            "build_index",
            "game_number",
            "won",
        }
        has_match_number = "match_number" in fields
        has_game_time = "game_time" in fields
        if (
            not required <= fields
            or has_match_number != has_game_time
            or not any(f.startswith("deck_") for f in fields)
            or not any(f.startswith("sideboard_") for f in fields)
        ):
            raise ValueError("public game dump is missing event or deck columns")
        _check_name_map(fields, name_map)
        for scanned, row in enumerate(reader, 1):
            if None in row or any(value is None for value in row.values()):
                raise ValueError(f"malformed CSV row {scanned}")
            if row["expansion"] != expansion or row["event_type"] != event_type:
                raise ValueError(f"unexpected population in row {scanned}")
            event_id = row["draft_id"]
            if row["won"] not in ("True", "False") or (
                row["game_number"] != "1" and target is not None
            ):
                raise ValueError(f"unexpected game result in row {scanned}")
            if row["game_number"] != "1":
                replayed.add(event_id)
                continue
            if event_id in trophies:
                continue
            games = events.setdefault(event_id, {})
            match_number = (
                int(row["match_number"]) if has_match_number else len(games) + 1
            )
            game_time = row["game_time"] if has_game_time else ""
            game = GameEvidence(
                row=scanned,
                match_number=match_number,
                game_time=game_time,
                build_index=int(row["build_index"]),
                won=row["won"] == "True",
            )
            if game.match_number in games:
                raise ValueError(f"duplicate match in source event {event_id}")
            games[game.match_number] = game
            if target is None or sum(g.won for g in games.values()) != rules.wins:
                continue
            # The selected build is from the actual trophy win, not a partial
            # or out-of-order event's last encountered row. Missing losses are
            # allowed: the observed distinct wins already establish a trophy.
            if sum(not g.won for g in games.values()) > rules.max_losses:
                raise ValueError(
                    f"{rules.wins} wins after {rules.max_losses + 1} "
                    f"recorded losses: {event_id}"
                )
            if game.match_number != max(games) or not game.won:
                raise ValueError(f"unordered trophy event {event_id}")
            trophies[event_id] = admit_trophy(event_id, row, games, name_map)
            del events[event_id]
            if len(trophies) == target:
                exhausted = False
                break
    if target is None:
        # Match number orders the history even when rows arrive out of order.
        # Recover only the selected builds on a second pass over the frozen bytes.
        selected: dict[int, dict[int, GameEvidence]] = {}
        for event_id, games in events.items():
            if event_id in replayed:
                continue
            final = games[max(games)]
            if (
                final.match_number <= rules.max_matches
                and final.won
                and sum(g.won for g in games.values()) == rules.wins
            ):
                selected[final.row] = games
        del events
        if replayed:
            print(
                f"left out {len(replayed)} events with a replayed match: "
                + ", ".join(sorted(replayed))
            )
        with _open_csv(path) as stream:
            rows = csv.reader(stream)
            columns = next(rows)
            for number, values in enumerate(filter(None, rows), 1):
                if number in selected:
                    row = dict(zip(columns, values, strict=True))
                    event_id = row["draft_id"]
                    trophies[event_id] = admit_trophy(
                        event_id, row, selected[number], name_map
                    )
    return Corpus(
        selection=rules.complete_selection
        if target is None
        else "first-observed-trophies-v1",
        target=target,
        source=source,
        world=managym.world_identity(),
        scanned_rows=scanned,
        exhausted=exhausted,
        trophies=tuple(trophies.values()),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument(
        "--source-dir",
        type=Path,
        help="Directory containing the retained source receipt and dump",
    )
    parser.add_argument(
        "--expansion",
        default="TLA",
        help="17Lands set code to validate and fetch (default: TLA)",
    )
    parser.add_argument(
        "--event-type",
        choices=tuple(EVENT_RULES),
        default="PremierDraft",
        help="17Lands event type, which fixes the trophy rule",
    )
    parser.add_argument(
        "--url",
        help="Override 17Lands public game dump URL when prefetching",
    )
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--target", type=int, default=1000)
    selection.add_argument(
        "--all-trophies",
        dest="target",
        action="store_const",
        const=None,
        help="Validate every draft through the end of the source",
    )
    args = parser.parse_args()
    snapshot = args.out / "corpus.json"
    if snapshot.exists():
        raise ValueError("corpus is frozen; choose a new version directory")
    directory = args.source_dir or args.out
    url = args.url or source_url(args.expansion, args.event_type)
    source = (
        Source.model_validate_json((directory / "source.json").read_bytes())
        if args.source_dir is not None
        else prefetch(directory, url=url)
    )
    names = directory / "name_map.json"
    corpus = build_corpus(
        directory / "games.csv.gz",
        source,
        args.target,
        expansion=args.expansion,
        event_type=args.event_type,
        name_map=json.loads(names.read_text()) if names.exists() else None,
    )
    args.out.mkdir(parents=True, exist_ok=True)
    atomic_json(snapshot, corpus.model_dump(mode="json"))
    print(
        f"{len(corpus.trophies)} trophies; {len(corpus.eligible)} eligible; sha256={corpus.digest}"
    )
    if not corpus.eligible:
        raise SystemExit("No eligible whole decks; training/evaluation cannot start.")


if __name__ == "__main__":
    main()
