"""Sample verified public histories, measure replay positions, and write a corpus.

The cache holds raw HTTP responses. Corpus files contain the selected Arena
logs, readable transcriptions and public metadata only.
"""

from collections.abc import Iterable
from dataclasses import asdict, dataclass, replace
from datetime import UTC, datetime
from itertools import product
import json
from pathlib import Path
import re
from urllib.error import HTTPError

from manabot.infra.files import atomic_json, atomic_output
from manabot.seventeenlands.card_metadata import resolve_cards
from manabot.seventeenlands.client import (
    GameRef,
    GameSummary,
    SeventeenLandsClient,
    fetch_event_details,
    fetch_history,
    fetch_history_events,
)
from manabot.seventeenlands.export import (
    arena_log,
    card_ids,
    write_cards,
    write_log,
)
from manabot.seventeenlands.features import GameFeatures, measure, rank_key
from manabot.seventeenlands.positions import position
from manabot.seventeenlands.sources import PlayerSources, Share
from manabot.seventeenlands.transcribe import describe_turns
from managym.arena_log_reader import read_arena_games

EVENTS_PER_FORMAT = 4
REPLAYS_PER_FORMAT = 12
MIN_SUMMARY_TURNS = 8
LOG_PATH = re.compile(r"[a-z0-9]+(?:_[a-z0-9]+)*/[0-9a-f]{32}-\d+-\d+\.log\.gz")


class IncompleteRecordingError(ValueError):
    """A public replay lacks states necessary to measure or transcribe it."""


@dataclass(frozen=True)
class Candidate:
    ref: GameRef
    summary: GameSummary
    expansion: str
    format: str
    event_time: datetime
    share: Share
    in_history: bool


@dataclass(frozen=True)
class MeasuredGame:
    candidate: Candidate
    features: GameFeatures
    flags: tuple[str, ...]
    log: str
    card_ids: set[int]


@dataclass(frozen=True)
class RankingEvaluation:
    pairs: int
    wins: int
    ties: int


@dataclass(frozen=True)
class Coverage:
    sampled_history_events: int
    replayable_games: int
    measured_games: int
    gone_replays: tuple[str, ...]
    incomplete_replays: dict[str, str]
    flagged_games: int


@dataclass(frozen=True)
class SelectedGame:
    player: str
    game: MeasuredGame
    rank: int

    @property
    def log_path(self) -> Path:
        return Path(self.player) / f"{self.game.candidate.ref.stem}.log.gz"


@dataclass(frozen=True)
class Selection:
    coverage: dict[str, Coverage]
    games: list[SelectedGame]
    ranking_evaluation: RankingEvaluation


def event_candidates(
    client: SeventeenLandsClient,
    draft_id: str,
    share: Share,
    event_time: datetime | None,
) -> Iterable[Candidate]:
    try:
        event = fetch_event_details(client, draft_id)
    except HTTPError as error:
        if share.scope == "history" and error.code in (404, 410):
            return
        raise
    refs = event.replay_refs(draft_id, share.game)
    if not refs:
        return
    if event_time is None:
        if event.first_event_server_time is None:
            raise ValueError(f"17Lands event {draft_id} has no recorded event time")
        event_time = datetime.fromtimestamp(event.first_event_server_time, UTC)
    for ref in refs:
        yield Candidate(
            ref=ref,
            summary=event.summary(ref),
            expansion=event.expansion,
            format=event.format or event.event_name,
            event_time=event_time,
            share=share,
            in_history=share.scope == "history",
        )


def is_cube(expansion: str) -> bool:
    return "cube" in expansion.casefold()


def discover(
    client: SeventeenLandsClient, player: PlayerSources
) -> tuple[list[Candidate], int, int]:
    sample: dict[bool, list[Candidate]] = {True: [], False: []}
    sampled_events: set[str] = set()
    for share in player.shares:
        if share.scope != "history":
            continue
        assert share.account is not None
        events = fetch_history_events(client, share.identifier, share.account)
        counts = {True: 0, False: 0}
        for event in events:
            cube = is_cube(event.expansion)
            if (
                counts[cube] >= EVENTS_PER_FORMAT
                or event.id in sampled_events
                or not (
                    cube
                    or any(
                        word in event.format.casefold() for word in ("draft", "sealed")
                    )
                )
            ):
                continue
            counts[cube] += 1
            sampled_events.add(event.id)
            sample[cube].extend(
                event_candidates(client, event.id, share, event.event_time)
            )

    reachable = {candidate.ref.stem for games in sample.values() for candidate in games}
    selected: dict[str, Candidate] = {}
    for candidates in sample.values():
        eligible = [
            candidate
            for candidate in candidates
            if candidate.summary.total_turns is None
            or candidate.summary.total_turns >= MIN_SUMMARY_TURNS
        ]
        # Longer games survive the cheap screen. Use fewer mulligans to break ties.
        eligible.sort(
            key=lambda c: (
                -(c.summary.total_turns or 0),
                (c.summary.mulligans or 0) + (c.summary.opponent_mulligans or 0),
                c.ref.stem,
            )
        )
        for candidate in eligible[:REPLAYS_PER_FORMAT]:
            selected[candidate.ref.stem] = candidate

    # Process specific shares after event shares so publication follows the
    # most precise available link even when a history listed the same replay.
    replay_shares = [share for share in player.shares if share.scope != "history"]
    for share in sorted(replay_shares, key=lambda share: share.scope == "game"):
        for candidate in event_candidates(client, share.identifier, share, None):
            stem = candidate.ref.stem
            source_sample = selected.get(stem)
            if source_sample and source_sample.in_history:
                candidate = replace(
                    candidate,
                    event_time=source_sample.event_time,
                    in_history=True,
                )
            selected[stem] = candidate
            reachable.add(stem)
    return (
        [selected[stem] for stem in sorted(selected)],
        len(sampled_events),
        len(reachable),
    )


def measure_game(
    client: SeventeenLandsClient, candidate: Candidate, name: str
) -> MeasuredGame:
    deck, history = fetch_history(client, candidate.ref)
    log = arena_log(
        history, deck, candidate.summary, player=name, event_time=candidate.event_time
    )
    try:
        (game,) = read_arena_games(log)
    except ValueError as error:
        raise IncompleteRecordingError(str(error)) from error
    source_states = sum(bool(event.get("gameStateMessage")) for event in history.events)
    if len(game.states) != source_states:
        raise IncompleteRecordingError(
            f"reconstructed {len(game.states)} of {source_states} recorded GRE states"
        )
    viewer = history.seat_id
    winner = candidate.summary.winner(viewer, history.opponent_seat_id)
    if not game.complete or game.viewer != viewer or game.winner != winner:
        raise ValueError(
            "Arena reader's seats or result disagree with the 17Lands summary"
        )
    features, flags = measure(
        (position(state, viewer) for state in game.states),
        viewer=viewer,
        winner=winner,
        cube=is_cube(candidate.expansion),
    )
    total_turns = candidate.summary.total_turns
    if total_turns is not None and features.turns < total_turns:
        raise IncompleteRecordingError(
            f"reconstructed {features.turns} of {total_turns} turns in the summary"
        )
    # Keep the log for export. Reconstructed states are needed only while
    # measuring a candidate or transcribing a selected game with its card table.
    return MeasuredGame(candidate, features, flags, log, card_ids(deck, history))


def evaluate(games: list[MeasuredGame]) -> RankingEvaluation:
    linked = [
        rank_key(game.features, game.flags)
        for game in games
        if game.candidate.share.scope == "game"
    ]
    others = [
        rank_key(game.features, game.flags)
        for game in games
        if game.candidate.in_history and game.candidate.share.scope != "game"
    ]
    wins = ties = 0
    for label, comparison in product(linked, others):
        wins += int(label > comparison)
        ties += int(label == comparison)
    return RankingEvaluation(pairs=len(linked) * len(others), wins=wins, ties=ties)


def select(
    client: SeventeenLandsClient, players: list[PlayerSources], per_player: int
) -> Selection:
    player_coverage: dict[str, Coverage] = {}
    games: list[SelectedGame] = []
    pairs = wins = ties = 0
    for player in players:
        candidates, events, replayable = discover(client, player)
        measured: list[MeasuredGame] = []
        gone: list[str] = []
        incomplete: dict[str, str] = {}
        for candidate in candidates:
            try:
                measured.append(measure_game(client, candidate, player.name))
            except HTTPError as error:
                if error.code not in (404, 410):
                    raise
                gone.append(candidate.ref.stem)
            except IncompleteRecordingError as error:
                incomplete[candidate.ref.stem] = str(error)
            except ValueError as error:
                raise ValueError(
                    f"{player.slug}/{candidate.ref.stem}: {error}"
                ) from error
        measured.sort(
            key=lambda game: rank_key(game.features, game.flags), reverse=True
        )
        ranked = measured[:per_player]
        games.extend(
            SelectedGame(player.slug, game, rank) for rank, game in enumerate(ranked, 1)
        )
        comparison = evaluate(measured)
        pairs += comparison.pairs
        wins += comparison.wins
        ties += comparison.ties
        coverage = Coverage(
            sampled_history_events=events,
            replayable_games=replayable,
            measured_games=len(measured),
            gone_replays=tuple(gone),
            incomplete_replays=incomplete,
            flagged_games=sum(bool(game.flags) for game in measured),
        )
        player_coverage[player.slug] = coverage
        print(
            f"  {player.slug}: {events} history events, {replayable} replayable, "
            f"{len(measured)} measured, {len(ranked)} selected "
            f"({coverage.flagged_games} flagged, {len(gone)} gone, "
            f"{len(incomplete)} incomplete)",
            flush=True,
        )
    return Selection(player_coverage, games, RankingEvaluation(pairs, wins, ties))


def index_row(selected: SelectedGame) -> dict[str, object]:
    game = selected.game
    candidate = game.candidate
    share = candidate.share
    result = candidate.summary
    ref = candidate.ref
    return {
        "player": selected.player,
        "game": ref.model_dump(),
        "replay_url": f"https://www.17lands.com/history/{ref.draft_id}/{ref.match_index}/{ref.game_index}",
        "share": share.model_dump(
            mode="json", include={"url", "published_at", "published_in"}
        ),
        "expansion": candidate.expansion,
        "format": candidate.format,
        "result": result.model_dump(
            include={"on_play", "won", "win_type", "game_end_reason"}
        ),
        "features": asdict(game.features),
        "flags": game.flags,
        "rank": selected.rank,
        "log": selected.log_path.as_posix(),
    }


def previous_logs(out: Path) -> set[Path]:
    index = out / "index.json"
    if not index.is_file():
        return set()
    document = json.loads(index.read_bytes())
    paths = {
        Path(row["log"]) for row in document["games"] if LOG_PATH.fullmatch(row["log"])
    }
    return {path for path in paths if not (out / path.parent).is_symlink()}


def write_selection(selection: Selection, out: Path, cache_dir: Path) -> None:
    old_logs = previous_logs(out)
    ids = {grp for selected in selection.games for grp in selected.game.card_ids}
    faces = resolve_cards(cache_dir, ids)
    write_cards(out / "cards.json", faces)
    for selected in selection.games:
        path = selected.log_path
        old_logs.discard(path)
        log = selected.game.log
        (game,) = read_arena_games(log)
        write_log(out / path, log)
        viewer = game.viewer
        transcript = describe_turns(
            (position(state, viewer) for state in game.states),
            faces,
            players=game.players,
            viewer=viewer,
            winner=game.winner,
        )
        with atomic_output(out / path.with_suffix("").with_suffix(".md")) as output:
            output.write(transcript.encode())
    atomic_json(
        out / "index.json",
        {
            "players": {
                slug: asdict(coverage) for slug, coverage in selection.coverage.items()
            },
            "ranking_evaluation": asdict(selection.ranking_evaluation),
            "games": [index_row(game) for game in selection.games],
        },
    )
    for path in old_logs:
        (out / path).unlink(missing_ok=True)
        (out / path.with_suffix("").with_suffix(".md")).unlink(missing_ok=True)
