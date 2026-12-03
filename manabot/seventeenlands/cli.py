"""Command line for checking and gathering publicly shared 17Lands games."""

import argparse
from pathlib import Path
import sys

from manabot.seventeenlands.client import (
    MIN_INTERVAL,
    SeventeenLandsClient,
    fetch_event_details,
    fetch_history_events,
)
from manabot.seventeenlands.sources import (
    DEFAULT_SOURCES,
    PlayerSources,
    load_sources,
)

DEFAULT_CACHE = Path(".runs/seventeenlands/cache")


def check(client: SeventeenLandsClient, players: list[PlayerSources]) -> int:
    failed = False
    for player in players:
        slug = player.slug
        if not player.shares:
            print(f"{slug:<15} none  no public sources (0 sources)")
        for share in player.shares:
            try:
                if share.scope == "history":
                    assert share.account is not None
                    events = fetch_history_events(
                        client, share.identifier, share.account, live=True
                    )
                    accounts = sorted(
                        {event.account for event in events if event.account is not None}
                    )
                    print(
                        f"{slug:<15} ok    history {', '.join(accounts)} ({share.url})"
                    )
                else:
                    event = fetch_event_details(client, share.identifier, live=True)
                    count = len(event.replay_refs(share.identifier, share.game))
                    if not count:
                        raise ValueError(f"{share.url} has no replayable games")
                    unit = "game" if count == 1 else "games"
                    print(
                        f"{slug:<15} linked {share.scope} {count} replayable {unit} "
                        f"({share.url})"
                    )
            except (ValueError, OSError) as error:
                print(f"{slug}: {type(error).__name__}: {error}", file=sys.stderr)
                failed = True
    return int(failed)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m manabot.seventeenlands")
    commands = parser.add_subparsers(dest="command", required=True)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--sources", type=Path, default=DEFAULT_SOURCES)
    common.add_argument("--player", action="append", default=[], metavar="SLUG")
    common.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE)
    common.add_argument("--min-interval", type=float, default=MIN_INTERVAL)
    check_parser = commands.add_parser(
        "check",
        parents=[common],
        help="verify source attribution and replay links live",
    )
    gather_parser = commands.add_parser(
        "gather", parents=[common], help="rank and export public games"
    )
    gather_parser.add_argument("--out", type=Path, required=True)
    gather_parser.add_argument("--per-player", type=int, default=5)
    args = parser.parse_args(argv)
    command = check_parser if args.command == "check" else gather_parser
    try:
        catalog = load_sources(args.sources)
        client = SeventeenLandsClient(args.cache_dir, min_interval=args.min_interval)
    except (OSError, ValueError) as error:
        command.error(str(error))
    selected = set(args.player)
    if unknown := selected - {player.slug for player in catalog.players}:
        command.error(f"unknown player slug(s): {', '.join(sorted(unknown))}")
    players = [
        player for player in catalog.players if not selected or player.slug in selected
    ]
    if args.command == "check":
        return check(client, players)
    if args.per_player < 1:
        gather_parser.error("--per-player must be positive")

    # Source checks can run before the local native extension is built.
    from manabot.seventeenlands.gather import select, write_selection

    print(f"Gathering {len(players)} players from {args.sources}", flush=True)
    try:
        selection = select(client, players, args.per_player)
        write_selection(selection, args.out, client.cache_dir)
    except (OSError, ValueError) as error:
        print(f"gather: {error}", file=sys.stderr)
        return 1
    print(f"Wrote {len(selection.games)} games to {args.out} (index.json, cards.json)")
    return 0
