"""Build and inspect the on-camera game corpus."""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

from manabot.pro_games.compile import compile_game, write_index
from manabot.pro_games.identity import match_objects
from manabot.pro_games.schema import ROSTER, GameTrack
from manabot.pro_games.transcribe import extract, transcript_from_track
from manabot.pro_games.validate import load_catalog, load_corpus, load_transcripts


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for command in ("transcribe", "compile", "validate", "report"):
        sub = commands.add_parser(command)
        sub.add_argument("--corpus", type=Path, default=Path("content/pro_games"))
        sub.add_argument("--cache", type=Path, default=Path(".runs/pro-games/cache"))
        if command != "report":
            sub.add_argument("game_ids", metavar="game_id", nargs="*")
        if command == "transcribe":
            sub.add_argument("--selected", action="store_true")
            sub.add_argument(
                "--observations",
                type=Path,
                help="Use a reviewed GameTrack JSON of card names",
            )
        if command == "compile":
            sub.add_argument("--out", type=Path, default=Path(".runs/pro-games"))
            sub.add_argument("--logs-only", action="store_true")
    args = parser.parse_args()
    try:
        if args.command == "transcribe":
            catalog = load_catalog(args.corpus)
            games = catalog.games()
            if bool(args.game_ids) == args.selected:
                parser.error("provide game IDs or --selected")
            game_ids = (
                [row.game_id for row in catalog.selected]
                if args.selected
                else args.game_ids
            )
            if args.observations and len(game_ids) != 1:
                parser.error("--observations requires one game")
            for game_id in game_ids:
                source = games[game_id]
                track = (
                    GameTrack[str].model_validate_json(args.observations.read_bytes())
                    if args.observations
                    else extract(source, args.cache)
                )
                transcript = transcript_from_track(
                    game_id, source, track, args.corpus, args.cache
                )
                print(
                    f"{game_id}: {len(transcript.states)} observed states, {len(transcript.plays)} plays"
                )
        elif args.command == "report":
            catalog = load_catalog(args.corpus)
            games = catalog.games()
            transcripts = load_transcripts(args.corpus, [])
            matches = [match for event in catalog.events for match in event.matches]
            chatter = sum(len(match.chatter) for match in matches)
            count = len(transcripts)
            pending = sum(not match.games for match in matches)
            no_vod = sum(event.searched_without_vod for event in catalog.events)
            selected_by_player = Counter(
                player.slug
                for row in catalog.selected
                for player in games[row.game_id].match.players
            )
            print(
                f"Cataloged: {len(catalog.events)} events, {len(matches)} matches, {len(games)} games ({chatter} chatter items)"
            )
            print(
                f"Awaiting game timestamps: {pending} matches | Searched without a VOD: {no_vod} events"
            )
            print(
                f"Selected: {len(catalog.selected)} | Transcribed: {count} distinct games"
            )
            for slug, name in ROSTER.items():
                n = sum(
                    any(
                        player.slug == slug
                        for player in games[game.game_id].match.players
                    )
                    for game in transcripts
                )
                m = sum(
                    any(player.slug == slug for player in match.players)
                    for match in matches
                )
                print(
                    f"  {name}: {n} transcribed, {selected_by_player[slug]} selected, {m} cataloged matches"
                )
            gaps = sum(
                state.gap_before is not None
                for game in transcripts
                for state in game.states
            )
            print(
                f"Transitions: {sum(len(game.states) for game in transcripts)} states, {sum(len(game.plays) for game in transcripts)} plays, {gaps} gaps"
            )
        else:
            games, cards, transcripts = load_corpus(args.corpus, args.game_ids)
            if args.command == "compile":
                for game in transcripts:
                    compile_game(
                        game,
                        games[game.game_id],
                        cards,
                        args.corpus,
                        args.out,
                        logs_only=args.logs_only,
                    )
                if not args.logs_only:
                    write_index(args.corpus, games, load_transcripts(args.corpus, []))
            print(f"{args.command.capitalize()}: {len(transcripts)} transcripts")
            if args.command == "validate":
                for game in transcripts:
                    for state, identity in zip(
                        game.states, match_objects(game.states), strict=True
                    ):
                        for seat, card in identity.ambiguous:
                            print(
                                f"  {game.game_id} at {state.at_s}s: seat {seat} {cards[card].name} copy identity is ambiguous"
                            )
    except (ValueError, OSError, KeyError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
