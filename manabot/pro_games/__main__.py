"""Build and inspect the on-camera game corpus."""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

from manabot.pro_games.admit import admit
from manabot.pro_games.compile import compile_game
from manabot.pro_games.identity import match_objects
from manabot.pro_games.schema import ROSTER, GameTrack
from manabot.pro_games.sources import look
from manabot.pro_games.validate import load_catalog, load_corpus, load_transcripts


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for command in ("look", "admit", "compile", "validate", "report"):
        sub = commands.add_parser(command)
        sub.add_argument("--corpus", type=Path, default=Path("content/pro_games"))
        if command in ("look", "admit"):
            sub.add_argument(
                "--cache", type=Path, default=Path(".runs/pro-games/cache")
            )
            sub.add_argument("game_id")
        if command in ("compile", "validate"):
            sub.add_argument("game_ids", metavar="game_id", nargs="*")
        if command == "look":
            sub.add_argument("--from", dest="start_s", type=int)
            sub.add_argument("--to", dest="end_s", type=int)
            sub.add_argument("--every", type=int, default=20)
        if command == "admit":
            sub.add_argument(
                "track", type=Path, help="Reviewed GameTrack JSON of card names"
            )
        if command == "compile":
            sub.add_argument("--out", type=Path, default=Path(".runs/pro-games"))
    args = parser.parse_args()
    try:
        if args.command == "look":
            games = load_catalog(args.corpus).games()
            captions, frames = look(
                games[args.game_id].game.sources[0],
                args.cache,
                start_s=args.start_s,
                end_s=args.end_s,
                every=args.every,
            )
            print(captions, *frames, sep="\n")
        elif args.command == "admit":
            games = load_catalog(args.corpus).games()
            track = GameTrack[str].model_validate_json(args.track.read_bytes())
            transcript = admit(args.game_id, track, games, args.corpus, args.cache)
            print(
                f"{args.game_id}: {len(transcript.states)} observed states, {len(transcript.plays)} plays"
            )
        elif args.command == "report":
            catalog = load_catalog(args.corpus)
            games = catalog.games()
            transcripts = load_transcripts(args.corpus, [])
            matches = [match for event in catalog.events for match in event.matches]
            chatter = sum(len(match.chatter) for match in matches)
            count = len(transcripts)
            pending = sum(not match.games for match in matches)
            selected_by_player = Counter(
                player.slug
                for row in catalog.selected
                for player in games[row.game_id].match.players
            )
            print(
                f"Cataloged: {len(catalog.events)} events, {len(matches)} matches, {len(games)} games ({chatter} chatter items)"
            )
            print(f"Awaiting game timestamps: {pending} matches")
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
                        args.out,
                    )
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
    except (ValueError, OSError, KeyError, RuntimeError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
