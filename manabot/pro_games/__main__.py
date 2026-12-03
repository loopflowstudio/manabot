"""Build and inspect the on-camera game corpus."""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

from manabot.pro_games.admit import admit
from manabot.pro_games.cards import read_cards
from manabot.pro_games.compile import compile_game
from manabot.pro_games.schema import ROSTER, Look, Play
from manabot.pro_games.sources import look
from manabot.pro_games.validate import (
    load_catalog,
    load_corpus,
    load_transcripts,
    play_erasures,
    validate,
)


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
                "file", nargs="?", type=Path, help="Reviewed transcript JSON"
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
            transcript = admit(args.game_id, games, args.corpus, args.cache, args.file)
            print(
                f"{args.game_id}: {len(transcript.looks)} looks, {len(transcript.plays)} plays"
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
                    any(player.slug == slug for player in games[game_id].match.players)
                    for game_id in transcripts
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
                for game in transcripts.values()
                for state in game.looks
            )
            print(
                f"Timeline: {sum(len(game.looks) for game in transcripts.values())} looks, {sum(len(game.plays) for game in transcripts.values())} plays, {gaps} gaps"
            )
            cards = read_cards(args.corpus / "cards.json") if transcripts else {}
            for game_id, transcript in transcripts.items():
                validate(game_id, transcript, games, cards)
                source = games[game_id].video_source(transcript.video)
                print(
                    f"  {game_id} · {source.video} · "
                    f"catalog {source.start_s}–{source.end_s}s · "
                    f"first look {transcript.looks[0].at_s}s · ending {transcript.ending.at_s}s"
                )
                erasures = play_erasures(transcript, cards)
                seen = sum(isinstance(trial.rejected_by, Look) for trial in erasures)
                needed = sum(isinstance(trial.rejected_by, Play) for trial in erasures)
                unconfirmed = [
                    trial.play for trial in erasures if trial.rejected_by is None
                ]
                state_only = sum(
                    bool(play.cards) and not (play.moves or play.life_change)
                    for play in transcript.plays
                )
                print(
                    f"    Moves or life: {seen} seen by a look · {needed} needed by a later play"
                    f" · {len(unconfirmed)} unconfirmed (of {len(erasures)} plays)"
                    f" · card state only (never checked): {state_only} plays"
                )
                for play in unconfirmed:
                    print(f"      {play.at_s}s · {play.text}")
        else:
            corpus = load_corpus(args.corpus, args.game_ids)
            if args.command == "compile":
                for game_id in corpus.transcripts:
                    compile_game(game_id, corpus, args.out)
            print(f"{args.command.capitalize()}: {len(corpus.transcripts)} transcripts")
    except (ValueError, OSError, KeyError, RuntimeError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
