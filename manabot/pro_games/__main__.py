"""Build and inspect the on-camera game corpus."""

from __future__ import annotations

import argparse
from pathlib import Path

from manabot.pro_games.admit import admit
from manabot.pro_games.compile import compile_game
from manabot.pro_games.report import report
from manabot.pro_games.sources import look
from manabot.pro_games.validate import load_catalog, load_corpus


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)

    def command(name: str) -> argparse.ArgumentParser:
        sub = commands.add_parser(name)
        sub.add_argument("--corpus", type=Path, default=Path("content/pro_games"))
        return sub

    look_cmd = command("look")
    admit_cmd = command("admit")
    for sub in (look_cmd, admit_cmd):
        sub.add_argument("--cache", type=Path, default=Path(".runs/pro-games/cache"))
        sub.add_argument("game_id")
    look_cmd.add_argument("--from", dest="start_s", type=int)
    look_cmd.add_argument("--to", dest="end_s", type=int)
    look_cmd.add_argument("--every", type=int, default=20)
    admit_cmd.add_argument(
        "file", nargs="?", type=Path, help="Reviewed transcript JSON"
    )

    compile_cmd = command("compile")
    for sub in (compile_cmd, command("validate")):
        sub.add_argument("game_ids", metavar="game_id", nargs="*")
    compile_cmd.add_argument("--out", type=Path, default=Path(".runs/pro-games"))
    command("report")
    args = parser.parse_args()
    try:
        if args.command in ("look", "admit"):
            games = load_catalog(args.corpus).games()
            if args.game_id not in games:
                raise ValueError(f"uncataloged game id: {args.game_id}")
        if args.command == "look":
            captions, frames = look(
                games[args.game_id].game.sources[0],
                args.cache,
                start_s=args.start_s,
                end_s=args.end_s,
                every=args.every,
            )
            print(captions, *frames, sep="\n")
        elif args.command == "admit":
            transcript = admit(args.game_id, games, args.corpus, args.cache, args.file)
            print(
                f"{args.game_id}: {len(transcript.looks)} looks, {len(transcript.plays)} plays"
            )
        elif args.command == "report":
            report(args.corpus)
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
