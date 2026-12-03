"""Check a reviewed timeline before admitting it and rendering the play-by-play."""

from __future__ import annotations

from pathlib import Path

from manabot.infra.files import atomic_output, exclusive_file_lock
from manabot.pro_games.cards import CARD_TABLE, read_cards, resolve_cards
from manabot.pro_games.decks import DECK_LISTS, collect_decks, read_decks
from manabot.pro_games.readable import play_by_play, render_index
from manabot.pro_games.schema import GameSource, GameTranscript
from manabot.pro_games.validate import load_transcripts, validate


def admit(
    game_id: str,
    catalog: dict[str, GameSource],
    corpus: Path,
    cache: Path,
    file: Path | None = None,
) -> GameTranscript:
    source = catalog[game_id]
    card_path = corpus / "cards.json"
    decks_path = corpus / "decks.json"
    transcript_path = corpus / "transcripts" / f"{game_id}.json"
    with exclusive_file_lock(corpus / ".pro-games-admit.lock"):
        reviewed = (file if file is not None else transcript_path).read_bytes()
        transcript = GameTranscript.model_validate_json(reviewed)
        players = source.match.players_in_seat_order(transcript.players)
        cards = read_cards(card_path) if card_path.exists() else {}
        decks = read_decks(decks_path, cards) if decks_path.exists() else {}
        resolve_cards(transcript.card_references(), cards, cache)
        decks = collect_decks(players, decks, cards, cache)

        transcripts = load_transcripts(corpus, [], replacing=game_id)
        transcripts[game_id] = transcript
        # Extending the card table can also make an older bare name ambiguous.
        for identity, game in transcripts.items():
            validate(identity, game, catalog, cards)
        readable = play_by_play(transcript, source, cards, decks)
        index = render_index(catalog, transcripts)

        files = {
            card_path: CARD_TABLE.dump_json(cards, indent=2, exclude_none=True) + b"\n",
            decks_path: DECK_LISTS.dump_json(decks, indent=2) + b"\n",
        }
        if file is not None:
            files[transcript_path] = reviewed
        files[corpus / "readable" / f"{game_id}.md"] = readable.encode()
        files[corpus / "INDEX.md"] = index.encode()
        for path, content in files.items():
            with atomic_output(path) as output:
                output.write(content)
    return transcript
