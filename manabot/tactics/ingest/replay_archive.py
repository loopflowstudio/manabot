"""Read bounded 17Lands replay archives and preserve their turn-end evidence."""

from collections import Counter
from collections.abc import Iterator, Mapping
import csv
from datetime import UTC, datetime
import gzip
import hashlib
import json
from pathlib import Path
import re
from shutil import copyfileobj
from tempfile import NamedTemporaryFile
from urllib.request import Request, urlopen

from manabot.infra.files import atomic_json
from manabot.tactics.ingest.turn import (
    Ability,
    Board,
    ExtractedTurn,
    Gap,
    Provenance,
    Recorded,
)

DATA = "https://data.17landscapes.com/analysis_data"


def fetch(url: str, cache: Path, max_bytes: int | None = None) -> tuple[Path, str]:
    """Cache the original response bytes and their retrieval date for offline reruns."""
    cache.parent.mkdir(parents=True, exist_ok=True)
    receipt = cache.with_suffix(cache.suffix + ".json")
    if cache.exists() and receipt.exists():
        retrieved = json.loads(receipt.read_text())
        if isinstance(retrieved, str):
            return cache, retrieved
        raise ValueError(f"{receipt}: expected a retrieval date")

    request = Request(url, headers={"User-Agent": "Manabot"})
    if max_bytes is not None:
        request.add_header("Range", f"bytes=0-{max_bytes - 1}")
    tmp = None
    try:
        with urlopen(request, timeout=30) as response:
            with NamedTemporaryFile(dir=cache.parent, delete=False) as output:
                tmp = Path(output.name)
                if max_bytes is None:
                    copyfileobj(response, output)
                else:
                    remaining = max_bytes
                    while remaining and (
                        chunk := response.read(min(remaining, 1 << 20))
                    ):
                        output.write(chunk)
                        remaining -= len(chunk)
        retrieved = datetime.now(UTC).date().isoformat()
        tmp.replace(cache)
        atomic_json(receipt, retrieved)
    except OSError as error:
        raise ValueError(f"{url}: {error}") from error
    finally:
        if tmp is not None:
            tmp.unlink(missing_ok=True)
    return cache, retrieved


def lookup(path: Path, field: str) -> dict[str, str]:
    with path.open(encoding="utf-8", newline="") as source:
        return {row["id"]: row[field] for row in csv.DictReader(source)}


def number(value: str) -> int | None:
    if not value:
        return None
    return int(value.removesuffix(".0"))


def fields(value: str) -> tuple[str, ...]:
    return tuple(value.split("|")) if value else ()


def extract_row(
    row: Mapping[str, str],
    provenance: Provenance,
    names: Mapping[str, str],
    abilities: Mapping[str, str],
    counters: Counter[str],
) -> ExtractedTurn | None:
    """Reconstruct the entry snapshot from the preceding opponent turn."""
    if row["won"] != "True":
        return None
    turn = number(row["num_turns"])
    if turn is None:
        return None
    on_play = row["on_play"] == "True"

    def current(field: str) -> str:
        return row.get(f"user_turn_{turn}_{field}", "")

    def previous(field: str) -> str:
        return row.get(f"oppo_turn_{turn - int(on_play)}_{field}", "")

    # num_turns can be shared by the final user and opponent turn. The last
    # live snapshot must belong to the user for this turn to be the finish.
    # The archive zero-fills an unplayed opponent half of the final turn.
    later_hero_life = number(row.get(f"oppo_turn_{turn}_eot_user_life", ""))
    if not current("creatures_attacked") or (on_play and later_hero_life):
        return None
    life = number(current("eot_oppo_life"))
    if life is None:
        counters["missing_final_life"] += 1
        return None
    if life > 0:
        counters["source: conceded"] += 1
        return None

    gaps: list[Gap] = []

    def cards(value: str) -> tuple[str, ...]:
        return tuple(
            names.get(identity, f"Arena card {identity}") for identity in fields(value)
        )

    def ability_list(value: str) -> tuple[Ability, ...]:
        return tuple(
            Ability(arena_id=identity, text=abilities.get(identity))
            for identity in fields(value)
        )

    draws = cards(current("cards_drawn"))
    if len(draws) > 1:
        gaps.append(Gap(kind="ambiguous", detail="mid_turn_draw"))
    hero_hand = (*cards(previous("eot_user_cards_in_hand")), *draws[:1])
    hidden = number(previous("eot_oppo_cards_in_hand"))
    if hidden:
        gaps.append(Gap(kind="ambiguous", detail="hidden_hand"))

    hero = Board(
        life=number(previous("eot_user_life")),
        hand=hero_hand,
        hand_count=len(hero_hand),
        lands=cards(previous("eot_user_lands_in_play")),
        creatures=cards(previous("eot_user_creatures_in_play")),
        noncreatures=cards(previous("eot_user_non_creatures_in_play")),
    )
    villain = Board(
        life=number(previous("eot_oppo_life")),
        hand_count=hidden,
        lands=cards(previous("eot_oppo_lands_in_play")),
        creatures=cards(previous("eot_oppo_creatures_in_play")),
        noncreatures=cards(previous("eot_oppo_non_creatures_in_play")),
    )
    if hero.life is None or villain.life is None or hidden is None:
        gaps.append(Gap(kind="source", detail="missing_entry_snapshot", blocking=True))

    # Keep the maximum publicly observed count in one zone snapshot, or the
    # count of known plays when a card never appears in an end-of-turn snapshot.
    deck: Counter[str] = Counter()
    seen: Counter[str] = Counter()
    for n in range(1, turn + 1):
        for player in ("user", "oppo"):
            prefix = f"{player}_turn_{n}_"
            deck |= Counter(
                card
                for zone in ("lands", "creatures", "non_creatures")
                for card in cards(row.get(f"{prefix}eot_oppo_{zone}_in_play", ""))
            )
            seen.update(cards(row.get(f"{prefix}oppo_instants_sorceries_cast", "")))
    deck |= seen

    recorded = Recorded(
        lands=cards(current("lands_played")),
        casts=tuple(
            card
            for kind in (
                "creatures_cast",
                "non_creatures_cast",
                "user_instants_sorceries_cast",
            )
            for card in cards(current(kind))
        ),
        abilities=ability_list(current("user_abilities")),
        attackers=cards(current("creatures_attacked")),
        blockers=cards(current("creatures_blocking")),
        opponent_casts=cards(current("oppo_instants_sorceries_cast")),
        opponent_abilities=ability_list(current("oppo_abilities")),
        damage=number(current("oppo_combat_damage_taken")),
        eot_life=life,
    )
    key = f"{row['expansion'].lower()}_{provenance.source_sha256[:16]}_t{turn}"
    return ExtractedTurn(
        key=key,
        provenance=provenance,
        turn=turn,
        hero=hero,
        villain=villain,
        hero_deck={
            column.removeprefix("deck_"): int(value)
            for column, value in row.items()
            if column.startswith("deck_") and value and int(value) > 0
        },
        villain_deck=dict(deck),
        recorded=recorded,
        previous_attacks=cards(previous("creatures_attacked")),
        previous_mana_spent=number(previous("oppo_mana_spent")),
        gaps=tuple(gaps),
    )


def replay_turns(
    archive: Path,
    url: str,
    retrieved: str,
    names: Mapping[str, str],
    abilities: Mapping[str, str],
    rank: str,
    counters: Counter[str],
) -> Iterator[ExtractedTurn]:
    """Yield only complete rows when a compressed prefix ends within a row."""
    with gzip.open(archive, "rb") as source:
        header = next(csv.reader([source.readline().decode("utf-8-sig")]))
        if not {
            "won",
            "rank",
            "on_play",
            "num_turns",
            "expansion",
            "draft_id",
        }.issubset(header):
            raise ValueError(f"{url}: missing replay CSV columns")
        while True:
            try:
                raw = source.readline()
            except EOFError:
                counters["truncated_archive"] += 1
                return
            if not raw:
                return
            values = next(csv.reader([raw.decode("utf-8")]))
            if len(values) != len(header):
                counters["short_row"] += 1
                continue
            row = dict(zip(header, values, strict=True))
            counters["archive_rows"] += 1
            if rank != "all" and row["rank"] != rank:
                continue
            counters["games_read"] += 1
            locator = f"{url}#draft={row['draft_id']}&match={row['match_number']}&game={row['game_number']}"
            turn = extract_row(
                row,
                Provenance(
                    source="17lands",
                    locator=locator,
                    retrieved=retrieved,
                    extractor="17lands_csv",
                    source_sha256=hashlib.sha256(raw).hexdigest(),
                ),
                names,
                abilities,
                counters,
            )
            if turn is not None:
                yield turn


def seventeen_lands(
    set_code: str,
    event: str,
    rank: str,
    max_bytes: int,
    cache: Path,
    counters: Counter[str],
) -> Iterator[ExtractedTurn]:
    if max_bytes <= 0:
        raise ValueError("--max-bytes must be positive")
    if not re.fullmatch(r"[A-Z0-9]+", set_code) or not re.fullmatch(
        r"[A-Za-z]+", event
    ):
        raise ValueError("invalid 17Lands set or event")
    name = f"replay_data_public.{set_code}.{event}.csv.gz"
    url = f"{DATA}/replay_data/{name}"
    cards, _ = fetch(f"{DATA}/cards/cards.csv", cache / "cards.csv")
    abilities, _ = fetch(f"{DATA}/cards/abilities.csv", cache / "abilities.csv")
    archive, retrieved = fetch(url, cache / f"{max_bytes}-{name}", max_bytes)
    yield from replay_turns(
        archive,
        url,
        retrieved,
        lookup(cards, "name"),
        lookup(abilities, "text"),
        rank,
        counters,
    )
