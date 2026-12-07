"""Screen and schedule identical decks for the Forge and reconstruction arms."""

from collections import Counter
from collections.abc import Collection, Iterator, Sequence
from dataclasses import dataclass
from itertools import combinations
import json
import random
from typing import TypedDict

from pydantic import TypeAdapter

from manabot.data import ROOT, fetch_data, load_manifest
from manabot.eval.forge.protocol import (
    DEFAULT_GAME_SECONDS,
    DeckCard,
    ForgeMC,
    GameRequest,
)
from manabot.eval.forge.setup import VERSION, card_catalog_path
from manabot.eval.probe_decks import FDN_POOLS, TLA_POOLS
from manabot.pools import Pool
from manabot.recipes.tla_trophy_pools import read_pools
from managym import card_definitions_json, unsupported_cards

BASICS = dict(
    zip(
        ("White", "Blue", "Black", "Red", "Green"),
        ("Plains", "Island", "Swamp", "Mountain", "Forest"),
        strict=True,
    )
)


@dataclass(frozen=True)
class ScheduledPair:
    deck_id: str
    seed: int
    deck: list[DeckCard]

    def games(
        self,
        forge_mc: ForgeMC = "off",
        *,
        game_timeout_seconds: int = DEFAULT_GAME_SECONDS,
    ) -> Iterator[GameRequest]:
        for seat in (0, 1):
            yield GameRequest(
                seed=self.seed,
                seat=seat,
                decks=(self.deck, self.deck),
                forge_mc=forge_mc,
                game_timeout_seconds=game_timeout_seconds,
            )


class DeckExclusion(TypedDict):
    deck_id: str
    main_size: int
    unsupported_managym: list[str]
    missing_forge: list[str]


class DeckScreening(TypedDict):
    corpus: str
    corpus_sha256: str
    forge_catalog_version: str
    eligible_decks: int
    excluded_decks: list[DeckExclusion]


def smoke_fdn_deck() -> list[DeckCard]:
    return [
        DeckCard(name=name, count=count)
        for name, count in (
            ("Forest", 17),
            ("Llanowar Elves", 4),
            ("Dwynen's Elite", 4),
            ("Elvish Archdruid", 4),
            ("Elfsworn Giant", 4),
            ("Beast-Kin Ranger", 4),
            ("Giant Growth", 3),
        )
    ]


def screen_trophies(
    pools: Sequence[Pool], forge_cards: Collection[str]
) -> tuple[list[Pool], list[DeckExclusion]]:
    held_out = sorted(
        (pool for pool in pools if pool.split == "held_out"), key=lambda p: p.id
    )
    names = {name for pool in held_out for name in pool.human_build}
    native_missing = set(unsupported_cards(sorted(names)))
    forge_missing = names.difference(forge_cards)
    eligible = []
    excluded: list[DeckExclusion] = []
    for pool in held_out:
        native = sorted(native_missing.intersection(pool.human_build))
        forge = sorted(forge_missing.intersection(pool.human_build))
        size = sum(pool.human_build.values())
        if native or forge or size < 40:
            excluded.append(
                {
                    "deck_id": pool.id,
                    "main_size": size,
                    "unsupported_managym": native,
                    "missing_forge": forge,
                }
            )
        else:
            eligible.append(pool)
    return eligible, excluded


def trophy_main_decks(
    pairs: int, seed: int, *, corpus: str = FDN_POOLS
) -> tuple[dict[str, list[DeckCard]], DeckScreening]:
    forge_cards = _forge_cards()
    pools, sha = _held_out(corpus)
    eligible, excluded = screen_trophies(pools, forge_cards)
    if pairs > len(eligible):
        raise ValueError(
            f"Requested {pairs} distinct pairs, but only {len(eligible)} "
            f"{'FDN' if corpus == FDN_POOLS else 'TLA'} trophy decks passed screening"
        )
    selected = random.Random(seed).sample(eligible, pairs)
    return {pool.id: _deck_cards(pool.human_build) for pool in selected}, {
        "corpus": corpus,
        "corpus_sha256": sha,
        "forge_catalog_version": VERSION,
        "eligible_decks": len(eligible),
        "excluded_decks": excluded,
    }


def _forge_cards() -> set[str]:
    catalog = card_catalog_path()
    if not catalog.is_file():
        raise RuntimeError(
            "Run uv run python -m manabot.eval.forge.setup to index Forge cards."
        )
    return set(TypeAdapter(list[str]).validate_json(catalog.read_bytes(), strict=True))


def _held_out(corpus: str) -> tuple[Sequence[Pool], str]:
    manifest = load_manifest()
    fetch_data([corpus], manifest=manifest)
    sha = manifest.files[corpus].sha256
    return read_pools(ROOT / corpus, sha, "held_out"), sha


def _deck_cards(deck: dict[str, int]) -> list[DeckCard]:
    return [DeckCard(name=name, count=count) for name, count in sorted(deck.items())]


def random_pool_decks(pairs: int, seed: int) -> tuple[dict[str, list[DeckCard]], dict]:
    forge_cards = _forge_cards()
    catalog = {
        row["name"]: row["mana_cost"]
        for row in json.loads(card_definitions_json())
        if row.get("mana_cost") and "Land" not in row["types"]["types"]
    }
    rng = random.Random(seed)
    decks = {}
    screening = {}
    for offset, (name, corpus) in enumerate((("fdn", FDN_POOLS), ("tla", TLA_POOLS))):
        if offset >= pairs:
            break
        pools, sha = _held_out(corpus)
        stock = Counter()
        for pool in pools:
            # Never draft more copies than were seen together in a held-out pool.
            stock |= Counter(pool.cards)
        unsupported = set(unsupported_cards(sorted(stock)))
        playables = (stock.keys() & catalog.keys() & forge_cards) - unsupported
        choices = {}
        for colors in combinations(BASICS, 2):
            pips = {}
            for card in sorted(playables):
                cost = catalog[card]
                # Cost order is WUBRG, colorless, generic. Leave actual nonbasic
                # lands and spells with a colorless requirement out of this slice.
                if cost["cost"][5]:
                    continue
                need = Counter(
                    {c: n for c, n in zip(BASICS, cost["cost"][:5], strict=True) if n}
                )
                hybrid = cost.get("hybrid") or ()
                if not need.keys() <= set(colors) or any(
                    not set(symbol).intersection(colors) for symbol in hybrid
                ):
                    continue
                for symbol in hybrid:
                    suited = [c for c in colors if c in symbol]
                    for c in suited:
                        need[c] += 1 / len(suited)
                pips[card] = need
            staples = [
                [card for card, need in pips.items() if set(need) == {c}]
                for c in colors
            ]
            if all(staples) and sum(stock[card] for card in pips) >= 23:
                choices[colors] = pips, staples
        if not choices:
            raise ValueError(
                f"No two-color {name.upper()} decks can be built after screening"
            )
        screening[name] = {
            "corpus": corpus,
            "corpus_sha256": sha,
            "eligible_color_pairs": len(choices),
        }
        for i in range(offset, pairs, 2):
            colors = rng.choice(list(choices))
            pips, staples = choices[colors]
            cards = Counter(rng.choice(group) for group in staples)
            cards.update(
                rng.sample(list(pips), 21, counts=[stock[c] - cards[c] for c in pips])
            )
            weights = [
                sum(n * pips[card][color] for card, n in cards.items())
                for color in colors
            ]
            first = max(1, min(16, round(17 * weights[0] / sum(weights))))
            cards.update({BASICS[colors[0]]: first, BASICS[colors[1]]: 17 - first})
            decks[i] = (f"random-{name}-{i:03}", _deck_cards(cards))
    return dict(decks[i] for i in range(pairs)), {
        "forge_catalog_version": VERSION,
        "sets": screening,
    }
