"""Screen and schedule identical decks for the Forge and reconstruction arms."""

from collections.abc import Collection, Iterator, Sequence
from dataclasses import dataclass
import random
from typing import TypedDict

from pydantic import TypeAdapter

from manabot.data import ROOT, fetch_data, load_manifest
from manabot.eval.forge.protocol import DeckCard, ForgeMC, GameRequest
from manabot.eval.forge.setup import VERSION, card_catalog_path
from manabot.eval.probe_decks import FDN_POOLS
from manabot.pools import Pool
from manabot.recipes.tla_trophy_pools import read_pools
from managym import unsupported_cards


@dataclass(frozen=True)
class ScheduledPair:
    deck_id: str
    seed: int
    deck: list[DeckCard]

    def games(self, forge_mc: ForgeMC = "off") -> Iterator[GameRequest]:
        for seat in (0, 1):
            yield GameRequest(
                seed=self.seed,
                seat=seat,
                decks=(self.deck, self.deck),
                forge_mc=forge_mc,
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
    pairs: int, seed: int
) -> tuple[dict[str, list[DeckCard]], DeckScreening]:
    catalog = card_catalog_path()
    if not catalog.is_file():
        raise RuntimeError(
            "Run uv run python -m manabot.eval.forge.setup to index Forge cards."
        )
    forge_cards = TypeAdapter(list[str]).validate_json(
        catalog.read_bytes(), strict=True
    )
    manifest = load_manifest()
    fetch_data([FDN_POOLS], manifest=manifest)
    sha = manifest.files[FDN_POOLS].sha256
    pools = read_pools(ROOT / FDN_POOLS, sha, "held_out")
    eligible, excluded = screen_trophies(pools, forge_cards)
    if pairs > len(eligible):
        raise ValueError(
            f"Requested {pairs} distinct pairs, but only {len(eligible)} FDN trophy decks passed screening"
        )
    selected = random.Random(seed).sample(eligible, pairs)
    decks = {
        pool.id: [
            DeckCard(name=name, count=count)
            for name, count in sorted(pool.human_build.items())
        ]
        for pool in selected
    }
    return decks, {
        "corpus": FDN_POOLS,
        "corpus_sha256": sha,
        "forge_catalog_version": VERSION,
        "eligible_decks": len(eligible),
        "excluded_decks": excluded,
    }
