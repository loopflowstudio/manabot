"""Load playable deck populations for held-out checkpoint probes."""

from manabot.data import ROOT, fetch_data, load_manifest
from manabot.recipes.tla_trophy_pools import (
    POOLS as TLA_POOLS,
    deck,
    read_playable_pools,
)
import managym

FDN_POOLS = "experiments/data/mtg540/pools-v1/corpus.json"


def deck_populations(population: str) -> list[tuple[managym.Deck, ...]]:
    if population == "elemental":
        pack = "elemental-world-v2"
        return [
            tuple(
                managym.authored_deck_setup(pack, key).deck
                for key in managym.authored_deck_keys(pack)
            )
        ]
    paths = {"tla": [TLA_POOLS], "fdn": [FDN_POOLS], "tla-fdn": [TLA_POOLS, FDN_POOLS]}[
        population
    ]
    manifest = load_manifest()
    fetch_data(paths, manifest=manifest)
    groups = [
        tuple(
            deck(pool)
            for pool in read_playable_pools(
                ROOT / path, manifest.files[path].sha256, "held_out"
            )
        )
        for path in paths
    ]
    if any(len(decks) < 2 for decks in groups):
        raise ValueError(
            "each selected held-out population requires two playable decks"
        )
    return groups
