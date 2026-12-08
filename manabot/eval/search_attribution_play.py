"""Canonical play callbacks for search runs that attribute lift to decisions."""

import os
from pathlib import Path

from etude.eval.records import Match
from etude.eval.result import Result
from etude.spec import Input

from manabot.data import load_manifest
from manabot.eval.pairing import PairingSpec
from manabot.eval.probe_decks import FDN_POOLS
from manabot.eval.search_benchmark import SearchDeal, play_search_match, search_pairing
from manabot.recipes.tla_trophy_pools import ROOT


def fdn_input() -> Input:
    entry = load_manifest().files[FDN_POOLS]
    return Input(
        name="fdn_pools.json",
        key=f"sha256/{entry.sha256}",
        sha256=entry.sha256,
        size_bytes=entry.bytes,
        uri=(ROOT / FDN_POOLS).as_uri(),
    )


def fdn_pairing(deal: SearchDeal) -> PairingSpec:
    directory = os.environ.get("ETUDE_INPUTS_DIR")
    path = Path(directory) / "fdn_pools.json" if directory else ROOT / FDN_POOLS
    return search_pairing(deal, corpus=fdn_input(), path=path)


def require_full_offers(result: Result) -> Result:
    if any(
        row["root_truncated"] or row["truncated_decisions"]
        for row in result.tables["search_decisions"]
    ):
        raise ValueError(
            "search attribution requires every native offer at roots and rollout steps"
        )
    return result


def play_tla(match: Match[SearchDeal]) -> Result:
    return require_full_offers(play_search_match(match))


def play_fdn(match: Match[SearchDeal]) -> Result:
    return require_full_offers(play_search_match(match, pairing=fdn_pairing))
