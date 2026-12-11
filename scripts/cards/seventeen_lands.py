"""17Lands facts shared by collation checks and trophy corpora (stdlib only)."""

from typing import NamedTuple

# 17Lands writes some non-ASCII card names with `?`.
CARD_NAMES = {"Bespoke B?": "Bespoke Bō"}


class TrophyCorpus(NamedTuple):
    """Repository-relative paths of one set's frozen trophy and pool corpus."""

    source: str
    games: str
    corpus: str
    pools: str


def _paths(corpus_dir: str, pools: str, source_dir: str | None = None) -> TrophyCorpus:
    data = "experiments/data"
    source_dir = source_dir or corpus_dir
    return TrophyCorpus(
        f"{data}/{source_dir}/source.json",
        f"{data}/{source_dir}/games.csv.gz",
        f"{data}/{corpus_dir}/corpus.json",
        f"{data}/{pools}/corpus.json",
    )


# Frozen before the per-set layout; never renamed or duplicated.
_LEGACY = {
    "fdn": _paths("mtg540/corpus-v1", "mtg540/pools-v1"),
    "tla": _paths("mtg409/corpus-v1", "mtg409/pools-v2", "mtg213/corpus-v1"),
}


def trophy_pool_cards_path(code: str) -> str:
    """Committed distinct card names of one set's frozen pools, for offline checks."""
    return f"tests/fixtures/trophy_pool_cards/{code}.json"


def trophy_corpus_paths(code: str) -> TrophyCorpus:
    return _LEGACY.get(code) or _paths(f"{code}/corpus-v1", f"{code}/pools-v1")
