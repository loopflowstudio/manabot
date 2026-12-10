#!/usr/bin/env python3
"""Freeze and publish one set's 17Lands PremierDraft trophy and pool corpus.

    doppler run -p manabot -c prd -- \\
        uv run --extra artifacts python scripts/cards/refresh_trophy_corpus.py --set hob

A snapshot is written once. Every source draft becomes a pool whether or not
managym defines all its cards; the playable count is printed, and closure of a
set is what requires it to be complete (scripts/cards/coverage.py report).

The pools' distinct card names are committed under tests/fixtures/ so that check
runs without R2; --cards-only rewrites that list from an already frozen set.
"""

import argparse
import os
from pathlib import Path
import re
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
if not __package__:
    sys.path.insert(0, str(ROOT))

from experiments.tla_corpus import build_corpus, prefetch, source_url  # noqa: E402
from experiments.tla_pools import derive_pools  # noqa: E402
from manabot import data  # noqa: E402
from manabot.infra.files import atomic_json  # noqa: E402
from manabot.infra.identity import file_sha256  # noqa: E402
from manabot.pools import PoolCorpus  # noqa: E402
import managym  # noqa: E402
from scripts.cards.seventeen_lands import (  # noqa: E402
    trophy_corpus_paths,
    trophy_pool_cards_path,
)

R2_VARIABLES = ("R2_ACCOUNT_ID", "R2_ACCESS_KEY_ID", "R2_SECRET_ACCESS_KEY")


DATA_COMMAND = (
    "doppler run -p manabot -c prd -- uv run --extra artifacts python -m manabot.data"
)


def set_code(value: str) -> str:
    if not re.fullmatch(r"[a-z0-9]{3,5}", code := value.lower()):
        raise argparse.ArgumentTypeError(f"not a set code: {value}")
    return code


def positive(value: str) -> int:
    if (number := int(value)) < 1:
        raise argparse.ArgumentTypeError("must be at least 1")
    return number


def distinct_pool_cards(corpus: PoolCorpus) -> list[str]:
    """Every card name any pool holds or its human build plays, sorted."""
    return sorted(
        {name for pool in corpus.pools for name in (*pool.cards, *pool.human_build)}
    )


def write_pool_cards(code: str) -> None:
    """Record the local pools file's card names, bound to its exact bytes."""
    pools = data.ROOT / trophy_corpus_paths(code).pools
    cards = distinct_pool_cards(PoolCorpus.read(pools))
    record = trophy_pool_cards_path(code)
    atomic_json(
        data.ROOT / record, {"cards": cards, "pools_sha256": file_sha256(pools)}
    )
    print(f"wrote {len(cards):,} distinct pool cards to {record}")


def refresh(code: str, *, held_out: int = 100, publish: bool = True) -> None:
    paths = trophy_corpus_paths(code)
    manifest = data.load_manifest(data.MANIFEST)
    directories = " ".join(sorted({str(Path(path).parent) for path in paths}))
    if any(
        path in manifest.files or (data.ROOT / path).exists()
        for path in (paths.corpus, paths.pools)
    ):
        unpublished = any(
            path not in manifest.files and (data.ROOT / path).exists() for path in paths
        )
        verb = "publish" if unpublished else "fetch"
        raise SystemExit(
            f"No corpus written: {code} is already frozen; {verb} it with "
            f"`{DATA_COMMAND} {verb} {directories}`"
        )
    if publish and (missing := [v for v in R2_VARIABLES if not os.environ.get(v)]):
        raise SystemExit(
            f"Publishing needs {', '.join(missing)}: run under "
            "`doppler run -p manabot -c prd -- uv run --extra artifacts ...`, "
            "or pass --no-publish"
        )

    directory = (data.ROOT / paths.source).parent
    url = source_url(code.upper())
    try:
        source = prefetch(directory, url=url)
    except subprocess.CalledProcessError as error:
        raise SystemExit(
            f"No corpus written: could not download {url}\n{error.stderr.strip()}"
        ) from None
    corpus = build_corpus(
        data.ROOT / paths.games, source, target=None, expansion=code.upper()
    )
    snapshot = data.ROOT / paths.corpus
    partial = snapshot.with_suffix(".json.partial")
    snapshot.parent.mkdir(parents=True, exist_ok=True)
    atomic_json(partial, corpus.model_dump(mode="json"))
    pools = derive_pools(partial, held_out)
    pools_path = data.ROOT / paths.pools
    pools_path.parent.mkdir(parents=True, exist_ok=True)
    atomic_json(pools_path, pools.model_dump(mode="json"))
    partial.replace(snapshot)

    playable = 0
    unsupported: set[str] = set()
    for pool in pools.pools:
        missing_cards = managym.unsupported_cards([*pool.cards, *pool.human_build])
        playable += not missing_cards
        unsupported.update(missing_cards)
    held = sum(pool.split == "held_out" for pool in pools.pools)
    print(
        f"{code}: {len(corpus.trophies):,} trophies "
        f"({len(corpus.eligible):,} eligible); "
        f"{playable:,}/{len(pools.pools):,} pools playable ({held:,} held out)"
    )
    if unsupported:
        print(
            f"{code}: {len(unsupported)} unsupported cards: "
            + "; ".join(sorted(unsupported))
        )
    write_pool_cards(code)
    if publish:
        try:
            changed = data.publish_data(
                [str(data.ROOT / path) for path in paths], manifest_path=data.MANIFEST
            )
        except Exception as error:
            raise SystemExit(
                f"Built but not published: {error}\n"
                f"Retry with `{DATA_COMMAND} publish {directories}`"
            ) from error
        print(f"published {len(changed)} files to experiments/data.manifest.json")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--set", type=set_code, required=True, dest="code")
    parser.add_argument("--held-out", type=positive, default=100)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--no-publish", action="store_false", dest="publish", help="Build locally only"
    )
    mode.add_argument(
        "--cards-only",
        action="store_true",
        help="Rewrite the committed card list of an already frozen set",
    )
    args = parser.parse_args(argv)
    if args.cards_only:
        data.fetch_data(
            [str(data.ROOT / trophy_corpus_paths(args.code).pools)],
            manifest=data.load_manifest(data.MANIFEST),
        )
        write_pool_cards(args.code)
        return
    refresh(args.code, held_out=args.held_out, publish=args.publish)


if __name__ == "__main__":
    main()
