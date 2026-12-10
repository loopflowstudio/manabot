#!/usr/bin/env python3
"""Freeze and publish one set's 17Lands PremierDraft trophy and pool corpus.

    doppler run -p manabot -c prd -- \\
        uv run --extra artifacts python scripts/cards/refresh_trophy_corpus.py --set hob

A snapshot is written once. Every source draft becomes a pool whether or not
managym defines all its cards; the playable count is printed, and closure of a
set is what requires it to be complete (tests/training/test_trophy_corpora.py).
"""

import argparse
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
if not __package__:
    sys.path.insert(0, str(ROOT))

from experiments.tla_corpus import build_corpus, prefetch, source_url  # noqa: E402
from experiments.tla_pools import derive_pools  # noqa: E402
from manabot import data  # noqa: E402
from manabot.infra.files import atomic_json  # noqa: E402
import managym  # noqa: E402
from scripts.cards.seventeen_lands import trophy_corpus_paths  # noqa: E402

R2_VARIABLES = ("R2_ACCOUNT_ID", "R2_ACCESS_KEY_ID", "R2_SECRET_ACCESS_KEY")


def refresh(code: str, *, held_out: int = 100, publish: bool = True) -> None:
    paths = trophy_corpus_paths(code)
    manifest = data.load_manifest(data.MANIFEST)
    for path in (paths.corpus, paths.pools):
        if path in manifest.files or (data.ROOT / path).exists():
            raise SystemExit(
                f"No corpus written: {path} is already frozen; choose a new "
                "versioned directory, or publish a local build with "
                f"`manabot.data publish {Path(path).parent}`"
            )
    if publish and (missing := [v for v in R2_VARIABLES if not os.environ.get(v)]):
        raise SystemExit(
            f"Publishing needs {', '.join(missing)}: run under "
            "`doppler run -p manabot -c prd -- uv run --extra artifacts ...`, "
            "or pass --no-publish"
        )

    directory = (data.ROOT / paths.source).parent
    source = prefetch(directory, url=source_url(code.upper()))
    corpus = build_corpus(
        data.ROOT / paths.games, source, target=None, expansion=code.upper()
    )
    if not corpus.trophies:
        raise SystemExit(f"No corpus written: {code} has no completed trophies")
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
            + ", ".join(sorted(unsupported))
        )
    if publish:
        changed = data.publish_data(
            [str(data.ROOT / path) for path in paths], manifest_path=data.MANIFEST
        )
        print(f"published {len(changed)} files to experiments/data.manifest.json")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--set", type=str.lower, required=True, dest="code")
    parser.add_argument("--held-out", type=int, default=100)
    parser.add_argument(
        "--no-publish", action="store_false", dest="publish", help="Build locally only"
    )
    args = parser.parse_args(argv)
    refresh(args.code, held_out=args.held_out, publish=args.publish)


if __name__ == "__main__":
    main()
