#!/usr/bin/env python3
"""Query the compact `use_when` knowledge index before scanning large docs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import re

import yaml

ROOT = Path(__file__).resolve().parents[1]
INDEX_PATH = ROOT / "docs/knowledge_index.yaml"


def load_entries(index_path: Path = INDEX_PATH) -> list[dict[str, object]]:
    data = yaml.safe_load(index_path.read_text())
    entries = data.get("entries", [])
    if not isinstance(entries, list):
        raise ValueError(f"{index_path}: entries must be a list")
    return entries


def search_entries(
    query: str,
    entries: list[dict[str, object]],
    *,
    limit: int = 6,
) -> list[dict[str, object]]:
    terms = [t for t in re.findall(r"[a-z0-9_.-]+", query.lower()) if len(t) >= 2]
    scored: list[tuple[int, dict[str, object]]] = []
    for entry in entries:
        eid = str(entry.get("id", "")).lower()
        use_when = str(entry.get("use_when", "")).lower()
        summary = str(entry.get("summary", "")).lower()
        path = str(entry.get("path", "")).lower()
        tags = " ".join(str(t).lower() for t in entry.get("tags", []))
        score = 0
        for term in terms:
            if term in eid or term in tags:
                score += 4
            if term in use_when:
                score += 3
            if term in path:
                score += 2
            if term in summary:
                score += 1
        if score > 0:
            scored.append((score, entry))
    scored.sort(key=lambda pair: (-pair[0], str(pair[1].get("id", ""))))
    return [entry for _, entry in scored[:limit]]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)
    p_list = sub.add_parser("list", help="List all entries with id, path, and use_when")
    p_list.add_argument("--json", action="store_true")
    p_search = sub.add_parser("search", help="Search entries by topic/keywords")
    p_search.add_argument("query")
    p_search.add_argument("--limit", type=int, default=6)
    p_search.add_argument("--json", action="store_true")
    args = parser.parse_args()

    entries = load_entries()
    selected = entries if args.cmd == "list" else search_entries(args.query, entries, limit=args.limit)
    if args.json:
        print(json.dumps(selected, indent=2))
        return 0
    if not selected:
        print("No matching index entries. Run `list` to view all entries.")
        return 0
    for entry in selected:
        print(f"- [{entry['id']}] {entry['path']}")
        print(f"  use_when: {entry['use_when']}")
        print(f"  summary:  {entry['summary']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
