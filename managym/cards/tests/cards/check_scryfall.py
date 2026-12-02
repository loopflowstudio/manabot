"""Check every card and token Scryfall id against Scryfall (network).

Maintenance only: never run in CI or at game time. For each world pool row,
fetch `https://api.scryfall.com/cards/<scryfall_id>` and confirm the printed
name (plus "Token" for an unnamed token, CR 111.4) and that the printing's set
is the one the definition's key names (`<set>.<card>`; tokens, keyed
`token.*`, must be token printings). A token with no printing has no id and
is skipped. Rebuild the extension after card changes so the pool is current.

Usage: uv run python managym/cards/tests/cards/check_scryfall.py
"""

from __future__ import annotations

import json
import sys
import time
import urllib.request

import managym

USER_AGENT = "manabot-research/0.1"
WORLD_POOL = "world"


def fetch(scryfall_id: str) -> dict:
    request = urllib.request.Request(
        f"https://api.scryfall.com/cards/{scryfall_id}",
        headers={"User-Agent": USER_AGENT, "Accept": "application/json"},
    )
    with urllib.request.urlopen(request, timeout=30) as response:
        return json.load(response)


# Tokens whose creating text names them (CR 111.4); the cards crate's
# `unnamed_tokens_are_named_for_their_subtypes` pins the same names.
NAMED_TOKENS = {
    "token.ajanis_pridemate",
    "token.ballistic_boulder",
    "token.boo",
    "token.cadet",
    "token.komas_coil",
    "token.marit_lage",
    "token.scion_of_the_deep",
    "token.tarmogoyf",
    "token.zeppelin",
}


def expected_name(key: str, title: str) -> str:
    """Scryfall titles an unnamed token by its subtypes; its game name adds
    "Token" (CR 111.4). A card or named token keeps the title."""
    if key.startswith("token.") and key not in NAMED_TOKENS:
        return f"{title} Token"
    return title


def problems(row: dict, card: dict) -> list[str]:
    out = []
    key_set = row["key"].split(".", 1)[0]
    if row["registry_name"] != expected_name(row["key"], card["name"]):
        out.append(f"name is {card['name']!r}")
    if key_set == "token":
        if card.get("layout") not in ("token", "double_faced_token"):
            out.append(f"printing {card['set']} is not a token")
    elif card["set"] != key_set:
        out.append(f"printing is from {card['set']!r}")
    return out


def main() -> int:
    failures = 0
    # Rules fixtures have no key and no printing; an unprinted token has no id.
    rows = [
        row
        for row in managym.content_pool(WORLD_POOL)["definitions"]
        if row["key"] and row["scryfall_id"]
    ]
    for row in sorted(rows, key=lambda row: row["key"]):
        card = fetch(row["scryfall_id"])
        for problem in problems(row, card):
            failures += 1
            print(f"{row['key']}: {problem}")
        time.sleep(0.1)  # Scryfall asks for at most ten requests a second.
    print(f"checked {len(rows)} definitions, {failures} problems")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
