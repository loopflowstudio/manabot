# Questions

Questions raised during planning.

- Collapsed `SetLimited` into `Limited(cards=None)` with decks-first methods (`available(decks, max_cards=None, *, pools=None)`, `legal(decks, *, pools=None)`, `issues(deck, *, pool=None)`). Publication review restored the 0.2.6 pool-first positional calls with a deprecation warning targeting 0.3.0. Both call forms use the same slot-clipped offers.
- Both formats clip finite offers to the slots left, including pool-based Limited.
- `Constructed(include_basics=True)` by default; `SetLimited` always includes basics. Hard to change once shipped.
- The array forms cover the main deck only; sideboard rules live in `issues(Deck)`. Do deck beliefs need sideboard rows?
- `Constructed(..., max_sideboard=...)`: does it accept `None` (no sideboard cap) and `0` (forbids sideboard), and should an upper bound apply?

Implementation choices for review:

- A sideboard cap accepts zero and None. Caps above 1,000 are accepted because the total setup limit applies independently.
- `include_basics=False` rejects a basic explicitly listed in `cards`. For `Constructed.of_sets`, filter basics out of the generated card list so the option can be used with sets that print them.
- Limited's dict diagnostics now go through the Deck path (codes and wording unchanged, section becomes "main", rules fixtures no longer double-report).
- The compression pass treats the order of returned issues as observable. Named-deck copy violations stay in card-definition order.
- Limited keeps unsigned input counts. Copy offers always fit in signed int32 because the build cap bounds them.
- Named-deck size checks count every submitted copy. A card-name error can appear alongside a size violation for the same deck.
- Concept review Q1 (shipping makes it irreversible on 0.2.x): should unscoped `Limited().cards`/`.unlimited` stay world-eligible arrays (1a, as built plus a doc note) or become `None` (1b)? 1a was taken. Ship-review must confirm.
- Concept review Q2: set codes stay lowercase (2a). Should `set_cards(["TLA"])` raise for an unknown set, like `of_sets` does, instead of returning `[]`?
- The booster lookup takes the product's set code. It maps TLE Source Material printings by Scryfall printing ID into `tla`; `tle` alone raises because it has no standalone booster pool. Other booster membership follows Scryfall's flag and the catalog's explicit bonus-sheet pairings.
- Pass 8 used fallback 1b. Excluding Starter Collection and Beginner Box tags removed 105 Foundations booster cards that also ship in those boxes. A numeric collector cutoff of 300 matched FDN and TLA by Oracle ID but lost four FIN cards and added five outside the BRO flagged pool. Unflagged sets require a verified card list.
- Scryfall classifies `acr` as `draft_innovation` and `plst` as `masters`. The index excludes both explicitly. The set-type allowlist also drops existing entries for alchemy, masterpiece, funny and starter products. [Wizards describes Assassin's Creed as a non-draftable Beyond Booster product.](https://magic.wizards.com/en/news/feature/collecting-assassins-creed)
- The catalog refresh uses the existing Source Material inventory as the authority for TLE printing IDs. The five whole-sheet pairings and their source links live in the refresh script.
