Read when the change touches deck formats or deck building (`managym/src/format/`, `managym/format.pyi`, `docs/deck-building.md`).

- The rules are a native submodule: `from managym.format import Limited,
  Constructed` against the checkout's `.so` with `uv run python`.
  Card indices for the array forms come from
  `[d["name"] for d in json.loads(managym.card_definitions_json())]`.
- Run the guide's examples as written: extract the fenced ```python blocks
  under `## Constructed and set-level Limited` into `.runs/` files and run them;
  the first prints the ```text block beneath it, and the masking block appended
  to it runs silently (it asserts against native offers).
- A builder's journey: start from zero `[64, CARD_DEFINITION_COUNT]` int32
  decks, repeatedly call `fmt.available(decks)`, add a random offered card per
  row and stop some rows once `can_stop`. Every finished row must pass
  `fmt.legal` and give no `fmt.issues({name: count})`. Under 1 s for 64 rows.
- A built deck plays: `managym.Env(seed=1, player_policies=("random",
  "random"))`, `reset` with two `PlayerConfig(name, deck,
  world=managym.WORLD_SETUP)`, then `step(None)` (a built-in chooser rejects an
  action index) until done; about 100 steps.
- `managym.set_cards(["tla"])` returns definition records including the
  reprinted Lightning Strike with its original key. `Constructed.of_sets(["tla"])`
  admits the 286 TLA cards. `Limited.of_boosters(["tla"])` admits 347, including
  Force of Negation from the TLE Source Material sheet. Verify Aang, Air Nomad
  stays outside the TLA booster pool. Check that unknown set codes, empty set
  lists and bare strings raise errors.
- `Limited.of_boosters(["fra"])` admits 295 (285 FRA + 10 SPG guests);
  `Constructed.of_sets(["fra"])` admits the 285 without guests. The FRA
  trophy corpus (`../manabot.fra-and-vow-training/experiments/data/fra/pools-v1/corpus.json`,
  5,731 pools) uses exactly those 295 names; every `human_build` passes with
  `pool=CardPool(row["cards"])` in about 0.5 s. Set codes are lowercase
  (`["FRA"]` is "unknown booster set").
- Pools: array methods take `pools=` int32 `[n, cards]`; `issues` and
  `build` take a `managym.CardPool` (`CardPool.from_counts(row)`), not a dict.
  A 0.2.6-style positional `Limited().available(pools, decks)` emits a
  `DeprecationWarning` and returns the same offers as the decks-first call.
- With one main-deck slot left and six copies still in the pool, Limited
  offers one. A basic listed in `Constructed(cards, include_basics=False)`
  raises `ValueError`.
- Input edges worth repeating: unknown name, token name, `min_cards` 0/1001,
  `max_copies` 0, `max_sideboard` -1, `unlimited` outside `cards`, wrong array
  width or rank, float dtype, negative counts, cap below `min_cards`, a zero
  count in a dict (an issue, `count`) versus a negative one (`ValueError`).
- `BoosterCollation` (`## Booster collation` guide section): run its fenced
  example as written (expected output is in the guide). `CardPool` has no
  `==`, so compare `.cards`. `sets()` lists only openable sets; `of_set("fin")`,
  unknown or uppercase codes raise `ValueError`; negative seed/count raise
  `OverflowError`. Each set opens in milliseconds and every sealed pool builds
  under both `Limited()` and `Limited.of_boosters([set])`.
- Collation tables: `refresh_collation.py --set <set>` then
  `python -m scripts.cards.validate_collation --table --set <set>`. A set whose
  pin and sources are unchanged regenerates byte-identical; an older pin only
  restamps `source`, so restore it. `--refresh --set <set>` needs the 17Lands
  CSV (cached in `.cache/17lands/`) and leaves other fixture samples alone.
  `spm` `five_color_commons` is expected to fail.
- The guide's blocks build on each other; concatenate a block with the earlier
  ones it uses names from.
