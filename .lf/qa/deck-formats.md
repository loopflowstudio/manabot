Read when the change touches deck formats or deck building (`managym/src/format/`, `managym/format.pyi`, `docs/deck-building.md`).

- The rules are a native submodule: `from managym.format import Limited,
  Constructed, SetLimited` against the checkout's `.so` with `uv run python`.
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
- A set list from `managym.set_cards(["tla"])` is definition records: take
  `c["registry_name"]`. It omits earlier-key reprints (*Lightning Strike*).
- Input edges worth repeating: unknown name, token name, `min_cards` 0/1001,
  `max_copies` 0, `max_sideboard` -1, `unlimited` outside `cards`, wrong array
  width or rank, float dtype, negative counts, cap below `min_cards`, a zero
  count in a dict (an issue, `count`) versus a negative one (`ValueError`).
