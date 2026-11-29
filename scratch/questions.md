# Open questions — MTG-505

Choices made without anyone to ask (most from the pre-build concept review);
each is reversible before the PR lands, but the first fixes replay wire keys.

- Decided in ship-review (2026-11-28): two constructors —
  `create_token(key, controller)` and
  `move_to_battlefield(player, name, zone="library", ...)`, flat JSON —
  replacing `add_to_battlefield` and `add_from_library`.
- Decided in ship-review round 2 (2026-11-28): add `zone="hand_or_library"`
  (prefer library; if taken from hand, quietly replace the hand card with a
  random card from library), expose token stats/colors/keywords/text in Python
  catalog discovery, drop the pre-existing Academy History truncation, and keep
  the `ready=True` (`entry_turn = 0`) and Saga (1 lore counter, no chapter I)
  defaults (`1a`).
- A batch whose later edit strands an added Aura is refused. Alternative:
  check at installation and let the next SBA drop it.
- `ready=True` means already on board before this turn (`entry_turn = 0`).
  Alternative: always `entry_turn = turn_number`.
- `move_to_battlefield(..., zone="library")` takes the bottom-most unpinned,
  unknown copy, falling back to the bottom-most. Alternative: always bottom-most.
- A Saga enters with one lore counter and chapter I does not trigger.
  Alternative: zero counters, so the next precombat main triggers chapter I.
- A Clone enters uncopied (0/0); no copy target can be named.
- One token per `create_token` edit; no `count` argument.
- Pass 7 exposes printed token characteristics through
  `managym.token_definitions()`. Pass its `key` to `create_token`.
- If all remaining library cards are known or pinned, the hand replacement
  samples the whole library. A publicly known replacement carries that
  knowledge into the hand, as for a known library draw.
- Quiet edits record their zone moves in card capture with the ordinary
  `capture_object_move` (no `cause = "edit"`), so retained statistics match
  live ones; the edit boundary is already in `GameInputs.interventions`.
- An automatic hand replacement runs after the whole batch and takes only
  from cards that were in the library before the batch (pass 8, concept
  review option 1a). Alternative (1b): also fall back to a card the same batch
  bottomed with `move_permanent` when the pre-batch library is empty.
- The Pass 8 steers (comments `58e79334` and `8ddb6f5f`) replaced the
  combined zone with `zone=None` and fixed the six search tiers. Ship review
  reads the wire spelling `"zone": null` for automatic selection alongside
  the four explicit zone strings in `managym-snapshot-v1` journals.
- The compress pass treats the order of eligible refill cards and the RNG
  index draw as part of replay compatibility.
