# Questions and assumptions (MTG-548)

Assumptions taken at kickoff with nobody present; each is reversible.

1. **`ObservationConfig` stays flat.** The one definition of the limits is the
   native `managym.ObservationLimits`; `ObservationConfig.max_*` is its
   serialized spelling and `ObservationConfig.limits` the derived value. A
   nested `limits` field was passed over because it changes every stored dump
   and removes published fields on `0.3.x`. If a nested field is wanted, it is
   a `0.4.0` change.
2. **An omitted relation or effect limit uses its runtime default.**
   Released checkpoints and frozen regimes therefore run with
   more relation rows on this revision. The only games this changes are ones
   that ended in a capacity error.
3. **`experiments/opponent_memory.py` is treated as frozen** and gets an
   explicit `max_permanents_per_player=40`. If it is a standing experiment, drop
   the pin.
4. **`elemental_self_play()` keeps 40 permanents** (revised after the concept
   review): it mirrors frozen `elemental-long-183-v1` and runs padded. Moving
   it to 256 with `bucketed_shapes=True` was passed over.
5. **`KNOWN_LIBRARY_ROWS` is left as an engine-state bound**, outside the
   limits configuration.
6. **`focus_objects` is a layout parameter, not a limit** (concept review F1;
   fixes `managym`'s 0.3.x API shape once shipped).
7. **Format-1 batch archives keep flat wire keys** with legacy 64/128/4096/2048
   decode defaults; no format bump.
8. **Gathering a mix of overflow modes preserves first-legal provenance.**
   If any selected row was encoded with first-legal, the gathered batch records
   first-legal. Strict rows fit their limits and would be identical in either mode.
9. **An empty slice keeps a zero-row gather from its first source batch.**
   This preserves the layout and overflow mode in captures without retaining
   any game rows. A selection serialized with only a layout still restores
   using the original default overflow mode.

Noticed, not planned:

- Resuming or warm-starting a run under larger object limits than it began
  with (what MTG-540 would need for 96 → 256 mid-run) is sound for
  `masked_mean` models and not for `historical_mean` or belief models. Nothing
  checks it today.
