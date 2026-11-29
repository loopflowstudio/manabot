# Open questions and assumptions (MTG-524)

Choices made with nobody present; each is reversible unless marked.

- **Hard to undo once Slice 3 freezes receipts:** `DeckSample.log_probability`
  is ordered-draw density for every `DeckBelief`; Task 2B's completer converts
  its multiset density by `log(R!/∏ r_c!)`. Alternative: tag `DeckBatch` with
  a `density_space`.
- **`experiments/deck_belief.py baselines` is added** though the Task lists
  only library modules and tests. Drop it if 2A should be library-only.
- The demo uses prefixes of one seed-0 shuffle per held-out deck and plays
  three land offers in the seed-42 authored TLA matchup before scoring.
  Each arm uses three decks and four rollouts per deck per action.
- **Hidden foretold count is "opponent exile count minus visible opponent
  exile cards"**, drawn on top of `known_main` (which is current evidence,
  matching the engine's `free` rule). Overcounts a non-foretold face-down
  exile card (`hob.rs`; none in TLA) until `Env.hidden_slot_classes`.
- **`pad_sideboard` pads with the first unlimited basic by name.**
- **No fitted mixture artifact is committed**; the fit takes 0.26 s.
- **The Sozin's Comet "without sightings" arm strips `class_sightings`** from
  the evidence instead of adding a belief flag.
- **Inclusion calibration tracks unknown main-deck copies.** A name predicts
  presence when a proposal includes a copy beyond the revealed count.
- Concept review options taken: `DeckBinding | None` (2a), safetensors (3a),
  demo kept (4a), Rust-free (5a). Review f1's deficit formula rejected — see
  plan finding 10.
