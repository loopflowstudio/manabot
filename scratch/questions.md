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
  exile cards"**, drawn on top of `known_main`. `known_main` includes seen
  history, so a seen-then-hidden-then-foretold bearer forces a phantom copy
  (zero support for a true 1-copy deck) until the engine exposes it. Overcounts a non-foretold face-down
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
- Second concept review options taken: belief-owned `log_probability` (1a),
  delete `DeckEvidence.off_format` (2a; the Task brief listed the field, kept
  behavior instead — changes the evidence digest, hard to undo after Slice 3),
  validation in `hypothesized_worlds` (3a), `samples=0` baselines (4a).
- Offline likelihood raises `ValueError` when copy caps or class sightings
  change the draw mask. Sampling supports both. The mixture posterior uses
  all proven in-format main-deck copies. The native copy mask alone clamps
  totals to the cap.
- The Foretell comparison uses sampling seed 2. With the new evidence digest,
  this seed gives four proposals per belief that miss Comet when the sighting
  is removed.
- Third concept review options taken: shared `residual_counts` and the
  exact `log P - log(R!/∏ r_c!)` contract (1a), symmetric public main-size
  excuse plus `ClassSighting` validation with sorted bearer names (2a).
  Sorted names fix the sighting digest form before Slice 3 freezes receipts.
- The compress pass shares inclusion calibration between the hand and deck
  scorers. New hand reports fingerprint that shared code with the evaluator.
