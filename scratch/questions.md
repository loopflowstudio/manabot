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

# Open questions and assumptions (MTG-525)

Kickoff choices made with nobody present; each is reversible.

- **The 3.45 target may be refuted.** A plain counts→next-card MLP plateaus at
  3.63 nats per draw at K = 12 on held-out decks (mixture 3.733) and overfits
  within 15 s. The committed bar is kept as the Task states it.
- Trajectory training uses the native heuristic on both seats; the frozen w64
  policy (`tla_trophies_floor/tau-x2@40902` update 800) is the cross-policy
  surface and the frozen-encoder source. Checked first in Pass 1; if it does
  not open, the shift surface falls back to the native random policy.
- Arms run as local Etude training jobs on CPU (USD 0), three seeds each.
- The frozen encoder is compared on the uniform path only.
- The 20 named removal spells and bombs are a hand-picked committed list.
- Real-game results are bucketed by K; K ≥ 28 is about 1.3% of evidence states.
- Sampling metrics use 128 samples at K ∈ {0, 12}.
- The sort order uses mana-cost colours, not full colour identity, because
  `manabot` cannot import Academy's `colors`.
- Concept review (b04573e43) options taken: host capacities (1a), bind by
  definition key (2a), Torch-free `belief/deck_completion.py` (3a), soft
  next-card targets at weight 0.1 (4a), read `known_decklist` every decision
  and pair the 873rd pool with pool 0 (5a).
- **Hard to undo once Slice 3 reads `deck-completer/v1`:** binding by
  definition key across formats (2a). Alternative: refuse any other
  `format_identity` (2b).
- Uniform training samples K from 0 through N − 1. A fully revealed
  deck contributes zero residual and next-card supervision.
- The EM posterior context stayed a local probe. It improved K = 12
  slightly and worsened the pooled K = 0 and K = 12 validation loss.
- Each trajectory validation uses a seed-0 draw with replacement from
  distinct states, matched to the uniform validation row count (two reveals
  per validation pool). Mix validates on both sets. Rows with no residual
  or a hidden-exile sighting do not supply a density target.
- The 12 CPU run declarations carry a USD 0.80 limit each (USD 9.60
  total). This pass ran them locally with zero rental cost.

Report choices made before scoring:

- Use the admitted frozen w64 checkpoint's highest-scored action with its
  saved 64-slot observation configuration. Scoring batches 16 active games
  per forward on CPU.
- Density includes every distinct state without hidden-exile sightings and
  averages learned losses across the three fits. Calibration uses seed 0,
  the first sighting-free root per target at each exact K, and 128 proposals.
- Check feasibility at up to four roots per game, one in each band starting
  at K = 0, 4, 12 and 20. Prefer the first hidden-exile root where one occurs
  in that band. Use seed 0 and 16 proposals per belief at each root.
- Read published, manifest-verified checkpoints when installed and local
  Etude receipts otherwise. Keep the EM fit on the original full train
  split to reproduce the established comparator.
- A deck's colour pair consists of its two most represented printed colours
  among nonland copies. Ties use WUBRG order. The categorical 80% set
  includes tied categories at its cutoff.

Demo choices:

- Replay the existing authored matchup at game seed 42 under both decklist
  settings. `--seed` seeds deck proposals and rollouts. The four learned
  checkpoints use fit seed 0.
- Score the open decklist with three determinizations and four random
  rollouts per determination, matching the 12 rollouts per action budget
  of each closed belief.

Post-implementation concept review (7584f7c0e) options taken: explicit
`save_deck_completer(completer, path, metadata)` with file-SHA identity kept
for unmodified loads (1a — **hard to undo once Slice 3 calls it**; alternative
1b keeps mutable `model.metadata`), `log_probabilities` on
`ScorableDeckBelief` (2a), one collection policy callable (3a), `basics` on
`DeckAxis` and `max_basics` defaulting to `fmt.min_cards` (4a).

## Pass 5 choices

- Writing a checkpoint preserves the live model's identity. The file digest
  becomes the model's identity when the checkpoint is loaded.
- The sequential native heuristic keeps independent state for each seat and
  resets through the collection callback before each game. The first four fit
  games reproduced all 104 published snapshot rows.

## Compress pass

- I kept the published fits and held-out report. The shared copy budget corrects
  training rows with known sideboard cards. A scan of the published snapshots
  found zero such rows among all 97,872 fit and validation states.
- Across both copy-limit settings, 768 seeded floor, mixture and learned decks
  and their log densities matched `8539dacb7` exactly, including sightings.

## Sync to main

- Adopted `UniformDeckBelief`, `HiddenSlot`, the native `KnownDecklist`
  binding and multiset scoring from merged MTG-524 for all three beliefs.
  The shared sideboard fill keeps the first unlimited basic by name.
- New snapshot collection uses the native additional hidden-slot count.
  The saved `hidden_exile` field keeps its spelling so existing snapshots
  still load. The published report and checkpoints retain their original
  engine, seed and scoring provenance.
