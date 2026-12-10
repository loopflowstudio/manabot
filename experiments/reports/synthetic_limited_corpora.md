# Frozen 40-card Limited deck corpora for zero-17Lands sets (FIN, MSH, SPM, TMT, HOB)

**Exploratory (design ready; run pending).** Build a reproducible, zero-17Lands
40-card Limited deck synthesizer (`manabot/recipes/limited_synthesis.py`) and
freeze 4,000-pool (`3,600 train` / `400 held_out`) `PoolCorpus` archives for all
five complete non-17Lands sets on `main` (`FIN`, `MSH`, `SPM`, `TMT`, `HOB`),
unlocking all nine complete sets (`FDN`, `VOW`, `FRA`, `TLA`, `FIN`, `MSH`,
`SPM`, `TMT`, `HOB`) uniformly through `manabot.recipes.limited_pools.corpus_input()`.

## Design

- **Control & calibration:** Run the identical zero-17Lands synthesizer on `TLA`
  (using only `managym` card definitions and Play Booster collation) and compare
  deck macro statistics (land count, creature ratio, mana curve, nonbasic lands,
  copy multiplicity, card coverage) and `native-v4` vs `native-v4` smoke games
  against the frozen 17Lands `TLA` trophy corpus (`experiments/data/mtg409/pools-v2/corpus.json`).
- **Synthesis approach:**
  - Uses native Play Booster opening (`managym.format.BoosterCollation.of_set(code, arena=True)`)
    when a set's full collation is authored (`TMT`, `HOB`, and the `TLA` calibration control);
  - Uses exact expected per-pack sheet weights from `managym/cards/src/collation/<set>.json`
    restricted to authored booster cards when bonus-sheet cards are partially unauthored (`FIN`);
  - Uses set-catalog sampling (`managym.set_cards` / `Limited.of_boosters`) with
    legendary rarity downweighting and soft copy decay when no collation table exists (`MSH`, `SPM`).
  - Balances all 10 two-color guilds evenly across the 4,000-pool corpus (400 per guild,
    split 90/10 via `mtg-282-held-out-v1` so every guild has ~360 train and ~40 held-out decks),
    with a 20% single-pip splash rate (and 2% five-color fixing rate on sets containing
    4+-color cards such as `SPM`'s `Cosmic Spider-Man`) to cover multi-color bombs cleanly.
  - Sculpts 40-card decks to real Limited land counts (`16`/`17`/`18`), creature share
    (`56%–70%` of spells), mana curve (peaking at MV 2–3), on-color nonbasic fixing lands,
    and Karsten pip-weighted basic-land mana bases with zero uncastable spells.
- **Validation & budget:** Pure local sequential CPU (`$0.00` GPU rental).
  - Structural checks across all 4,000 decks per set: format legality (`0` issues),
    exact 40-card size, 16–18 lands, zero uncastable spells, all 10 guilds in both splits,
    and playable card-file coverage.
  - Sequential CPU `native-v4` vs `native-v4` heuristic smoke games: 32 disjoint held-out
    paired deals (64 games per set; 320 games across the 5 target sets plus 64 synthetic-TLA
    and 64 real-TLA calibration games) with `ScalarCapture` replay verification on 8 games/set.
- **Strongest confound:** Synthetic decks match real Limited structural distributions
  (curve, colors, creature ratio, rarity) without knowing within-color card power or
  synergy strength (the ~51%–65% gap left by `E0` `color-bridge`). Real 17Lands trophy
  decks concentrate higher win-rate commons/uncommons and tighter archetype synergies, so
  synthetic corpora are calibrated for training/evaluation breadth across new sets rather
  than exact metagame frequency fidelity.

## Results

_Pending `experiment-run`: run `uv run python -m experiments.synthetic_limited_corpora all --publish`._
