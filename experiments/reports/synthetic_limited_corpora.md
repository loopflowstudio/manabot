# Frozen 40-card Limited deck corpora for zero-17Lands sets (FIN, MSH, SPM, TMT, HOB)

All five complete non-17Lands sets on `main` (`FIN`, `MSH`, `SPM`, `TMT`, `HOB`) now have deterministic, frozen 4,000-pool (`3,600 train` / `400 held_out`) 40-card Limited corpora published to R2 and wired into `experiments/data.manifest.json`. Together with the four 17Lands trophy sets (`FDN`, `VOW`, `FRA`, `TLA`), curriculum training and cross-set Scene evaluation can now address all nine complete sets uniformly through `manabot.recipes.limited_pools.corpus_input()`.

Across all 20,000 synthesized decks, every deck is format-legal (`0` issues), exactly 40 cards, 16–18 lands, and 100% castable from its own mana base, covering **100.0% of playable nonbasic cards in every target set** (`1,190/1,190` unique cards across the five sets) with all ten two-color guilds balanced in both splits. In local sequential CPU `native-v4` heuristic smoke games (32 disjoint held-out paired deals = 64 games per set, `$0.00` GPU spend), `FIN`, `SPM`, `TMT`, and `HOB` completed `256/256` games with zero errors and `32/32` verified replays. `MSH` completed `63/64` games (`8/8` verified replays) and exposed one real `managym` engine bug on a legal Teamwork + filter-land board (`deal=2 swap=0 seed=79204`, filed as engine defect Task `9ae330`).

## Main results

| Set | Collation tier | Playable nonbasics | Main coverage | Mean lands (nonbasics) | Creatures (spell %) | Mean MV | Min guild (train / HO) | Smoke (`native-v4`) | Mean / p50 turns | On-play WR | Replay |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: | ---: | ---: |
| `FIN` | Collation-weighted | 328 | 328 / 328 (100.0%) | 16.85 (1.68) | 12.4 (53.5%) | 2.94 | 351 / 31 | 64 / 64 (0 err, 0 trunc) | 20.4 / 18.0 | 57.8% | 8 / 8 |
| `MSH` | Set-catalog | 276 | 276 / 276 (100.0%) | 16.85 (1.86) | 14.3 (61.8%) | 2.91 | 351 / 29 | 63 / 64 (1 err*, 0 trunc) | 18.8 / 18.0 | 57.1% | 8 / 8 |
| `SPM` | Set-catalog | 188 | 188 / 188 (100.0%) | 16.84 (1.76) | 13.8 (59.6%) | 2.83 | 352 / 31 | 64 / 64 (0 err, 0 trunc) | 18.6 / 17.0 | 51.6% | 8 / 8 |
| `TMT` | Booster-collated | 210 | 210 / 210 (100.0%) | 16.85 (1.70) | 14.8 (63.9%) | 2.91 | 353 / 28 | 64 / 64 (0 err, 0 trunc) | 25.2 / 23.0 | 57.8% | 8 / 8 |
| `HOB` | Booster-collated | 188 | 188 / 188 (100.0%) | 16.84 (1.73) | 14.6 (63.0%) | 2.83 | 346 / 35 | 64 / 64 (0 err, 0 trunc) | 20.4 / 17.0 | 57.8% | 8 / 8 |

\* `MSH` `deal=2 swap=0 seed=79204` hit `_managym.PyAgentError: empty non-terminal action space: LookAndSelect` at decision step 62 (see [Engine defect uncovered by MSH smoke](#engine-defect-uncovered-by-msh-smoke)).

Every set met all structural invariants across all 4,000 pools (`3,600` train / `400` held-out via `mtg-282-held-out-v1`):

- **Zero legality or castability failures:** `0` `Limited.issues()`, `0` unsupported pools, `0` uncastable spells, `100.0%` exact 40-card decks, and `100.0%` in 16–18 lands.
- **Full card-file coverage:** Every authored nonbasic card in all five sets appears in main decks (`100.0%` main and pool coverage), including multi-color cards via the 20% single-pip splash rate and 2% five-color fixing rate (covering cards such as `SPM`'s `Cosmic Spider-Man`).
- **Balanced archetype splits:** Every guild has `346–372` training decks and `28–54` held-out decks, leaving ample disjoint pools for the 160 paired `EXTRA_DEALS` used in multi-set evaluation.

## Calibration against frozen 17Lands TLA trophy decks

Running the identical zero-17Lands synthesizer on `TLA` (using only `managym` card definitions and Play Booster collation) reproduces the macro structure and game pacing of the 8,732 frozen 17Lands `TLA` trophy decks closely:

| Metric | `TLA` 17Lands (8,732 pools) | `TLA` synthetic (4,000 pools) | Difference |
| --- | ---: | ---: | ---: |
| Mean lands / nonbasic lands | 16.78 / 1.63 | 16.84 / 1.79 | +0.06 / +0.16 |
| Mean creatures (spell share) | 13.63 (58.5%) | 14.23 (61.4%) | +0.60 (+2.9 pp) |
| Mean mana value | 2.83 | 2.86 | +0.03 |
| MV curve (1 / 2 / 3 / 4 / 5 / 6+) | 12.6 / 35.7 / 24.8 / 14.3 / 8.8 / 3.8% | 11.7 / 35.1 / 25.6 / 15.3 / 8.4 / 3.9% | within ±1.0 pp |
| Main-deck card coverage | 325 / 342 (95.0%) | 336 / 342 (98.2%) | +3.2 pp |
| Copy multiplicity (1× / 2× / 3× / 4×) | 81.9 / 15.5 / 2.2 / 0.4% | 94.4 / 5.5 / 0.1 / 0.0% | +12.5 pp 1× |
| Uncastable spell decks | 10 (0.11%) | 0 (0.00%) | −10 |
| Smoke turns: mean / p50 / p90 (64 games) | 21.1 / 20.0 / 30.4 | 21.0 / 19.5 / 28.0 | −0.1 / −0.5 / −2.4 |
| Smoke mean decisions / game | 263.4 | 286.1 | +22.7 |
| Smoke on-play win rate (`native-v4`) | 70.3% (45 / 64) | 48.4% (31 / 64) | −21.9 pp |

### What changed beyond the macro numbers

1. **More singleton decks than real drafts.** Real 17Lands trophy drafts concentrate on repeat playables seen across a 24-pack table (`15.5%` 2-ofs, `2.2%` 3-ofs). Opening 8 independent Play Boosters per pool produces flatter, more singleton main decks (`94.4%` 1-ofs, `5.5%` 2-ofs) — a slight advantage for broad card-file exposure, and a clear limit if exact draft copy-frequency fidelity is needed.
2. **Even guild mix vs metagame skew.** Real `TLA` trophy decks skew 3.8× between the most and least winning guilds (`1,409` `UW` vs `365` `BR` in train). The synthesizer balances all 10 guilds evenly (~360 train / ~40 held-out each), matching our curriculum goal of uniform card and archetype exposure without knowing within-color card power.
3. **Gameplay pacing holds across sets.** Across all five target sets and both `TLA` arms, `native-v4` mirrors ran to clean decisive finishes with zero draws and zero truncations, median lengths of 17–23 turns (`TMT` ran slightly longer at p50 23 / mean 25.2 turns, reflecting its higher creature density and board stalls), and realistic 52–58% on-play win rates across the five target sets. The 6 cards uncovered in `tla_synthetic` (`Bloodchief Ascension`, `Dark Depths`, `Eladamri's Call`, `Insurrection`, `Training Grounds`, `Treetop Village`) are rare `TLE` bonus-sheet printings, two of which (`Dark Depths`, `Training Grounds`) are also absent from all 8,732 real trophy main decks.

## Engine defect uncovered by MSH smoke

`MSH` `deal=2 swap=0 seed=79204` (`held_out[4]` vs `held_out[5]`) failed deterministically at decision step 62 with:

```text
_managym.PyAgentError: empty non-terminal action space: LookAndSelect
```

Root cause (filed as engine defect Task `9ae330`):

- On turn 7, player 0 controls untapped `Hidden Lair`, `Island`, `Surveillance Room` (`{1}, {T}: Add one mana of any color`), `The Wondrous Wasp` (2/1), `Ronin, Shadow Stalker` (4/5), and `Super Suit` (no `Forest`), and casts `Go Nuts!` (`{G}`, Teamwork 3).
- Cast announcement (`managym/src/flow/play.rs`, `can_pay_priced_spell`) checks `payable_with_help_and_life`, which correctly sees that `Island`/`Hidden Lair` + `Surveillance Room` can pay `{G}` while tapping creatures for Teamwork 3.
- After player 0 accepts Teamwork 3 and chooses both targets, `crew_candidates` calls `retain_payable_teamwork_taps` (`managym/src/flow/mana.rs:4122-4189`). Because `life_pips` is false, it falls back to `automatic_payability` / `can_pay_mana_cost`, which ignore mana-costed filter lands like `Surveillance Room`. Every creature candidate is pruned and `LookAndSelect` is published with zero actions.

The MSH deck pair and corpus are format-legal and valid; the bug lives in `managym`'s Teamwork tap filter rather than deck synthesis. Keeping the failing seed and filing `9ae330` preserves an honest regression test once the engine fix lands.

## Recommendation & revisit criteria

- **Use `FIN`, `SPM`, `TMT`, and `HOB` immediately** alongside `FDN`, `VOW`, `FRA`, and `TLA` via `manabot.recipes.limited_pools.corpus_input()` for multi-set curriculum training (`E4`) and cross-set Scene evaluation (`8` clean sets, `1,760+` playable cards today).
- **Gate `MSH` self-play training and large-scale eval on engine defect Task `9ae330`.** Once `retain_payable_teamwork_taps` is fixed on `main`, re-run `uv run python -m experiments.synthetic_limited_corpora validate` without regenerating the frozen MSH corpus to confirm `64/64` clean games (`0` errors).
- **Revisit** synthetic corpora once real 17Lands trophy dumps become available for a set or a trained zero-shot deck generator (`E0`/`MTG-792`) closes more than 60% of the gap to target-native deck likelihood (particularly copy-count concentration and within-color power selection).

## Synthesis design summary

- **Collation tiers (`manabot/recipes/limited_synthesis.py`, `SYNTHESIS_VERSION="v1"`):**
  - `TMT`, `HOB`, and the `TLA` calibration control open native Play Boosters via `managym.format.BoosterCollation.of_set(code, arena=True)`.
  - `FIN` uses exact expected per-pack sheet weights from `managym/cards/src/collation/fin.json` restricted to its 328 authored booster cards (omitting unauthored `FCA` bonus-sheet printings).
  - `MSH` and `SPM` use set-catalog sampling (`managym.set_cards` / `Limited.of_boosters`) with legendary downweighting (`0.65×`) and soft copy decay.
- **Deck sculpting:** 400 decks per guild across all 10 two-color pairs, split 90/10 by `mtg-282-held-out-v1`, 20% single-pip splash rate (2% five-color fixing on sets with 4+-color cards), 16/17/18 land counts, 56–70% creature share targets, MV 2–3 curve peak, on-color nonbasic fixing lands, and Karsten pip-weighted basic-land bases.
- **Frozen E1/E3 isolation:** `manabot/recipes/limited_pools.py` keeps the 9-set registry separate from `experiments/deck_schedule_eval.py`, `manabot/pools.py`, and `manabot/recipes/tla_trophy_pools.py` so held Etude `source_bundle_sha256` environments remain untouched.

## Provenance

- **Run commit:** `471bb773664b3b9b79925b95fb5f6a6811101db0` (2026-12-09)
- **Compute & cost:** Local sequential CPU only (`$0.00` GPU rental, `0` Etude training/eval rentals; generation `58s`, validation + 448 heuristic games + 56 replay checks `44s`).
- **Commands run:**
  - `uv run python -m experiments.synthetic_limited_corpora generate`
  - `doppler run -p manabot -c prd -- uv run --extra artifacts python -m experiments.synthetic_limited_corpora validate`
  - `doppler run -p manabot -c prd -- uv run --extra artifacts python -m experiments.synthetic_limited_corpora publish`
- **Failed seed recorded (not retried/dropped):** `MSH` `deal=2 swap=0 seed=79204` (`held_out[4]` vs `held_out[5]`, `managym.Heuristic(max_actions=64)`), tracked in engine defect Task `9ae330`.
- **Published R2 artifacts (`experiments/data.manifest.json`, `r2://manabot/sha256/<sha256>`):**

| Set | Manifest path | File `sha256` | Bytes | `PoolCorpus.digest` |
| --- | --- | --- | ---: | --- |
| `FIN` | `experiments/data/fin/pools-v1/corpus.json` | `d222c102cecd2ce88d9f77a3069a9f543f539f19ac413135ae53a503941ed784` | 8,549,699 | `6c75b0657dc18d89cdd3b06d9c94f5d79addb3de09ef97c9890974f2f6188d2b` |
| `MSH` | `experiments/data/msh/pools-v1/corpus.json` | `31ea429090ca9db4eb98c733f3975dfaa3b8fecf80bae58ea625a09628d4fe0f` | 9,475,746 | `cdce56bcb1e1730cfc90453dcd33c0bf2ad228788db73a27469ad7d15f154a14` |
| `SPM` | `experiments/data/spm/pools-v1/corpus.json` | `58ee36801606e42c458efe004aadfa89204495c18874cc21366060f3d53acc5e` | 9,145,178 | `3f85a62219d94cd5ed070707aa03f514b638ff4b0314409ded090ee995cb1889` |
| `TMT` | `experiments/data/tmt/pools-v1/corpus.json` | `a75b111e84e1a603c70c1fdf1ef1ac51fc72f9a0428f3d5d3b1c57be7f11ab29` | 8,608,507 | `0934b87cc594b0ecd2ca083823710ea78bd6f17eb75593782de5fc3a559be1e5` |
| `HOB` | `experiments/data/hob/pools-v1/corpus.json` | `35a0a91cd8e09409332dffe7c6fac391eb647f03e8bf06f5b16799e6acfa89ff` | 8,636,876 | `2dbeeae31753e92f69e21211733d916d432d01ea865427b74965b86612ce6535` |
