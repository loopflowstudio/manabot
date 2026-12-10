# Can we build usable Limited decks for sets with no 17Lands data?

**Yes, well enough to train on.** FIN, MSH, SPM, TMT and HOB each now have 4,000 frozen 40-card decks (3,600 train, 400 held out), so all nine complete sets load through `manabot.recipes.limited_pools.corpus_input()`. Use FIN, SPM, TMT and HOB now. Hold MSH until engine defect `9ae330` is fixed: one of its 64 test games crashed.

These are structurally sound decks, not drafted ones. The builder has no idea which cards are good, so treat results on them as a test of playing unfamiliar cards, not as a measure of strength in a real draft metagame.

## What we got

| Set | How pools were made | Nonbasic cards used | Training decks per card: fewest / median | Mean lands | Creature share of spells | Mean mana value | Heuristic games finished | Median turns |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| FIN | Catalog draws, booster odds | 328 / 328 | 1 / 182.5 | 16.85 | 53.5% | 2.94 | 64 / 64 | 18 |
| MSH | Catalog draws, flat odds | 276 / 276 | 63 / 288 | 16.85 | 61.8% | 2.91 | **63 / 64** | 18 |
| SPM | Catalog draws, flat odds | 188 / 188 | 27 / 392 | 16.84 | 59.6% | 2.83 | 64 / 64 | 17 |
| TMT | Opened boosters | 210 / 210 | 2 / 317.5 | 16.85 | 63.9% | 2.91 | 64 / 64 | 23 |
| HOB | Opened boosters | 188 / 188 | 8 / 389.5 | 16.84 | 63.0% | 2.83 | 64 / 64 | 17 |

All 20,000 decks are legal, have exactly 40 cards and 16–18 lands, and have a land source for every color they need. Each color pair has 346–372 training and 28–54 held-out decks per set. No held-out deck duplicates a training deck.

**Every card appears, but not every card gets practice.** One FIN card (`Muldrotha, the Gravetide`) is in a single training deck, and six FIN and six TMT cards are in no held-out deck. Expect little learning, and no held-out measurement, for those rare bonus-sheet cards.

**Rarity means different things in different sets.** FIN, TMT and HOB follow booster odds, so rares are rare. MSH and SPM draw almost evenly from the catalog, so their rares turn up far more often than in a real draft. A comparison between the two groups mixes set difficulty with this difference.

## How the games look

The decks play like Magic: across 320 heuristic mirror games, the 319 that finished all had a winner, with none cut off. TMT games ran longest (mean 25.2 turns versus 18.6–20.4 elsewhere). It also has the highest creature share, and board stalls are a plausible cause, but we did not check.

Play-first win rates were 51.6–57.8%. With 64 games from 32 deck pairs, each carries roughly ±12 points, so these show nothing lopsided and cannot rank sets.

## Are they like real decks?

In structure, yes. We ran the same builder on TLA, where real 17Lands trophy decks exist:

| | Real TLA trophy decks | Synthetic TLA decks |
| --- | ---: | ---: |
| Decks | 8,732 | 4,000 |
| Mean lands | 16.78 | 16.84 |
| Mean mana value | 2.83 | 2.86 |
| Creature share of spells | 58.5% | 61.4% |
| Card entries that are one-ofs | 81.9% | 94.4% |
| Most / least common training color pair | 3.9× | about even, by design |
| Heuristic game length, mean turns (64 games) | 21.1 | 21.0 |
| Play-first win rate (64 games) | 70.3% | 48.4% |

**Much of this match is built in.** The builder's land counts, mana curve and creature targets are constants set in advance, and its source calls the curve "empirical 17Lands." Land counts average 16.83 from those constants alone. The corpora use no 17Lands data *for the target sets*, but TLA is not an independent test of them. Game length is the more informative match, and it is one 64-game sample.

Two differences matter:

- **Too many one-ofs.** Drafters pick up duplicates of good commons; our builder adds noise and penalizes repeats. This broadens card exposure but understates how often a strong common appears.
- **No sense of card quality.** Trophy decks won seven games; ours are chosen by curve and color. We did not play synthetic decks against real ones, so the strength gap is unmeasured. The play-first gap is also unresolved: it compares small samples of different decks.

## What to do next

- **Train on FIN, SPM, TMT and HOB alongside the four real sets.** With TLA, FDN, VOW and FRA that is eight sets. The existing `curriculum_2x2` still lists only the original four, because editing it would change held evaluation environments; the first nine-set experiment should import `limited_pools` instead.
- **Fix `9ae330`, then rerun the MSH check** against the same frozen decks. Other crashes may remain: zero failures in 64 games is still compatible with a rate near 5%, and no training decks were played.
- **Report real and synthetic sets separately** in any Scene evaluation. Otherwise deck construction passes for set difficulty.

Revisit when a target set gets real 17Lands data, when a learned deck generator (MTG-792) is ready to compare, or if models trained here do worse on real decks.

## Appendix: MSH engine defect

`MSH` `deal=2 swap=0 seed=79204` (`held_out[4]` vs `held_out[5]`) failed deterministically at decision step 62 with:

```text
_managym.PyAgentError: empty non-terminal action space: LookAndSelect
```

Root cause (filed as engine defect Task `9ae330`):

- On turn 7, player 0 controls untapped `Hidden Lair`, `Island`, `Surveillance Room` (`{1}, {T}: Add one mana of any color`), `The Wondrous Wasp` (2/1), `Ronin, Shadow Stalker` (4/5), and `Super Suit` (no `Forest`), and casts `Go Nuts!` (`{G}`, Teamwork 3).
- Cast announcement (`managym/src/flow/play.rs`, `can_pay_priced_spell`) checks `payable_with_help_and_life`, which correctly sees that `Island`/`Hidden Lair` + `Surveillance Room` can pay `{G}` while tapping creatures for Teamwork 3.
- After player 0 accepts Teamwork 3 and chooses both targets, `crew_candidates` calls `retain_payable_teamwork_taps` (`managym/src/flow/mana.rs:4122-4189`). Because `life_pips` is false, it falls back to `automatic_payability` / `can_pay_mana_cost`, which ignore mana-costed filter lands like `Surveillance Room`. Every creature candidate is pruned and `LookAndSelect` is published with zero actions.

The MSH deck pair and corpus are format-legal and valid; the bug lives in `managym`'s Teamwork tap filter rather than deck synthesis. Keeping the failing seed and filing `9ae330` preserves an honest regression test once the engine fix lands.

## Appendix: how decks are built

- **Collation tiers (`manabot/recipes/limited_synthesis.py`, `SYNTHESIS_VERSION="v1"`):**
  - `TMT`, `HOB`, and the `TLA` calibration control open native Play Boosters via `managym.format.BoosterCollation.of_set(code, arena=True)`.
  - `FIN` uses exact expected per-pack sheet weights from `managym/cards/src/collation/fin.json` restricted to its 328 authored booster cards (omitting unauthored `FCA` bonus-sheet printings).
  - `MSH` and `SPM` use set-catalog sampling (`managym.set_cards` / `Limited.of_boosters`) with legendary downweighting (`0.65×`) and soft copy decay.
- **Deck sculpting:** 400 decks per guild across all 10 two-color pairs, split 90/10 by `mtg-282-held-out-v1`, 20% single-pip splash rate (2% five-color fixing on sets with 4+-color cards), 16/17/18 land counts, 56–70% creature share targets, MV 2–3 curve peak, on-color nonbasic fixing lands, and Karsten pip-weighted basic-land bases.
- **Frozen E1/E3 isolation:** `manabot/recipes/limited_pools.py` keeps the 9-set registry separate from `experiments/deck_schedule_eval.py`, `manabot/pools.py`, and `manabot/recipes/tla_trophy_pools.py` so held Etude `source_bundle_sha256` environments remain untouched.

## Appendix: provenance

- **Run commit:** `471bb773664b3b9b79925b95fb5f6a6811101db0` (2026-12-09)
- **Compute & cost:** Local sequential CPU only (`$0.00` GPU rental, `0` Etude training/eval rentals; generation `58s`, validation + 448 heuristic games + 56 replay checks `44s`).
- **Retention:** The raw validation summary (`out/synthetic_limited_corpora/validation.json`) was not retained, so the smoke-game and synthetic-TLA numbers rest on the figures recorded when the run finished. Deck structure, guild and exposure numbers for the five sets and real TLA were recomputed on 2026-12-09 from the frozen files, whose digests match the manifest.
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
