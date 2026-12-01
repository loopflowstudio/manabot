# FDN vs FDN+TLA kickstarted self-play (800 updates on L4) and FDN bug-hunting

**Exploratory.** Compare FDN-only vs joint FDN+TLA self-play (`w160l8`, 800 updates, single paired seed `40902` packed on one two-slot L4, both kickstarted from the standing TLA champion `tla_trophies_colab_500k_v2/w160l8@40902` update 2000) on held-out FDN and TLA trophy deals, and stress-test the 517 FDN cards at scale to surface and file fixes for FDN engine, admission, and training issues.

## Frozen FDN 17Lands PremierDraft corpus

Built with the same pipeline and holdout split rule as TLA (`experiments/tla_corpus.py --expansion FDN --all-trophies`, `experiments/tla_pools.py`, `manabot.pools.held_out_ids` with `SPLIT_RULE = "mtg-282-held-out-v1"`), retaining full main decks and sideboards for closed-decklist play:

- **Source dump:** `https://data.17landscapes.com/analysis_data/game_data/game_data_public.FDN.PremierDraft.csv.gz` (`59,955,163` bytes, `last_modified: Sun, 22 Nov 2026 18:52:17 GMT`, SHA-256 `fcabe5abc61cd46cd355611dd0e1ccff10b428537c630104d7c5e8f1e090fe64`).
- **Population audit:** `791,159` draft/match rows across `135,418` drafts; `16,576` drafts had ≥7 wins; `16,554` satisfied `complete-premier-trophies-v1` (exactly 7 wins, ≤2 observed losses, final win, final match ≤9; `22` anomalous drafts excluded; loss distribution: `1,804` 0-loss, `5,378` 1-loss, `9,372` 2-loss).
- **Card admission:** `276 / 276` main-set FDN booster cards in the 17Lands dump are supported and eligible in `managym` (`517 / 517` cards in `managym.set_cards(["fdn"])` are `eligible`). Ten Foundations **Special Guests (`SPG`)** bonus-sheet cards present in 17Lands PremierDraft pools are not yet defined in `managym`: `Embercleave` (114 appearances), `Goblin Bushwhacker` (80), `Condemn` (71), `Paradise Druid` (58), `Fiend Artisan` (56), `Sphinx's Tutelage` (56), `Temporal Manipulation` (47), `Akroma's Memorial` (47), `Bloom Tender` (39), and `Grim Tutor` (36).
- **Frozen split (`experiments/data/mtg540/pools-v1/corpus.json`):** `10.0%` held out (`1,655` / `16,554`), matching TLA's `873` / `8,732` split ratio. Because split assignment precedes playability filtering, defining the 10 SPG cards later never moves any pool across splits.

| Split | Total FDN trophy pools | Playable FDN pools (`managym`) | Excluded (contains ≥1 SPG card) |
| --- | ---: | ---: | ---: |
| `train` | 14,899 | 14,374 (`96.48%`) | 525 (`3.52%`) |
| `held_out` | 1,655 | 1,584 (`95.71%`) | 71 (`4.29%`) |
| **Total** | **16,554** | **15,958 (`96.40%`)** | **596 (`3.60%`)** |

Native whole-deck admission (`UniformDecks.check()`) passed across all `15,958` playable FDN trophy decks (main deck + sideboard). Reproducing from the retained dump:

```bash
uv run --extra artifacts python -m manabot.data fetch experiments/data/mtg540/corpus-v1/games.csv.gz experiments/data/mtg540/corpus-v1/source.json
uv run python -m experiments.tla_corpus experiments/data/mtg540/corpus-v1 --source-dir experiments/data/mtg540/corpus-v1 --expansion FDN --all-trophies
uv run python -m experiments.tla_pools experiments/data/mtg540/corpus-v1/corpus.json experiments/data/mtg540/pools-v1/corpus.json --held-out 1655
```

## Setup and design assumptions

All training and evaluation jobs are declared in [`experiments/fdn_vs_fdn_tla.py`](../fdn_vs_fdn_tla.py).

- **Arms (packed onto one two-slot L4, seed `40902`, `800` updates ≈ `206k` games per arm):**
  - `fdn-only`: `14,374` playable FDN training pools (`UniformDecks`, `uniform-independent-v1`, closed decklists).
  - `fdn-tla`: `14,374` playable FDN + `7,859` playable TLA training pools (`22,233` pools total; `64.65%` FDN / `35.35%` TLA per seat).
- **Teacher & kickstarting:** Frozen TLA champion `tla_trophies_colab_500k_v2/w160l8@40902` update 2000 (`out/policies/00002000-raw.safetensors`, SHA-256 `26ff27b76cffd9a1076d5224b81886560262ee48a575c9cde5b9026520951f37`, `27,688,498` bytes; `89.0%` vs `native-v3`, `66.1%` vs `native-v4` on TLA held-out). Verified compatible with the current 1,209-card catalog via `model_interface`. Linear forward-KL kickstarting (`policy_weight=0.2`, `value_weight=0.0`, `fade_updates=400`, exact zero on updates `401..800`), following `experiments/reports/tla_trophies_kickstart.md`.
- **Recipe & architecture:** Standing `w160l8` TLA trophy stack (`hidden_dim=160`, 8 layers, 8 heads, `focus_film=True`, `stream_norm=True`, `OBSERVATION` v11, `tau_scale=0.1`, `IterationSchedule(steps=2000, reference_steps=10000)`, `streams=256`, `transitions=64`, `rows=512`, `workers=4`, `threads=2`, float32 CUDA, bucketed shapes, live tokens, raw checkpoints every `100` updates, `GameErrorPolicy(threshold=0.25, window=100, warmup=100, max_game_actions=40_000, recover_capacity=True)`).
- **Budget & machine sizing:** `max_hours=36.0`, `max_usd=10.50` per run (`$21.00` total, within `--max-usd 25`), `max_attempts=6`. Based on `tla_learning_utilization` (2× `w160l8` packed on L4 at `~92 s/update`, `~3.6 GiB` RSS and `~1.5 GiB` VRAM per process), 800 kickstarted updates take ~22 active hours (`~$4.30` total on Colab L4 at `$0.194/hr` or `~$15.20` total on RunPod L4 at `$0.69/hr`) with ample RAM/VRAM headroom.
- **Evaluations (`float32`, `native-v4` heuristic, paired crossed 4-leg deals, owned `mini-r2` at `$0.00`):**
  - Both FDN held-out (deals `54000..54159` over `1,584` playable pools) and TLA held-out (deals `40900..41059` over `873` playable pools):
    - Both arms vs `native-v4` heuristic across `u0..u800` (32 deals = 128 games/point; `160` deals = `640` games at `u800`).
    - `fdn-tla` vs `fdn-only` head-to-head at matched updates `u100..u800` (32 deals; `160` deals = `640` games at `u800`).
    - Both arms vs frozen TLA teacher anchor at `u200, u400, u600, u800` (32 deals; `160` deals = `640` games at `u800`).
    - Frozen TLA teacher vs `native-v4` heuristic anchor on 160 FDN held-out deals and 160 TLA held-out deals.
    - Half-training self-improvement (`u200..u800` vs `u/2`) on 32 FDN held-out deals.

### Assumptions recorded before launch

1. **Model size (`w160l8`, float32):** Uses the standing TLA champion architecture (`w160l8`, matching the teacher) rather than `w64` (which saturates on TLA alone) or experimental `bf16` (still being evaluated separately).
2. **Schedule horizon (`schedule_steps=2000`):** Matches `tla_trophies_colab` and `tla_learning_utilization` so learning-rate/tau decay stays healthy across `u0..u800` and either arm can resume seamlessly past `u800`.
3. **Joint pool weighting (`UniformDecks` concatenation):** `fdn-tla` draws seats independently from all playable FDN + TLA trophy pools (`64.65%` FDN / `35.35%` TLA, including cross-set FDN-vs-TLA games) without adding custom mixture machinery to the training loop.
4. **Kickstart fade (`policy_weight=0.2, fade_updates=400`):** Applies the default recommendation from `tla_trophies_kickstart.md` (linear decay over half the 800-update horizon).
5. **Exploratory single-seed design:** One paired seed (`40902`) per arm cannot separate seed variance; results are directional and paired with FDN bug-hunting rather than cited as a finding.

## Results

On held-out TLA deals, the joint policy won 514 of 640 games (80.3%) head-to-head against FDN only. On FDN, it won 301 of 640 (47.0%). Both students beat the frozen TLA teacher on FDN. On TLA, joint training closed much of the gap to the teacher, scoring 42.3% against it compared with 17.7% for FDN only.

Each head-to-head endpoint crossed both decks and seats on the same 160 deals. Resampling whole deals 10,000 times (seed 540) gave 95% percentile intervals for the joint policy of 77.5–83.0% on TLA and 44.4–49.7% on FDN. These intervals describe variation among held-out deals for the two trained policies. Both arms used one training seed, so variation across independently trained policies is unknown.

All 4,032 scheduled deal matches were delivered, covering both raw checkpoint series at updates 0 through 800, all declared opponent pairings and all four legs per deal. Of 16,128 scheduled games, 16,127 produced replay-verified win/loss outcomes. Percentages below use the scored games. One TLA game against native-v4 was unscored. The numerator in the endpoint table is wins for the first-named policy. A final Etude evaluation pass found nothing left to play in all 24 tournaments.

| Update-800 matchup | FDN holdout | TLA holdout |
| --- | ---: | ---: |
| Joint vs FDN only | 301/640 (47.0%) | 514/640 (80.3%) |
| FDN only vs native-v4 | 417/640 (65.2%) | 172/639 (26.9%) |
| Joint vs native-v4 | 412/640 (64.4%) | 399/640 (62.3%) |
| FDN only vs teacher | 452/640 (70.6%) | 113/640 (17.7%) |
| Joint vs teacher | 437/640 (68.3%) | 271/640 (42.3%) |
| Frozen teacher vs native-v4 | 291/640 (45.5%) | 420/640 (65.6%) |

### Checkpoint curves

Scores are from the first-named policy’s seat. Each non-endpoint cell uses 32 crossed deals (128 games). Update 800 uses 160 deals for these curves.

| Update | FDN only vs native-v4, FDN / TLA | Joint vs native-v4, FDN / TLA | Joint vs FDN only, FDN / TLA |
| ---: | ---: | ---: | ---: |
| 0 | 2.3% / 0.0% | 2.3% / 0.0% | — |
| 100 | 48.4% / 21.1% | 43.0% / 35.2% | 50.0% / 70.3% |
| 200 | 46.1% / 22.7% | 47.7% / 43.0% | 48.4% / 75.0% |
| 300 | 50.8% / 24.2% | 46.1% / 46.9% | 49.2% / 75.0% |
| 400 | 64.8% / 22.7% | 60.9% / 47.7% | 43.8% / 81.2% |
| 500 | 64.1% / 23.4% | 59.4% / 48.4% | 51.6% / 77.3% |
| 600 | 61.7% / 16.4% | 63.3% / 57.8% | 50.0% / 79.7% |
| 700 | 64.8% / 25.8% | 60.9% / 54.7% | 50.8% / 78.9% |
| 800 | 65.2% / 26.9% | 64.4% / 62.3% | 47.0% / 80.3% |

The FDN half-training comparisons use 32 deals at every update, including update 800.

| Update | FDN only vs teacher, FDN / TLA | Joint vs teacher, FDN / TLA | FDN only vs its half-trained self, FDN | Joint vs its half-trained self, FDN |
| ---: | ---: | ---: | ---: | ---: |
| 200 | 50.0% / 17.2% | 51.6% / 39.8% | 54.7% | 58.6% |
| 400 | 70.3% / 18.8% | 57.8% / 35.2% | 60.9% | 60.9% |
| 600 | 71.9% / 11.7% | 64.8% / 43.0% | 64.1% | 70.3% |
| 800 | 70.6% / 17.7% | 68.3% / 42.3% | 57.0% | 64.1% |

## Run record

All runs used commit `c61dad81c9fa15325c723c47b5f66a44c02bb2a2` and the Etude experiment `fdn_vs_fdn_tla`. Each used its first attempt. Etude lists both training runs on L4 machine `mtg385-l4-pair-4f5415936d93` and records its deletion on 2026-12-01 at 18:39 UTC. The evaluation machine `mini-r2` is owned. Costs below are the launcher's per-run figures. The stored experiment cap was $25.

| Etude run (under `fdn_vs_fdn_tla/`) | Work | Launcher cost |
| --- | --- | ---: |
| `fdn-only@40902` | 800 updates | $7.43 |
| `fdn-tla@40902` | 800 updates | $7.43 |
| `evals-9128095f7578` | 512/512 deal matches | $0.00 |
| `evals-d1b025927a2b` | 288/288 | $0.00 |
| `evals-1941575dd110` | 224/224 | $0.00 |
| `evals-08aa4e795c06` | 352/352 | $0.00 |
| `evals-531d7fbac42d` | 1,536/1,536 | $0.00 |
| `evals-7b906a3e393a` | 1,120/1,120 | $0.00 |

## Training health

| Measure | FDN only | FDN + TLA |
| --- | ---: | ---: |
| Completed games | 221,338 | 218,058 |
| Games recovered after observation overflow | 58 | 44 |
| Discarded learner rows | 13,942 | 11,525 |
| Learner transitions | 31,705,521 | 34,250,281 |
| Active training hours | 14.87 | 22.27 |
| Peak process RSS / allocated CUDA memory, GiB | 3.11 / 1.79 | 3.24 / 1.81 |
| Optimizer steps / skipped minibatches | 124,221 / 43 | 134,144 / 42 |
| Final loss / entropy | 0.0984 / 0.2610 | −0.0905 / 0.2518 |

Both arms recorded all 800 updates, with zero rejected optimizer steps, nonfinite values or legal-probability underflows in the numerical health counters. The teacher policy weight was 0.2 at update 1, 0.0005 at update 400 and zero throughout updates 401–800. Every 100th raw checkpoint from initialization through update 800 is present for each arm.

## FDN bug-hunting and follow-up Tasks

Every failed training game replayed from its seed and decks through its final revision-bound Command. All 102 matched both the retained decision frame and the original capacity error at the same action. No failed game had rows learned in an earlier update. The training ledgers contained no other failure class. Both training ledgers included all 14,374 playable FDN training decks, with 273 distinct main-deck card names. The FDN evaluation dealt 266 distinct main-deck definitions into opening hands or draws. This measures deck and hand exposure. It does not establish rules coverage for every ability of all 517 eligible FDN definitions.

| Observation | FDN only | FDN + TLA | Reproduction and disposition |
| --- | ---: | ---: | --- |
| More than 96 permanents on one side | 47 | 18 | Largest observed board on one side was 178. [MTG-548](loopflow://manabot/task/MTG-548) raised the default to 256 after the freeze. |
| More than 64 continuation relation rows | 2 | 5 | Joint seed 51500, original ledger line 780, reproduced 66 rows at action 558. There were 24 continuation frames and 42 effect-execution references, with 21 Phoenix Fleet Airship abilities on the stack. The other 66-row receipt also had 21 Airship abilities. [MTG-548](loopflow://manabot/task/MTG-548) covers the limit. |
| More than 32 stack objects | 8 | 3 | FDN seed 65868 had 34 Authority of the Consuls triggers with 67 Goblins on the battlefield. [MTG-584](loopflow://manabot/task/MTG-584) covers stack and fact sizing. |
| More than 512 fact rows | 1 | 18 | Joint seed 113993, original ledger line 62705, needed 599 continuation-program fact rows. FDN seed 102833 needed 546 of these rows plus five other facts. [MTG-584](loopflow://manabot/task/MTG-584) has the reproducer. |
| Policy action truncation | 5 decisions | 11 decisions | The declared first-legal policy omitted 164 and 78 offers respectively over 31,719,463 and 34,261,806 decisions. The end-of-run diagnostics retain the per-kind counts and four sampled prefixes per arm. |
| Replay CLI fails on training ledger | Affected | Affected | The CLI reads a missing `context.identities` key before replaying. Direct engine replay reproduced the original failures. [MTG-583](loopflow://manabot/task/MTG-583) tracks the CLI repair. |
| Collection-rate alerts | 0 recorded | 3 recorded | Joint-arm rates fell to 118, 124 and 89 decisions/s at the three alerts. The run continued through update 800. The alerts did not identify a specific mana-payment or rules defect. |
| Deck admission | 596 FDN pools excluded across the two splits | Same frozen corpus | The ten Special Guests bonus-sheet cards were excluded for this run. [MTG-544](loopflow://manabot/task/MTG-544) owns their implementation and booster-pool coverage. |

In the FDN-only update-800 evaluation against native-v4 on TLA, leg 1 of deal 41011 exceeded 64 continuation rows. Replaying its 249 actions with the recorded built-in chooser and encoding the resulting observations reproduced 73 rows at the bound decision. Its score is missing.

The original attempt ledgers remain in each Etude training run at `out/game-attempts/0000.jsonl`. The published result files include the per-game scores and coverage by checkpoint and opponent, the raw update-800 policies, per-update training health, failure receipts with their decks and action indices, and Commands reconstructed during replay. Fetch the published evidence from the repository root with the following command.

```sh
uv run --extra artifacts python -m manabot.data fetch experiments/data/mtg540/results
```

For experiment review, the joint arm sampled each seat independently from the combined pool, giving FDN a 64.65% expected share. Its settled ledger recorded 64.64% FDN seats and 99,696 cross-set games out of 218,102 attempts. Jack Heart wrote on 2026-12-01 UTC, “I think I would have preferred if this experiment were designed so that the FDN decks and TLA decks were weighted so that the overall set distribution was 50/50. As a note for later”.
