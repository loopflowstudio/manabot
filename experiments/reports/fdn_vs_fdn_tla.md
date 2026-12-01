# FDN vs FDN+TLA kickstarted self-play (800 updates on L4) and FDN bug-hunting

**Exploratory.** Across two paired 800-update `w160l8` runs on one two-slot L4 (`$14.86` total launcher cost, `439,396` completed training games, `16,128` scheduled policy-only evaluation games on owned `mini-r2` at `$0.00`), joint FDN+TLA self-play preserved TLA play by a wide margin (`80.3%` head-to-head over FDN only on held-out TLA, `+35.3` to `+35.5` paired points against the heuristic) while giving up `3.0` percentage points head-to-head on held-out Foundations (`47.0%`, 95% deal interval `[44.4%, 49.6%]`, and `−0.8` paired points against the heuristic). Joint training ran roughly `50%` longer in active wall-clock time (`22.27` vs `14.87` hours; `9,792` vs `14,885` games/hr). On the bug-hunting objective, all `102` recovered training failures (`0.023%` of attempts) and `1` unscored evaluation game (`1 / 16,128`) reproduced deterministically as four observation-capacity ceilings—with zero native panics, zero replay-hash mismatches, and zero numerical faults—and spawned four follow-up Tasks ([MTG-544](loopflow://manabot/task/MTG-544), [MTG-548](loopflow://manabot/task/MTG-548), [MTG-583](loopflow://manabot/task/MTG-583), [MTG-584](loopflow://manabot/task/MTG-584)).

**What changes next:** Land the observation-capacity, replay-CLI, and Foundations Special Guests fixes before the next multi-set campaign, and replace raw pool concatenation (`64.65%` FDN / `35.35%` TLA) with `50/50` set-balanced sampling in a replicated multi-seed study at a longer horizon. These single-seed exploratory numbers are directional and will not be cited as findings.

## Question

1. Starting from the standing TLA `w160l8` champion (`update 2000`) with linearly decaying forward-KL kickstarting, how much Foundations playing strength does joint FDN+TLA self-play trade for TLA retention over 800 updates compared with FDN-only self-play, and at what training compute cost?
2. Under the first large-scale self-play and evaluation stress test of the 517 eligible Foundations (`FDN`) cards, what engine, observation-capacity, deck-admission, replay, or training defects surface and require follow-up fixes?

Because this is an exploratory single-seed trial (`seed 40902`), no pre-registered decision threshold or committed finding claim was declared before scoring.

## Method

Both arms are declared in [`experiments/fdn_vs_fdn_tla.py`](../fdn_vs_fdn_tla.py) and trained concurrently on one two-slot L4 (`$25` experiment cap) using the standing `w160l8` TLA trophy recipe (`OBSERVATION` v11, closed decklists with full sideboards, `focus_film=True`, `stream_norm=True`, `tau_scale=0.1`, `IterationSchedule(steps=2000, reference_steps=10000)`, float32 CUDA, bucketed shapes, live tokens, raw checkpoints every 100 updates, `800` updates per arm). Both arms used linearly decaying forward-KL kickstarting (`policy_weight=0.2`, `value_weight=0.0`, `fade_updates=400`, exact zero across updates `401–800`) from the frozen TLA champion (`update 2000`, `65.6%` vs `native-v4` on TLA held-out).

| Training arm | Training deck pools (closed decklists) | Realized seat share | Kickstarting teacher (u1 → u400) | Training seeds |
| --- | --- | --- | --- | ---: |
| FDN only | 14,374 playable FDN trophy pools | 100.0% FDN | Frozen TLA champion (`0.2 → 0.0`, linear) | 1 (`40902`) |
| Joint FDN+TLA | 14,374 FDN + 7,859 TLA trophy pools | 64.64% FDN / 35.36% TLA | Frozen TLA champion (`0.2 → 0.0`, linear) | 1 (`40902`) |

**Separating skill, deck strength, rules, exposure, and search:**

- **Policy-only evaluation:** Every evaluation match played raw sampled checkpoints on float32 with no search (against another checkpoint or the `native-v4` heuristic capped at 64 legal actions).
- **Deck strength and play/draw:** Every held-out deal crossed both decks and both seats (4 games per deal), cancelling deck strength and play/draw advantage within each deal. Endpoint benchmarks used 160 crossed deals (`640` scheduled games per matchup) on held-out Foundations (`1,584` playable pools) and held-out TLA (`873` playable pools); intermediate milestones and half-training checks used 32 crossed deals (`128` scheduled games).
- **Rules and exposure:** Both arms ran on the same frozen commit (`c61dad81c`), identical `managym 0.3.0` engine, and identical observation schema. Exposure differed by design: FDN only played `100%` FDN-vs-FDN games (`221,338` completed), whereas Joint FDN+TLA played `218,058` completed games with `64.64%` FDN seats (`~36%` fewer FDN seat-games) and `99,696` cross-set FDN-vs-TLA games (`45.7%` of attempts).
- **Uncertainty and missing games:** Intervals are two-sided 95% t-intervals clustered across whole deals (`df = 159`, `t = 1.975` at endpoints; `df = 31`, `t = 2.040` on 32-deal curves). They quantify deal-to-deal sampling uncertainty for these two policies, not training-seed variance. Every scheduled game stays in the denominator; the single missing evaluation game out of `16,128` is reported explicitly as missing with `[0, 1]` outcome bounds (never zero, never dropped).

## Results

All `4,032` scheduled deal matches (`16,128` scheduled games) finished across all 24 tournaments: `16,127` produced replay-verified win/loss outcomes (`0` draws) and `1` failed with an observation-capacity overflow (`FDN only u800 vs heuristic`, TLA deal `41011`, leg 1).

### 1. How did Joint FDN+TLA compare with FDN only at update 800?

On held-out TLA, Joint FDN+TLA beat FDN only decisively—scoring `80.3%` head-to-head (`+30.3 ± 2.7` points above 50%, 95% deal interval `[77.6%, 83.1%]`), outscoring it by `+35.3` to `+35.5` paired points against the heuristic (conservative 95% deal interval `[+31.2, +39.5]` with the missing game bounded in `[0, 1]`), and leading by `+24.7 ± 3.8` paired points against the frozen TLA teacher (`[+20.8, +28.5]`). On held-out Foundations, Joint FDN+TLA gave up `3.0` points head-to-head (`47.0%`, 95% deal interval `[44.4%, 49.6%]`, `301/640`), while finishing nearly level against the heuristic (`64.4%` vs `65.2%`; paired difference `−0.8 ± 3.1` points, `[−3.9, +2.4]`) and `−2.3 ± 3.2` paired points behind against the teacher (`[−5.5, +0.8]`). Both students beat the zero-shot TLA teacher on Foundations by roughly `+19` to `+20` paired points against the heuristic (`+19.7 ± 4.1` for FDN only; `+18.9 ± 4.0` for Joint).

| Update-800 matchup (160 crossed deals, 640 scheduled games each) | Held-out Foundations (95% deal CI) | Held-out TLA (95% deal CI) |
| --- | ---: | ---: |
| Joint FDN+TLA vs FDN only (head-to-head) | `47.0%` `[44.4%, 49.6%]` (`301/640`) | `80.3%` `[77.6%, 83.1%]` (`514/640`) |
| FDN only vs heuristic (`native-v4`) | `65.2%` `[62.0%, 68.3%]` (`417/640`) | `26.9%–27.0%`* `[23.9%, 30.1%]` (`172W–467L, 1 missing / 640`) |
| Joint FDN+TLA vs heuristic (`native-v4`) | `64.4%` `[61.1%, 67.6%]` (`412/640`) | `62.3%` `[59.0%, 65.7%]` (`399/640`) |
| FDN only vs frozen TLA teacher | `70.6%` `[67.7%, 73.5%]` (`452/640`) | `17.7%` `[14.8%, 20.5%]` (`113/640`) |
| Joint FDN+TLA vs frozen TLA teacher | `68.3%` `[65.4%, 71.2%]` (`437/640`) | `42.3%` `[39.3%, 45.4%]` (`271/640`) |
| Frozen TLA teacher vs heuristic (`native-v4`, anchor) | `45.5%` `[42.1%, 48.9%]` (`291/640`) | `65.6%` `[62.0%, 69.3%]` (`420/640`) |

\*One of `640` scheduled games was missing (`continuation relations 73 > 64` on deal `41011`, leg 1). The point range `[26.9%, 27.0%]` and conservative 95% deal interval `[23.9%, 30.1%]` bound the missing outcome across `0` and `1` with all `640` scheduled games in the denominator.

### 2. How did Foundations learning and TLA retention evolve across 800 updates?

Both arms climbed rapidly on Foundations—jumping from `2.3%` at initialization to `43.0–48.4%` against the heuristic by update 100 and crossing `60%` by update 400 (as teacher kickstarting faded to zero), then holding `59.4–65.2%` through update 800 with head-to-head scores hovering within `43.8–51.6%`. On TLA, the two arms diverged immediately: FDN only stalled between `16.4%` and `27.0%` against the heuristic from update 100 onward, whereas Joint FDN+TLA climbed steadily across the entire run (`35.2%` at u100 → `47.7%` at u400 → `62.3%` at u800) and stayed `70.3–81.2%` ahead of FDN only at every checkpoint.

| Update | FDN only vs heuristic (FDN / TLA) | Joint FDN+TLA vs heuristic (FDN / TLA) | Joint vs FDN only H2H (FDN / TLA) |
| ---: | ---: | ---: | ---: |
| 0 | `2.3%` / `0.0%` | `2.3%` / `0.0%` | — |
| 100 | `48.4%` / `21.1%` | `43.0%` / `35.2%` | `50.0%` / `70.3%` |
| 200 | `46.1%` / `22.7%` | `47.7%` / `43.0%` | `48.4%` / `75.0%` |
| 300 | `50.8%` / `24.2%` | `46.1%` / `46.9%` | `49.2%` / `75.0%` |
| 400 | `64.8%` / `22.7%` | `60.9%` / `47.7%` | `43.8%` / `81.2%` |
| 500 | `64.1%` / `23.4%` | `59.4%` / `48.4%` | `51.6%` / `77.3%` |
| 600 | `61.7%` / `16.4%` | `63.3%` / `57.8%` | `50.0%` / `79.7%` |
| 700 | `64.8%` / `25.8%` | `60.9%` / `54.7%` | `50.8%` / `78.9%` |
| 800 | `65.2%` / `26.9%–27.0%`* | `64.4%` / `62.3%` | `47.0%` / `80.3%` |

Updates `0–700` use 32 crossed deals (`128` scheduled games, `0` missing); update `800` uses 160 crossed deals (`640` scheduled games). \*Includes `1` missing game out of `640` scheduled (`172W–467L, 1 missing`).

### 3. Did either arm catch the frozen teacher or stop improving?

On Foundations, both arms matched the zero-shot TLA teacher by update 200 (`50.0%` and `51.6%` head-to-head) and moved far ahead by update 800 (`70.6%` and `68.3%`). On TLA, neither arm caught the 2,000-update teacher within 800 updates: Joint FDN+TLA closed within `−3.3 ± 4.1` paired points of the teacher against the heuristic (`62.3%` vs `65.6%`) but still scored `42.3%` (`[39.3%, 45.4%]`) head-to-head against it, while FDN only fell to `17.7%` (`[14.8%, 20.5%]`). Neither arm had stopped improving on Foundations at update 800: FDN only beat its own update-400 checkpoint `57.0% ± 7.3` (`[49.7%, 64.4%]`), and Joint FDN+TLA beat its update-400 checkpoint `64.1% ± 6.8` (`[57.2%, 70.9%]`), continuing to gain after kickstarting turned off at update 401.

| Update | FDN only vs teacher (FDN / TLA) | Joint FDN+TLA vs teacher (FDN / TLA) | FDN only vs half-trained self (FDN) | Joint FDN+TLA vs half-trained self (FDN) |
| ---: | ---: | ---: | ---: | ---: |
| 200 | `50.0%` / `17.2%` | `51.6%` / `39.8%` | `54.7%` | `58.6%` |
| 400 | `70.3%` / `18.8%` | `57.8%` / `35.2%` | `60.9%` | `60.9%` |
| 600 | `71.9%` / `11.7%` | `64.8%` / `43.0%` | `64.1%` | `70.3%` |
| 800 | `70.6%` / `17.7%` | `68.3%` / `42.3%` | `57.0%` | `64.1%` |

Teacher rows use 32 crossed deals (`128` games) at updates `200–600` and 160 deals (`640` games) at update `800`. Half-training rows (`u` vs `u/2`) use 32 crossed deals (`128` games) at every update, with `0` missing games.

### 4. What did joint training cost in speed, compute, and training health?

Joint FDN+TLA took `22.27` active training hours (`100.2 s/update`, `9,792 games/hr`, `427 decisions/s`) versus `14.87` active hours (`66.9 s/update`, `14,885 games/hr`, `592 decisions/s`) for FDN only on the same two-slot L4—about `50%` more wall-clock time (`34%` lower game throughput) for the same 800 updates. Joint games averaged `9.7%` more decisions (`157.1` vs `143.2` decisions/game; `34.25M` vs `31.71M` learner transitions), and the joint arm hit three transient collection slowdowns (`89–124 decisions/s`). Both arms accelerated right after teacher kickstarting faded to exact zero at update 401 (`14,325 → 16,031` games/hr in FDN only; `9,469 → 10,160` games/hr in Joint across u301–400 vs u401–500). Because both ran on one shared two-slot rental, each recorded `$7.43` launcher cost (`$14.86` total, under the `$25` cap). Both stayed well within host and GPU memory (`3.11–3.24 GiB` peak RSS, `1.79–1.81 GiB` peak allocated CUDA) with zero non-finite values, zero rejected optimizer steps, and zero legal-probability underflows.

| Arm (800 updates, shared 2-slot L4) | Pace (`s/update`) | Throughput (`games/hr` / `dec/s`) | Decisions / game | Active hours | Launcher cost | Peak RSS / CUDA | FDN / TLA vs heuristic (u800) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| FDN only | `66.9 s` | `14,885` / `592` | `143.2` | `14.87 h` | `$7.43` | `3.11 / 1.79 GiB` | `65.2%` / `26.9%–27.0%`* |
| Joint FDN+TLA | `100.2 s` | `9,792` / `427` | `157.1` | `22.27 h` | `$7.43` | `3.24 / 1.81 GiB` | `64.4%` / `62.3%` |

\*Includes `1` missing game out of `640` scheduled.

### 5. What FDN bugs and engine issues surfaced, and what follow-up Tasks were filed?

Across `439,396` completed training games (`65.96M` transitions) and `16,128` scheduled evaluation games, the stress test produced **zero native panics**, **zero rules/replay-hash divergences**, and **zero numerical faults**. Every failed training game (`102 / 439,498` attempts, `0.023%`) and the `1` missing evaluation game (`1 / 16,128`, `0.006%`) replayed deterministically from its seed and decks to the exact same bound decision and error—all four were `OBSERVATION` v11 capacity limits, not engine crashes. No failed training game had rows learned in an earlier update. Beyond capacity limits, the stress test exposed a replay-CLI metadata bug on training ledgers, `16` action-cutoff truncations across `65.98M` decisions (`0.000024%`), three unexplained collection-rate slowdowns in the joint arm, and `10` unimplemented Foundations Special Guests (`SPG`) bonus-sheet cards that excluded `596` of `16,554` (`3.60%`) 17Lands trophy pools. Four follow-up Tasks were filed and launched to address them.

| Issue class | FDN only | Joint FDN+TLA | Cause and follow-up Task |
| --- | ---: | ---: | --- |
| Permanents per side `> 96` | `47` games | `18` games | Goblin token swarms (`Krenko, Mob Boss`, up to `178` permanents on one side). [MTG-548](loopflow://manabot/task/MTG-548) raised the default to `256` after freeze. |
| Continuation relations `> 64` | `2` games (+`1` eval) | `5` games | Stacked triggers (`Phoenix Fleet Airship` 21 abilities, `Extravagant Replication`, up to `66` in training and `73` in TLA eval deal `41011` leg 1). Covered by [MTG-548](loopflow://manabot/task/MTG-548). |
| Stack objects `> 32` | `8` games | `3` games | Mass triggers (`Authority of the Consuls` + 67 Goblins → `34`; `Homunculus Horde` copies / `Skyknight Squire` → `33`). Covered by [MTG-584](loopflow://manabot/task/MTG-584). |
| Fact rows `> 512` | `1` game | `18` games | Continuation-program fact rows reaching `551–599` (notably `Uncharted Voyage`, `Koh, the Face Stealer`, `Lost Days`, `Hungry Ghoul`). Covered by [MTG-584](loopflow://manabot/task/MTG-584). |
| Replay CLI failure on training ledgers | Affected | Affected | Replay CLI reads a missing `context.identities` key; direct engine replay succeeded on all `102` failures. Tracked in [MTG-583](loopflow://manabot/task/MTG-583). |
| Special Guests (`SPG`) deck admission | `596` pools excluded | Same frozen corpus | `10` FDN Special Guests bonus-sheet cards not yet defined in `managym` (`276/276` main-set booster cards admitted). Tracked in [MTG-544](loopflow://manabot/task/MTG-544). |
| Policy action truncation (`> 64` offers) | `5` decisions (`164` dropped) | `11` decisions (`78` dropped) | Declared `first-legal` cap across `31.72M` and `34.26M` decisions (`Modal`, `DeclareBlocker`, `ChooseTarget`). Retained in end-of-run diagnostics. |
| Collection-rate alerts | `0` alerts | `3` alerts | Joint collection dipped to `118`, `124`, and `89 decisions/s`; run completed cleanly and alerts did not isolate a specific rules or mana-payment defect. |

## What they support

- **Kickstarted self-play transfers cleanly to Foundations (exploratory):** Starting from the frozen TLA `w160l8` teacher (`45.5%` zero-shot vs `native-v4` on FDN), 800 updates of kickstarted self-play lifted both arms to `64.4–65.2%` vs `native-v4` and `68.3–70.6%` head-to-head against the teacher, with clean post-fade handoff at update 401 and continued half-training improvement through update 800.
- **Joint training prevents TLA collapse at a small FDN cost (exploratory):** FDN-only training quickly lost TLA play (`26.9%–27.0%` vs heuristic, `17.7%` vs teacher), whereas Joint FDN+TLA held `62.3%` vs heuristic (`80.3%` H2H over FDN only) while trailing FDN only by `3.0` points H2H (`47.0%`) and `0.8` paired points vs heuristic on Foundations, despite receiving `~36%` fewer FDN seat-games.
- **FDN engine stability at scale:** All `276` main-set FDN booster cards in 17Lands (`15,958` playable trophy pools) ran `439k+` training games and `16k+` evaluation games without a single native panic, rules divergence, or numerical instability; every failure traced cleanly to observation buffer sizing or tooling.
- **What these runs cannot settle:** Multi-seed variance (`n = 1` seed per arm); whether a `50/50` set-balanced mixture or longer horizon closes both the `3.0`-point FDN H2H gap and the `7.7`-point TLA H2H gap to the 2,000-update teacher; how much FDN lift came from TLA kickstarting versus fresh FDN self-play (no un-kickstarted FDN control was run); or rules correctness for abilities and non-booster FDN cards never exercised in these decks.

## Recommendation

1. **Carry joint multi-set training forward with `50/50` set-balanced sampling:** For a single model spanning Foundations and TLA, joint kickstarted self-play is the right baseline, but future runs should balance set sampling `50/50` (and account explicitly for cross-set vs within-set games) instead of concatenating unequal pool counts (`64.65%` / `35.35%`).
2. **Land the four follow-up fixes before the next multi-set campaign:** Merge the observation-capacity increases ([MTG-548](loopflow://manabot/task/MTG-548), [MTG-584](loopflow://manabot/task/MTG-584)), replay CLI fix ([MTG-583](loopflow://manabot/task/MTG-583)), and Foundations Special Guests cards ([MTG-544](loopflow://manabot/task/MTG-544)) so future runs have zero capacity-dropped evaluation games and full PremierDraft pool coverage.
3. **Run a replicated multi-seed study before claiming a finding:** Use at least `3` independent training seeds per arm, a longer horizon (`1,500–2,000` updates, giving joint training comparable per-set exposure), and—if measuring kickstart lift on a new set—a contemporaneous un-kickstarted FDN control.
4. **What would change this recommendation:** If `50/50` joint training at matched per-set exposure still trails single-set specialists by `>3–5` points across multiple seeds, or if joint wall-clock time stays `≥1.5×` single-set training after resolving the collection slowdowns, evaluate larger model capacity or separate per-set models instead.

## Caveats

- **Strongest confound — unequal per-set exposure and cross-set training games:** Concatenating the `14,374` FDN and `7,859` TLA pools gave the joint arm `64.64%` FDN seats (`~36%` less FDN exposure than FDN only) and `99,696` cross-set FDN-vs-TLA games (`45.7%` of attempts) that never appear in single-set held-out evaluation. Jack Heart wrote on 2026-12-01 UTC, “I think I would have preferred if this experiment were designed so that the FDN decks and TLA decks were weighted so that the overall set distribution was 50/50. As a note for later”.
- **Single training seed (`n = 1` per arm):** Deal-clustered 95% intervals (`±2.6` to `±3.6` points on 160 deals) reflect variation across held-out deals for two specific trained weights, not variation across independent training runs.
- **No fresh un-kickstarted FDN baseline:** Both arms kickstarted from the TLA teacher; this trial measures FDN-only vs joint training under kickstarting, not kickstarting versus training from scratch on FDN.
- **Shared L4 timing asymmetry and collection alerts:** Both arms started together on one 2-slot L4; FDN only finished at `14.87 h`, leaving Joint FDN+TLA running solo for its final `~7.4 h`. The joint arm's three collection-rate alerts (`89–124 decisions/s`) slowed wall-clock time without isolating a root cause.
- **Missing evaluation game and recovered training games:** One evaluation game (`1 / 16,128`, TLA deal `41011` leg 1) overflowed continuation relations (`73 > 64`) and is retained in the `640`-game denominator as missing (`[26.9%, 27.0%]`). Training recovered `102` overflowed games (`25,467` discarded rows, `0.039%` of transitions) and truncated `16` decisions past 64 offers.
- **Card-exposure boundary:** Training ledgers included all `14,374` playable FDN training decks (`273` distinct main-deck card names), and FDN evaluation dealt `266` distinct main-deck definitions into opening hands or draws—all within the `276` booster cards (`517` eligible FDN definitions exist including non-booster cards, and `10` Special Guests cards were excluded). Deck exposure does not prove rules coverage for every ability of all 517 FDN cards.

---

## Appendix: runs, corpus, receipts, and dated change log

### Run ledger and costs

All runs used frozen commit `c61dad81c9fa15325c723c47b5f66a44c02bb2a2` under Etude experiment `fdn_vs_fdn_tla`, each succeeding on attempt 1. Both training runs ran on rented L4 machine `mtg385-l4-pair-4f5415936d93` (deleted 2026-12-01 at 18:39 UTC); all evaluations ran on owned `mini-r2`. The stored experiment cap was `$25.00`; total launcher-reported cost was `$14.86`. A final Etude evaluation pass confirmed `0` unplayed matches across all `24` tournaments (`4,032 / 4,032` deal matches; `16,127` scored + `1` missing = `16,128` scheduled games).

| Etude run ID (`fdn_vs_fdn_tla/...`) | Commit | Machine | Work completed | Launcher cost |
| --- | --- | --- | --- | ---: |
| `fdn-only@40902` | `c61dad81c9fa` | `mtg385-l4-pair-4f5415936d93` (2-slot L4) | `800` updates (`221,338` completed games) | `$7.43` |
| `fdn-tla@40902` | `c61dad81c9fa` | `mtg385-l4-pair-4f5415936d93` (2-slot L4) | `800` updates (`218,058` completed games) | `$7.43` |
| `evals-9128095f7578` | `c61dad81c9fa` | `mini-r2` (owned) | `512 / 512` deal matches | `$0.00` |
| `evals-d1b025927a2b` | `c61dad81c9fa` | `mini-r2` (owned) | `288 / 288` deal matches | `$0.00` |
| `evals-1941575dd110` | `c61dad81c9fa` | `mini-r2` (owned) | `224 / 224` deal matches | `$0.00` |
| `evals-08aa4e795c06` | `c61dad81c9fa` | `mini-r2` (owned) | `352 / 352` deal matches | `$0.00` |
| `evals-531d7fbac42d` | `c61dad81c9fa` | `mini-r2` (owned) | `1,536 / 1,536` deal matches (`1` missing leg) | `$0.00` |
| `evals-7b906a3e393a` | `c61dad81c9fa` | `mini-r2` (owned) | `1,120 / 1,120` deal matches | `$0.00` |
| **Total** | | | **2 train runs, `4,032 / 4,032` eval deals** | **`$14.86`** |

### Frozen FDN 17Lands PremierDraft corpus and admission

Built with the same pipeline and holdout split rule as TLA (`experiments/tla_corpus.py --expansion FDN --all-trophies`, `experiments/tla_pools.py`, `manabot.pools.held_out_ids` with `SPLIT_RULE = "mtg-282-held-out-v1"`), retaining full main decks and sideboards for closed-decklist play:

- **Source dump:** `https://data.17landscapes.com/analysis_data/game_data/game_data_public.FDN.PremierDraft.csv.gz` (`59,955,163` bytes, `last_modified: Sun, 22 Nov 2026 18:52:17 GMT`, SHA-256 `fcabe5abc61cd46cd355611dd0e1ccff10b428537c630104d7c5e8f1e090fe64`).
- **Population audit:** `791,159` draft/match rows across `135,418` drafts; `16,576` drafts had ≥7 wins; `16,554` satisfied `complete-premier-trophies-v1` (exactly 7 wins, ≤2 observed losses, final win, final match ≤9; `22` anomalous drafts excluded; loss distribution: `1,804` 0-loss, `5,378` 1-loss, `9,372` 2-loss).
- **Card admission:** `276 / 276` main-set FDN booster cards in the 17Lands dump are supported and eligible in `managym` (`517 / 517` cards in `managym.set_cards(["fdn"])` are `eligible`). Ten Foundations Special Guests (`SPG`) bonus-sheet cards in 17Lands PremierDraft pools were not yet defined in `managym`: `Embercleave` (114 appearances), `Goblin Bushwhacker` (80), `Condemn` (71), `Paradise Druid` (58), `Fiend Artisan` (56), `Sphinx's Tutelage` (56), `Temporal Manipulation` (47), `Akroma's Memorial` (47), `Bloom Tender` (39), and `Grim Tutor` (36).
- **Frozen split (`experiments/data/mtg540/pools-v1/corpus.json`):** `10.0%` held out (`1,655 / 16,554`), matching TLA's `873 / 8,732` split ratio. Split assignment precedes playability filtering, so implementing the 10 SPG cards later never moves a pool across splits. Native whole-deck admission (`UniformDecks.check()`) passed across all `15,958` playable FDN trophy decks (main deck + sideboard).

| Split | Total FDN trophy pools | Playable FDN pools (`managym`) | Excluded (contains ≥1 SPG card) |
| --- | ---: | ---: | ---: |
| `train` | `14,899` | `14,374` (`96.48%`) | `525` (`3.52%`) |
| `held_out` | `1,655` | `1,584` (`95.71%`) | `71` (`4.29%`) |
| **Total** | **`16,554`** | **`15,958` (`96.40%`)** | **`596` (`3.60%`)** |

Reproducing the frozen corpus from the retained dump:

```bash
uv run --extra artifacts python -m manabot.data fetch experiments/data/mtg540/corpus-v1/games.csv.gz experiments/data/mtg540/corpus-v1/source.json
uv run python -m experiments.tla_corpus experiments/data/mtg540/corpus-v1 --source-dir experiments/data/mtg540/corpus-v1 --expansion FDN --all-trophies
uv run python -m experiments.tla_pools experiments/data/mtg540/corpus-v1/corpus.json experiments/data/mtg540/pools-v1/corpus.json --held-out 1655
```

### Model, teacher, and training-health receipts

- **Frozen teacher checkpoint:** `r2://manabot/jobs/tla_trophies_colab_500k_v2/w160l8@40902/out/policies/00002000-raw.safetensors` (`27,688,498` bytes, SHA-256 `26ff27b76cffd9a1076d5224b81886560262ee48a575c9cde5b9026520951f37`; verified compatible with the 1,209-card catalog via `model_interface`).
- **Recipe configuration:** `hidden_dim=160`, 8 layers, 8 heads, `focus_film=True`, `stream_norm=True`, `OBSERVATION` v11, `streams=256`, `transitions=64`, `rows=512`, `workers=4`, `threads=2`, `GameErrorPolicy(threshold=0.25, window=100, warmup=100, max_game_actions=40_000, recover_capacity=True)`. Evaluation deals: FDN `54000..54159`, TLA `40900..41059`.
- **Kickstart decay and numerical health:** Teacher policy weight logged `0.2` at update 1, `0.0005` at update 400, and exact `0.0` across updates `401–800`. Forward KL averaged `0.254 / 0.157 / 0.156 / 0.256` nats across u1–100 / u101–200 / u201–300 / u301–400 for FDN only and `0.274 / 0.158 / 0.168 / 0.186` nats for Joint FDN+TLA. Every 100th raw checkpoint (`u0` through `u800`) is present for both arms.

| Training health counter | FDN only (`fdn-only@40902`) | Joint FDN+TLA (`fdn-tla@40902`) |
| --- | ---: | ---: |
| Completed games | `221,338` | `218,058` |
| Recovered capacity-overflow games | `58` | `44` |
| Discarded learner rows | `13,942` | `11,525` |
| Learner transitions | `31,705,521` | `34,250,281` |
| Optimizer steps / skipped / rejected | `124,221` / `43` / `0` | `134,144` / `42` / `0` |
| Nonfinite values / legal underflows | `0` / `0` | `0` / `0` |
| Final loss / final entropy (u800) | `0.0984` / `0.2610` | `−0.0905` / `0.2518` |
| Action-cutoff overflows (decisions / dropped) | `5` (`1` ChooseTarget/`5`, `4` Modal/`159`) | `11` (`8` DeclareBlocker/`16`, `3` Modal/`62`) |
| Collection-rate escalations (UTC) | `0` | `3` (Nov 30 23:12 `118/s`; Dec 1 04:34 `124/s`; Dec 1 11:14 `89/s`) |

### Deterministic failure reproducers and follow-up Tasks

- **Permanents `> 96` ([MTG-548](loopflow://manabot/task/MTG-548), PR #665):** FDN only seed `51016` (action `163`) hit `agent_permanents 178 > 96` (`170` Goblin tokens).
- **Continuation relations `> 64` ([MTG-548](loopflow://manabot/task/MTG-548), PR #665):** Joint seed `51500` (original ledger line `780`, action `558`) reproduced `66 > 64` (`24` continuation frames, `42` effect-execution references, `21` `Phoenix Fleet Airship` abilities on the stack); seed `59083` (action `805`) also reproduced `66 > 64` with `21` `Phoenix Fleet Airship` abilities. Evaluation run `evals-531d7fbac42d` (`fdn-only@40902` u800 vs `native-v4`, TLA deal `41011`, leg 1, match `2aad57d49a3547df3ebe2bd16ed6501b8507c41af01f8c73b2cfb1a28c4bccf6`) reproduced `continuation relations 73 > 64` at action `249`.
- **Stack `> 32` ([MTG-584](loopflow://manabot/task/MTG-584), PR #683):** FDN only seed `65868` (action `191`) reproduced `stack 34 > 32` (`34` `Authority of the Consuls` triggers with `67` Goblins on the battlefield); six additional failures reproduced `33 > 32` from `Homunculus Horde` triggers.
- **Facts `> 512` ([MTG-584](loopflow://manabot/task/MTG-584), PR #683):** Joint seed `113993` (original ledger line `62705`, action `138`) reproduced `599 > 512` continuation-program fact rows; FDN only seed `102833` (action `168`) reproduced `551 > 512` (`546` continuation-program rows plus `5` other facts).
- **Replay CLI ([MTG-583](loopflow://manabot/task/MTG-583), PR #679)** and **Special Guests ([MTG-544](loopflow://manabot/task/MTG-544), PR #667):** Track the missing `context.identities` ledger key and the 10 excluded SPG bonus-sheet cards.

### Artifact store and published evidence

Original attempt ledgers remain in each Etude training run at `out/game-attempts/0000.jsonl`. All 22 published corpus, training-health, replay, evaluation-score, per-game outcome, and raw update-800 checkpoint files under `experiments/data/mtg540/` are indexed in [`experiments/data.manifest.json`](../data.manifest.json) and stored in the artifact store:

```sh
uv run --extra artifacts python -m manabot.data fetch experiments/data/mtg540/results
```

### Dated change log

- **2026-11-30 (`c61dad81c`):** Froze the FDN 17Lands PremierDraft trophy corpus (`15,958` playable pools, `596` excluded for 10 SPG cards), verified whole-deck native admission, implemented [`experiments/fdn_vs_fdn_tla.py`](../fdn_vs_fdn_tla.py), launched `fdn-only@40902` and `fdn-tla@40902` on two-slot L4 `mtg385-l4-pair-4f5415936d93` under `--max-usd 25`, and filed [MTG-544](loopflow://manabot/task/MTG-544) (SPG cards) and [MTG-548](loopflow://manabot/task/MTG-548) (permanent/continuation capacity limits).
- **2026-12-01 (`9ec23581e`):** Both 800-update runs succeeded on attempt 1 (`$7.43` each, `$14.86` total); L4 `mtg385-l4-pair-4f5415936d93` deleted at 18:39 UTC. Replayed all `102` failed training games and the `1` failed evaluation leg deterministically, published endpoint policies and failure receipts to the artifact store, and filed [MTG-583](loopflow://manabot/task/MTG-583) (replay CLI) and [MTG-584](loopflow://manabot/task/MTG-584) (stack/fact capacity limits).
- **2026-12-01 (`22bda74f2`):** Completed all `4,032` held-out FDN and TLA deal matches across 6 evaluation runs on owned `mini-r2` (`$0.00`), verified zero remaining unplayed matches, and published `evaluation-games.csv.gz` and `evaluation-scores.csv` to the artifact store and manifest.
- **2026-12-01:** Finalized the exploratory report in the standard reader-first structure (question, method, results, what they support, recommendation, caveats, closing appendix), keeping the single missing evaluation game in the `640`-game denominator with explicit `[0, 1]` bounds, adding paired whole-deal differences and throughput/cost tables, and preserving Jack Heart's 2026-12-01 UTC note on `50/50` set weighting.
