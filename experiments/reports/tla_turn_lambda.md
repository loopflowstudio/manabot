# Own-turn trace decay on TLA trophies

**Stage 1 is exploratory.** At 00:11 UTC on December 3, three arms were training and nine were awaiting a worker. Held-out strength, cast timing and critic calibration await the update-100 screen. Early training on seed `40902` showed higher pass-priority retention with own-turn policy decay and faster updates on the candidates’ revision.

1. **The incumbent under-samples passes throughout training.** Across 59 sealed updates (`2,891,825` learner transitions, `15,683` games), the per-decision control stayed numerically fault-free (`0` faults, critic explained variance `0.356 → 0.939`) and delivered its update-50 raw checkpoint, while global top-quartile `|A|` filtering retained `Pass priority` at only **`17.0%`** versus **`28.0%`** for `Cast spell` (`17.3%` vs `29.9%` over updates 41–50).
2. **Own-turn policy decay raises pass retention.** On the identical update-1 rollout batch (`59,006` rows), `Pass priority` retention rose from **`12.6%`** in the control to **`16.9%`** (`+4.3 pp`) under higher per-decision policy λ (`0.85`) and **`20.7%`** (`+8.1 pp`, `1.65×` control) under own-turn policy λ (`0.50`). Across sealed updates `1–5`, `Pass priority` averaged **`24.1%`** under own-turn decay, near the `25.0%` global target, compared with **`20.5%`** for higher per-decision λ and **`17.3%`** for control.
3. **Candidates with actor-only teacher forwarding took 34.5–37.5% less active time per update.** Across matched updates `1–5` on shared Colab L4s, the two PR #700 candidates averaged **`217.8–228.6` seconds/update** (`4,057–4,284` games/hour, `4.13–4.16` ms/decision) compared with **`348.8` seconds/update** (`2,675` games/hour, `6.24` ms/decision) for the pre-PR #700 control. The teacher-forward share fell from `53.0%` to `21.8–22.0%`. Equal-time comparisons against this control combine the revision and trace-clock effects.

**What changes next:** Keep the incumbent default unchanged, let the control and active L4 candidates finish update 100 (resuming the control under its existing run ID if its worker window expires early), monitor the own-turn arm's wider advantage dispersion and early value loss, and run policy-only 32-deal evaluation on `mini-r2` once update-100 checkpoints land.

## Question

On the stabilized `w384l8` TLA trophy self-play stack with policy-only kickstarting, does counting policy or critic trace decay (λ) in **own-turn rounds** rather than per mechanical decision:

1. Improve held-out playing strength head-to-head against the incumbent per-decision recipe and against the `native-v4` heuristic at matched updates and matched active training time?
2. Reduce Main 1 spell-casting impatience—increasing Main 2 and opponent-turn casting when both casting and passing are legal—without hurting critic calibration or playing strength?
3. Benefit further from softening the global actor advantage filter from top-quartile (`0.75`) to top-half (`0.50`) if an own-turn setting advances past screening?

The motivation is credit attenuation across multi-decision turns. At the incumbent per-decision policy λ = 0.50, eight mechanical decisions inside one turn carry only `0.50^8 = 1/256` of a later surprise. At λ = 0.50 per own turn, all decisions within one round (own Main 1, combat, own Main 2, and the following opponent turn) keep weight `1.0`, and decay applies only when the learning seat starts a new own turn (including extra turns), so crossing two own-turn starts carries `0.25`. Including a higher per-decision policy arm (`0.85`) separates horizon length from the turn-based clock unit.

Stage 1 and Stage 2 are exploratory screening and branching stages. Stage 3 confirmation requires committing a finding paragraph (finalist, expected numeric effect, refuting result, strongest confound, matching clocks, remaining cap, and paired deals) before scoring its first confirmation game.

## Method

### Model, recipe, and own-turn clock

All arms are declared in [`experiments/tla_turn_lambda.py`](../tla_turn_lambda.py) and share the stabilized `w384l8` scalar-critic architecture: width `384`, `8` attention layers, `6` heads, FFN width `1536`, focus FiLM, stream normalization, QK normalization, and logit z-loss `0.0001`. CUDA training uses BF16, one epoch, and 256-row minibatches. The critic trains on every row; the actor keeps the global top quartile of absolute advantage (`advantage_quantile=0.75`, subject to the `0.01` floor). Both seats sample TLA trophy decks independently from the same training split.

Every stage is a prefix of the same planned 400-update schedule. Policy-only kickstarting from the frozen `w160l8` update-2000 teacher (`tla_trophies_colab_500k_v2/w160l8@40902`) starts at `policy_weight=0.2` and fades linearly to exact `0.0` over `200` updates (`value_weight=0.0`). Every job saves raw checkpoints every `50` updates. Rollout collection records the acting seat's round for each decision. `DampedPolicyLearning` configures `policy_lambda_clock` and `value_lambda_clock` independently (`"decision"` or `"own-turn"`). Both default to `"decision"` and each estimator uses the round count only when its clock is set to `"own-turn"`.

### Adaptive three-stage sweep

| Sweep family | Arms | Policy trace decay | Critic trace decay |
| --- | ---: | --- | --- |
| Per-decision control and horizon check | 2 | 0.50 or 0.85 per decision | 0.80 per decision |
| Own-turn policy decay | 4 | 0.30, 0.50, 0.70, or 0.85 per own turn | 0.80 per decision |
| Own-turn critic decay | 3 | 0.50 per decision | 0.50, 0.70, or 0.85 per own turn |
| Own-turn policy and critic decay | 3 | 0.30, 0.50, or 0.70 per own turn | 0.50, 0.80, or 0.85 per own turn (paired) |

1. **Stage 1 — Screen to update 100 (1,200 scheduled updates).** Train all 12 arms on seed `40902` in shared Colab slots (`colab-l4-4x-s2` or `colab-g4-s4` within the `$25.00` experiment limit). Rank the 11 candidates by head-to-head score against the matched control and retain at most five candidates plus control. Break unresolved adjacent ties using paired `native-v4` score, then cast-timing patience and critic calibration. Keep both single-clock families represented when their strongest members are competitive, using an optional update-150 extension (`+50` updates per selected arm) only if needed to resolve which family survives.
2. **Stage 2 — Extend and branch to update 300.** Continue the control and the strongest two survivors from their saved end-of-run state via `etude continue` (restoring optimizer, collector, counters, and absolute kickstart schedule). Use a fourth slot to combine the strongest policy-only and critic-only settings by branching from the selected policy-only parent, comparing it against the parent's unchanged continuation. If that combination already won Stage 1, use the branch slot to lower `advantage_quantile` to `0.50` and measure pass-priority retention directly. Record parent run, branch point, settings, and clocks. Select one finalist for confirmation, or end the sweep as exploratory if none merits more training.
3. **Stage 3 — Fresh-seed confirmation to update 400 (1,600 fresh updates).** Before the first confirmation score, commit a finding paragraph naming the finalist, prediction, refutation, confound, clocks, remaining cap, and paired deals. Train the finalist and control from scratch on both independent seeds `57201` and `57202` on matched hardware and revision, reporting each seed's paired result alongside the pooled result.

### Separating skill, deck strength, rules, exposure, and compute

- **Policy-only evaluation (no search):** All held-out games evaluate raw sampled checkpoints with no search assistance, scored on the owned `mini-r2` pool (`$0.00` marginal rental cost).
- **Deck strength and seat order:** Every comparison uses the same 32 held-out TLA trophy deck pairs (deal seeds `40900–40931`) played in four crossed seat/deck legs (128 games per seed per checkpoint), cancelling deck strength and play/draw order within each deal. Differences are paired by deal with deal-clustered uncertainty intervals; independent training seeds are the replication unit for any method claim. All invalid, truncated, or missing games stay in the denominator as missing.
- **Rules invariance:** Game rules are unchanged relative to the incumbent. The own-turn clock adds only a per-seat integer round counter to rollouts, and cast-timing counts are read-only evaluation reducers.
- **Exposure and clocks:** Comparisons report matched updates alongside actual learner decisions and active training seconds. Equal-time head-to-head comparisons reuse the matched-update games when active training seconds agree within 15% of the longer run, and otherwise pair against the nearest bracketing control checkpoint within the same 15% tolerance. Because Stage 1 candidates include PR #700 (`037af29bc`, skipping teacher forwards on unselected actor rows) while the Stage 1 control began before it, equal-update comparisons keep the same training objective and equal-time comparisons are confounded by PR #700's speedup until matched in Stage 3.
- **Patience and actor retention:** On priority decisions where both casting a spell and passing priority are legal, report casts divided by offers separately for own Main 1, own Main 2, and the opponent's turn, plus Main 1's share of own main-phase casts, pooling counts and showing denominators. Measure actual actor retention from training `selection_groups`, summing retained and eligible rows over terminal-distance bins separately by decision type.
- **Critic calibration:** At each promotion read, run the frozen MTG-566 value-calibration probe (`1a9d996c4`) on the first 16 held-out deals per checkpoint (four crossed self-play games per deal), converting scalar value `V` to win probability `(V + 1) / 2` and comparing Brier score and 20-bin expected calibration error by deal, alongside game coverage, truncated games, and decision-row counts.

## Results

### 1. Held-out playing strength (vs incumbent control and `native-v4`)

No held-out games have been played yet because zero arms have reached the update-100 screen. The control delivered its raw update-50 checkpoint (`2,442,049` learner transitions at `15,185.3` active training seconds), which provides an intermediate bracketing point for equal-time pairing once the faster PR #700 candidates reach update 100.

### 2. Cast timing patience, actor pass retention, and critic calibration

Held-out cast timing (Main 1 vs Main 2 and opponent-turn cast rates) and the MTG-566 critic-calibration probe await update-100 checkpoints. Sealed training `selection_groups` from seed `40902` already isolate how the three active credit rules redistribute the global `25.0%` top-quartile actor budget across decision types—both on the **identical update-1 rollout batch** (`59,006` eligible rows, `14,752` retained across every arm before policies diverge) and across **matched updates `1–5`** (`263,572–279,417` rows per arm).

In the per-decision control, pass under-sampling is not a transient start-of-run quirk: across all `59` sealed updates (`2,891,825` eligible rows, `722,986` retained), `Pass priority` stays suppressed at **`17.0%`** (`167,884 / 985,027`) while `Cast spell` sits at **`28.0%`** (`87,093 / 311,288`, a `−10.9 pp` pass-minus-cast gap that widens to `17.3%` vs `29.9%` over updates `41–50`), and `Declare blocker` reaches **`38.5%`**. On the identical update-1 batch, raising per-decision policy λ from `0.50` to `0.85` lifts `Pass priority` retention from **`12.6%`** to **`16.9%`** (`+4.3 pp`) and drops `Cast spell` from **`32.6%`** to **`16.6%`**; switching to own-turn policy λ = `0.50` lifts `Pass priority` further to **`20.7%`** (`+8.1 pp`, `1.65×` control) and lifts combat declarations (`Declare attacker` `15.8% → 27.4%`, `Declare blocker` `12.7% → 21.4%`). Across matched updates `1–5`, `Pass priority` reaches **`24.1%`** (`14,127 / 58,687`) under own-turn policy decay—nearly matching the `25.0%` global target—flipping the pass-minus-cast gap from `−6.9 pp` (control) to `+1.1 pp` (higher per-decision) and `+4.4 pp` (own-turn).

| Decision type | Control, u1 identical batch (`59,006` rows) | Per-decision λ = 0.85, u1 identical batch | Own-turn policy λ = 0.50, u1 identical batch | Control, u1–5 (`279,417` rows) | Per-decision λ = 0.85, u1–5 (`263,572` rows) | Own-turn policy λ = 0.50, u1–5 (`274,796` rows) | Control, u1–59 (`2,891,825` rows) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Pass priority | `12.6%` (`1,392 / 11,083`) | `16.9%` (`1,874 / 11,083`) | `20.7%` (`2,292 / 11,083`) | `17.3%` (`11,278 / 65,302`) | `20.5%` (`12,008 / 58,511`) | `24.1%` (`14,127 / 58,687`) | `17.0%` (`167,884 / 985,027`) |
| Cast spell | `32.6%` (`1,966 / 6,030`) | `16.6%` (`1,000 / 6,030`) | `18.9%` (`1,140 / 6,030`) | `24.2%` (`7,342 / 30,383`) | `19.4%` (`5,483 / 28,261`) | `19.6%` (`5,715 / 29,092`) | `28.0%` (`87,093 / 311,288`) |
| Play land | `13.2%` (`631 / 4,787`) | `17.1%` (`819 / 4,787`) | `13.7%` (`657 / 4,787`) | `12.2%` (`2,883 / 23,577`) | `17.9%` (`4,053 / 22,625`) | `14.0%` (`3,245 / 23,235`) | `24.0%` (`56,860 / 237,004`) |
| Declare attacker | `15.8%` (`1,243 / 7,862`) | `23.4%` (`1,836 / 7,862`) | `27.4%` (`2,153 / 7,862`) | `27.0%` (`10,114 / 37,398`) | `31.6%` (`11,205 / 35,431`) | `30.8%` (`11,354 / 36,914`) | `29.2%` (`113,942 / 390,116`) |
| Declare blocker | `12.7%` (`306 / 2,402`) | `20.5%` (`492 / 2,402`) | `21.4%` (`514 / 2,402`) | `23.2%` (`2,916 / 12,579`) | `28.5%` (`3,298 / 11,571`) | `22.9%` (`2,651 / 11,578`) | `38.5%` (`48,255 / 125,369`) |
| Activate ability | `27.5%` (`1,854 / 6,746`) | `20.4%` (`1,374 / 6,746`) | `29.6%` (`2,000 / 6,746`) | `26.4%` (`6,738 / 25,496`) | `21.9%` (`5,395 / 24,640`) | `30.4%` (`8,019 / 26,409`) | `22.9%` (`35,640 / 155,527`) |
| Choose target | `42.1%` (`1,284 / 3,051`) | `37.3%` (`1,139 / 3,051`) | `34.0%` (`1,038 / 3,051`) | `37.4%` (`5,037 / 13,452`) | `32.2%` (`4,157 / 12,922`) | `29.0%` (`3,811 / 13,148`) | `34.1%` (`48,298 / 141,586`) |
| **All decision types** | **`25.0%`** | **`25.0%`** | **`25.0%`** | **`25.0%`** | **`25.0%`** | **`25.0%`** | **`25.0%`** |

### 3. Training pace, numerical health, and compute cost

All three active runs recorded zero numerical faults (`0` nonfinite values, `0` rejected steps, `0` skipped steps, `0` legal-probability underflows, `0` empty actor batches). Through update `59`, the control remained stable: critic explained variance climbed from `0.356` (u1) to `0.931` (u25) and `0.939` (u59), teacher policy KL fell from `0.636` to `0.168`, average game length settled from `228.7` to `171.3` decisions/game, and memory stayed flat (`3.17–3.31` GiB host RSS, `4.53–5.67` GiB peak allocated CUDA, `7.29–7.33` GiB reserved VRAM). Across all `59` updates (`17,974.3` active seconds, `15,683` games, `11,325` optimizer steps), the control averaged **`304.6` seconds/update** (`3,141` games/hour, `6.22` ms/decision), spending `84.2%` of active time in learning and **`53.8%`** (`163.9` s/update) in the frozen teacher forward pass. At that pace, the remaining `41` updates need `~3.47` active hours—running past the worker's `2026-12-03 02:07 UTC` deadline by roughly an hour and likely requiring one resume under the same run ID.

On the second shared Colab L4, PR #700's actor-only teacher forwarding cut update time sharply across matched updates `1–5`: **`217.8` seconds/update** (`4,284` games/hour, `4.13` ms/decision, **`−37.5%`** per update vs control's `348.8` s/update) for higher per-decision λ (`0.85`) and **`228.6` seconds/update** (`4,057` games/hour, `4.16` ms/decision, **`−34.5%`** per update) for own-turn policy λ (`0.50`). Teacher-forward time fell `73–74%` (`184.8` s/update down to `47.6–50.3` s/update, `21.8–22.0%` of active time), matching the `25%` actor selection rate. At `~218–229` s/update (`~6.1–6.4` hours for 100 updates), both L4 candidates fit comfortably inside their `2026-12-03 11:55 UTC` rental window.

Two early telemetry differences in the own-turn policy arm (`0.50` per own turn) warrant tracking through update 100: unattenuated within-turn credit widens advantage dispersion by `2.5–3.5×` (`advantage_std` `0.431` at u1 and `0.380` at u5 vs `0.173 → 0.109` in control and `0.236 → 0.184` in per-decision `0.85`), and at update 5 it shows higher value loss (`0.156` vs `0.016` control and `0.011` per-decision `0.85`), lower explained variance (`0.403` vs `0.504` and `0.479`), higher entropy (`0.990` vs `0.902` and `0.916`), and a higher reserved VRAM peak (`10.29` GiB vs `7.29` GiB).

| Active arm (shared Colab L4, seed `40902`) | Sealed window | Pace (`s/update`) | Throughput (`games/hr`) | Cost (`ms/decision`) | Teacher forward share | Critic EV (u1 → end) | Numerical faults | Accrued / cap share |
| --- | --- | ---: | ---: | ---: | ---: | --- | ---: | --- |
| Per-decision control (`0.50` / `0.80`, pre-PR #700) | u1–u5 | `348.8` | `2,675` | `6.24` | `53.0%` (`184.8` s/u) | `0.356 → 0.504` | `0` | — |
| Per-decision control (`0.50` / `0.80`, pre-PR #700) | u1–u59 | `304.6` | `3,141` | `6.22` | `53.8%` (`163.9` s/u) | `0.356 → 0.939` | `0` | `~$0.60` accrued (u60 live) |
| Higher per-decision policy (`0.85` / `0.80`, PR #700) | u1–u5 | `217.8` (`−37.5%`) | `4,284` | `4.13` | `21.8%` (`47.6` s/u) | `0.356 → 0.479` | `0` | `~$0.06` accrued (u7 live) |
| Own-turn policy (`0.50` round / `0.80` dec, PR #700) | u1–u5 | `228.6` (`−34.5%`) | `4,057` | `4.16` | `22.0%` (`50.3` s/u) | `0.356 → 0.403` | `0` | `~$0.06` accrued (u6 live) |
| **Experiment total (7 admitted, 0 finished)** | **0 held-out games** | — | — | — | — | — | **`0`** | **`$12.60` committed of `$25.00`** |

## What they support

- **Implementation checks and mid-run stability:** All 17 GitHub Actions checks passed on the software PR head `11f1354b7`; 139 focused training and evaluation tests passed on the experiment branch; the public API snapshot matched; and local CPU continuation plus 32-deal job selection passed offline. On GPU, the `w384l8` control ran 59 updates (`2.89M` learner transitions) with zero numerical faults, flat memory, and `0.939` critic explained variance.
- On the identical update-1 batch, both longer traces raised pass retention above cast retention. That pattern persisted across updates 1–5, when the policies were already collecting different trajectories.
- The drop in measured teacher-forward time accounts for most of the observed per-update speed difference. The runs also used different trace clocks or λ values and ran on separate shared rentals.
- **What cannot be concluded:** Zero held-out games have been played. These telemetry reads say nothing yet about held-out playing strength (head-to-head or vs `native-v4`), held-out Main 1 / Main 2 / opponent-turn cast timing, critic calibration, or whether own-turn policy decay's wider advantage dispersion (`0.38–0.43`) helps or hurts policy quality by update 100.

## Recommendation

1. **Keep the incumbent default unchanged.** Per-decision λ (`0.50` policy, `0.80` critic) and global top-quartile actor filtering remain the default until held-out Stage 1–3 evidence is collected and reviewed.
2. **Finish the active L4 arms to update 100 and fill freed slots.** Check control's delivered state around the `2026-12-03 02:07 UTC` worker deadline and resume `tla_turn_lambda/control@40902` under its existing run ID if it stops short of update 100. Watch the own-turn policy arm's value loss, explained variance, and VRAM ceiling as it trains past early updates. Refill freed Colab slots through the end of their rentals within the `$25.00` experiment limit once Etude admits per-job-uncapped quotes (or if G4 workers actually start).
3. **Score update 100 on owned `mini-r2` using equal updates first.** After each eligible checkpoint lands, run policy-only 32-deal evaluation (`128` games per matchup, keeping any missing games in the denominator) plus the frozen MTG-566 calibration probe. Treat equal-update head-to-head as the primary Stage 1 ranking because the control predates PR #700's throughput speedup.
4. **Enforce the `$25.00` cap at every promotion.** Verify live quotes and remaining headroom before Stage 2 and Stage 3; if fresh-seed confirmation on matched hardware and revision cannot fit within the remaining budget, close the sweep as exploratory and keep the incumbent.
5. **What would change this recommendation:** Only replicated fresh-seed Stage 3 evidence (seeds `57201` and `57202` at update 400 on matched hardware and revision, paired across the 32 crossed deals) showing a clear playing-strength gain—or matched strength with substantially better cast patience and unharmed critic calibration at acceptable compute cost—would justify changing the default trace clock or actor filter.

## Caveats

- **Exploratory early telemetry (zero held-out games):** All comparisons between arms currently come from updates `1–5` on one seed (`40902`) while kickstarting is at `0.196–0.200`. Early actor retention cannot substitute for held-out playing strength, cast-timing rates, or critic calibration.
- **PR #700 throughput confound on equal-time comparisons:** Stage 1 candidates include PR #700 (`037af29bc`), which saves `~35–38%` active time per update relative to the pre-PR #700 control. Matched-update comparisons keep the exact same training objective, but equal-time comparisons against this Stage 1 control mix trace-clock effects with teacher-forward speed. Stage 3 confirmation must run control and finalist on the same revision and hardware.
- **Early own-turn dispersion and VRAM watch item:** Own-turn policy λ = `0.50` produces `2.5–3.5×` wider advantage standard deviation (`0.38–0.43` vs `0.11–0.17` control), showed a higher update-5 value loss (`0.156`) and lower explained variance (`0.403`), and spiked to `10.29` GiB reserved VRAM (vs `7.29` GiB). Five updates cannot tell whether this settles harmlessly or causes instability later.
- **Worker-window tightness and shared-L4 contention:** At `304.6` seconds/update on the shared two-slot L4 (`colab-l4-4x-s2-6cbfb10af1ab`, co-tenant `tla_fdn_champion/w384l8@65501`), control needs `~3.47` more active hours for its remaining `41` updates against a `2026-12-03 02:07 UTC` worker deadline, so it will likely stop near updates `84–88` and require a resume from saved state (`save-00000041` or newer).
- Colab refused the four-arm G4 acquisition with HTTP 503. Etude also requires a per-job USD cap on L4 submissions, even with the experiment limit in place. This blocks the nine unstarted arms. [Etude admission task](loopflow://etude/task/9865bd)
- **Early teacher overlap and shared history:** Stage 1 stops halfway through the 200-update linear kickstart fade, while every arm still receives teacher pull; an early screen leader can lose its edge once kickstarting reaches zero. Stage 2 continuations share seed `40902`'s update-100 weights and optimizer state; only Stage 3's fresh runs (`57201`, `57202`) provide independent replication.
- **Behavioral timing confounds:** Shifts in Main 1, Main 2, or opponent-turn cast rates can arise from changes in spell availability, curve, or game length rather than better timing, and must always be read beside paired strength, pooled denominators, draws, and critic calibration on the same deals.

## Appendix: Run ledger, receipts, and launch commands

### Dated change log

- **2026-12-02 (local CPU check, commits `11f1354b7` / `80c0c4f03`):** A local CPU smoke run with the trophy corpus and `w160l8@40902` u2000 teacher saved `u1`. A child continuation restored its optimizer and collector, switched `value_lambda_clock` from `own-turn` to `decision`, and saved `u2`. Etude's offline evaluation check selected the parent's `u1` and the child's `u2` for 32 deals each. These were unscored execution checks (`$0.00`).
- **2026-12-02 18:05 UTC (quote and merge check, commit `ace24b666`):** Etude quoted `USD 2.80` for the first two `u100` arms (`control` and `decision-085`, seed `40902`) sharing the existing Colab L4 (`colab-l4-4x-s2`). Etude reported zero training and evaluation runs and `USD 0.00` committed against the `USD 25.00` experiment limit. Ordinary merge of [PR #706](https://github.com/loopflowstudio/manabot/pull/706) returned HTTP 405 because GitHub still expected `Tests Result`, even though the check passed on head `11f1354b7` in [CI run `46933725081`](https://github.com/loopflowstudio/manabot/actions/runs/46933725081). Auto-merge is enabled.
- **2026-12-02 18:09 UTC (report verification):** Re-checked Etude and GitHub state: `etude runs --experiment tla_turn_lambda` returned `0` runs, `etude limits` confirmed `$0.00 of $25.00 committed`, `colab-l4-4x-s2-6cbfb10af1ab` remained available (rented until `2026-12-03 14:45 UTC`), and PR #706 remained open (`mergeable: true`, `mergeable_state: blocked`, `auto_merge` squash enabled) with all 17 check-runs on `11f1354b75d38993c83144eb4a6397ab4cc0bca7` (`Tests Result` included) completed with `success`.
- **2026-12-02 18:30 UTC (Stage 1 launch):** The immediate launch encountered a busy scheduler lock and recorded no run. Queuing the same control succeeded on `colab-l4-4x-s2-6cbfb10af1ab`, alongside `tla_fdn_champion/w384l8@65501`. Etude reported update 1. The L4 is a shared, existing rental.
- **2026-12-02 18:59 UTC (control telemetry):** Etude's sealed u1–u5 rows recorded 279,417 learner transitions in 1,743.84 active training seconds, with zero nonfinite values, rejected steps or skipped steps. R2 listed the raw u0 policy. At the observed pace u100 would take about 9.7 active hours, longer than the worker window ending December 3 at 02:07 UTC. A new G4 quote had no price until assignment. No additional machine was rented.
- **2026-12-02 19:09 UTC (report refresh from R2 sealed blocks):** Read sealed updates `1–7` of `tla_turn_lambda/control@40902` (attempt `55dc128b4ac1`) from `r2://manabot/jobs/tla_turn_lambda/`: `1,818` completed training games, `368,704` learner transitions, `1,444` optimizer steps in `2,278.67` active training seconds (`325.5` s/update average; `267.4` s/update across u6–7 as games shortened from `228.7` to `167.8` decisions/game; `1,221.11` s in `teacher_forward`), with zero numerical faults. Confirmed R2 state snapshot `out/state/save-00000005` and raw u0 checkpoint (`c6c258ce...`). Live Etude status reported update `8` (`~0.88 CU` / `~$0.09` accrued, `$1.80` of `$25.00` committed); PR #706 remained open. No new run was started.
- **2026-12-02 23:05 UTC:** The named G4 acquisition (`colab-g4-s4-e08c7e5055ab`) ended without a rental after Colab returned HTTP 503. The two candidate runs below share the new L4 through Etude. The immediate paired launch encountered a scheduler lock, then queueing the same pair succeeded. Candidate source includes PR #700 (`037af29bc`), which skips teacher forwards on rows excluded from the actor loss. The change preserves the update objective. Its realized timing in this sweep will come from each run's active seconds.
- **2026-12-02 23:13 UTC:** Etude admitted the three value-only arms and the central combined arm together on the G4 supply. Its acquisition log records repeated HTTP 503 responses. Before the four workers start, neither the machine timer nor a transient `renting` status establishes an allocation. The two L4s have four occupied slots, including one from the FDN experiment. Keep Colab rentals through their windows. Future Colab jobs omit individual dollar limits, with the USD 25 aggregate limit still in force. The live scheduler rejected an uncapped quote for `policy-070` on `colab-l4-4x-s2` before placement. [Etude admission task](loopflow://etude/task/9865bd) · [Etude immediate-launch lock task](loopflow://etude/task/93ff2a)
- **2026-12-02 23:33 UTC (report refresh from R2 sealed blocks across three active arms):** Read sealed R2 metric blocks for `control@40902` (`u1–u59`: `15,683` games, `2,891,825` transitions, `17,974.28` active s; `u50` raw checkpoint `852b7493...` delivered at `15,185.31` s; state snapshot `save-00000041`), `decision-085@40902` (attempt `33ef47f85b63`, `u1–u5`: `1,296` games, `263,572` transitions, `1,089.04` active s; `save-00000002`), and `policy-050@40902` (attempt `6e7fea72bffa`, `u1–u5`: `1,288` games, `274,796` transitions, `1,142.88` active s; `save-00000002`). Zero numerical faults across all three runs; `0` held-out games scored. Live Etude status reported `control@40902` at u60 (`~6.00 CU` / `~$0.60`), `decision-085@40902` at u7 (`~0.62 CU` / `~$0.06`), `policy-050@40902` at u6 (`~0.62 CU` / `~$0.06`), and the four G4 arms (`value-050`, `value-070`, `value-085`, `both-050-080`) in transient `renting` on `colab-g4-s4-1ddc592febf9` (`starting`, rented until `2026-12-03 11:47 UTC`, CU rate unobserved, no worker confirmed started). Experiment commitment remained `$12.60 of $25.00`. Five Stage 1 candidates (`policy-030`, `policy-070`, `policy-085`, `both-030-050`, `both-070-085`) remain unadmitted. No new run was started.
- **2026-12-02 (publication sync):** The evaluation definition now fingerprints the shared held-out scorer after its move on `main`. All 32 schedules resolve to the same deck pairs and crossed seating. The queue selects declared milestones and successful endpoints. A failed run's earlier checkpoint can still serve as a matched-time control. Remaining screen arms use the pre-sync revision with PR #700 and the updated Colab admission settings.
- **2026-12-03 00:11 UTC.** At committed revision `f60846d81159c30fc64cc9e2c283c52757651e60`, Etude rejected both a new L4 submission for `policy-070@40902` and an L4 resubmission of `value-050@40902` with `--resume` before placement. Both required a per-job `max_usd`. Four arms retained their G4 queue entries, five awaited admission, and Etude reported $12.60 committed against $25.00. R2 held raw policies through u50 for control and u0 for both active candidates. [Etude admission task](loopflow://etude/task/9865bd)

### Run ledger and identities

| Item | Identifier / commit | Cost (USD) | Notes |
| --- | --- | ---: | --- |
| Stage 1 control | `tla_turn_lambda/control@40902` (attempt `55dc128b4ac1`) at `f4986ef3964f23a749e6fb0ece2282eb3ada4ed3` | `$1.80` committed (`~$0.67` accrued at u67; final pending) | Running on `colab-l4-4x-s2-6cbfb10af1ab`; live u67; `u50` raw checkpoint and `save-00000048` in R2 |
| Stage 1 higher per-decision policy λ | `tla_turn_lambda/decision-085@40902` (attempt `33ef47f85b63`) at `1a3eb1b1ffa6738ef6938245a7f2f28fa347b3ec` | `$1.80` committed (`~$0.15` accrued at u20; final pending) | Running on `colab-l4-4x-s2-4ba83352fc2f`; live u20; `u0` raw checkpoint (`b704258c...`) and `save-00000009` in R2 |
| Stage 1 own-turn policy λ | `tla_turn_lambda/policy-050@40902` (attempt `6e7fea72bffa`) at `1a3eb1b1ffa6738ef6938245a7f2f28fa347b3ec` | `$1.80` committed (`~$0.15` accrued at u21; final pending) | Running on `colab-l4-4x-s2-4ba83352fc2f`; live u21; `u0` raw checkpoint (`3c65c38f...`) and `save-00000010` in R2 |
| Stage 1 value-050 | `tla_turn_lambda/value-050@40902` at `1a3eb1b1ffa6738ef6938245a7f2f28fa347b3ec` | `$1.80` committed (`$0.00` accrued) | Queued on G4 after HTTP 503 |
| Stage 1 value-070 | `tla_turn_lambda/value-070@40902` at `1a3eb1b1ffa6738ef6938245a7f2f28fa347b3ec` | `$1.80` committed (`$0.00` accrued) | Queued on G4 after HTTP 503 |
| Stage 1 value-085 | `tla_turn_lambda/value-085@40902` at `1a3eb1b1ffa6738ef6938245a7f2f28fa347b3ec` | `$1.80` committed (`$0.00` accrued) | Queued on G4 after HTTP 503 |
| Stage 1 both-050-080 | `tla_turn_lambda/both-050-080@40902` at `1a3eb1b1ffa6738ef6938245a7f2f28fa347b3ec` | `$1.80` committed (`$0.00` accrued) | Queued on G4 after HTTP 503 |
| Control u0 raw policy | `r2://manabot/jobs/tla_turn_lambda/control@40902/out/policies/00000000-raw.safetensors` | — | SHA-256 `c6c258ce9ca6b6deeb8483be7952ddcfcb1080af4937bd03d13bd77e13cc16cf` (`106,746,722` bytes) |
| Control u50 raw policy | `r2://manabot/jobs/tla_turn_lambda/control@40902/out/policies/00000050-raw.safetensors` | — | SHA-256 `852b74936e6f81b1def207cb55d7be262f72038f90ad54a2f4be9ca010426605` (`106,746,770` bytes; `2,442,049` transitions, `15,185.31` s) |
| Candidate u0 raw policies | `decision-085@40902` / `policy-050@40902` `out/policies/00000000-raw.safetensors` | — | SHA-256 `b704258cce7dba21d306b46b57234f5a2859f68c3b419692fa9601178a341069` and `3c65c38f2afed6c6edaed3bc2c38ed5dc1fdd3899a203157558e593900c2c52d` (`106,746,722` bytes each) |
| Software PR branch (`jack/mtg-572-own-turn-clock`) | `11f1354b75d38993c83144eb4a6397ab4cc0bca7` | `$0.00` | [PR #706](https://github.com/loopflowstudio/manabot/pull/706), [CI `46933725081`](https://github.com/loopflowstudio/manabot/actions/runs/46933725081) |
| Experiment design commit | `80c0c4f032b8785752351925f9fa6dce07eb4fa3` | `$0.00` | Added `experiments/tla_turn_lambda.py` and initial report |
| Pre-launch quote commit | `ace24b6665b176dd3736c9205cb8a52562af78a3` | `$0.00` | Recorded `$2.80` Colab L4 quote and PR #706 block |
| Frozen teacher checkpoint | `r2://manabot/jobs/tla_trophies_colab_500k_v2/w160l8@40902/out/policies/00002000-raw.safetensors` | — | SHA-256 `26ff27b76cffd9a1076d5224b81886560262ee48a575c9cde5b9026520951f37` (`27,688,498` bytes) |
| Frozen MTG-566 calibration probe | `1a9d996c4eec333ce17bed6cb7974303554e804c` | — | `experiments/value_calibration.py` |
| Active Colab L4 rentals | `colab-l4-4x-s2-6cbfb10af1ab`, `colab-l4-4x-s2-4ba83352fc2f` | — | L4, 2 slots each; rented until `2026-12-03 14:45 UTC` (`~15.83 CU` / `~$1.58`, worker deadline `02:07 UTC`) and `2026-12-03 11:55 UTC` (`~1.69 CU` / `~$0.17`) |
| G4 acquisition | `colab-g4-s4-1ddc592febf9` | — | Etude recorded a provider refusal at 23:33:31 UTC on December 2. No machine was acquired. |
| Evaluation pool | `mini-r2` (owned) | `$0.00` | Policy-only 32-deal evaluation (`DEALS=32`) |

### Launch and continuation commands

The original declarations specified 12 hours and USD 1.80 per screen job, and 22 hours and USD 4.00 per confirmation job. The seven admitted screen runs used the original caps. Subsequent declarations keep the time bounds and one attempt, omit individual dollar caps and use the stored USD 25 experiment limit.

The Stage 1 quote pins the training source to `f60846d81`, which removes individual job caps from the candidates' launch revision. A single-job quote can request a fresh rental even when two jobs quoted together fit the existing L4. The training launch uses the Etude experiment limit set with `--max-usd`. Submit the evaluation command when a promotion checkpoint is available.

```sh
uv run etude limit set tla_turn_lambda --max-usd 25
doppler run -p manabot -c prd -- uv run --extra artifacts etude launch experiments/tla_turn_lambda.py --revision f60846d81159c30fc64cc9e2c283c52757651e60 --stage screen --job policy-070 --seed 40902 --updates 100 --checkpoint-every 50 --rent colab-l4-4x-s2 --source r2://manabot/jobs --quote
doppler run -p manabot -c prd -- uv run --extra artifacts etude launch experiments/tla_turn_lambda.py --stage evaluate --pool mini-r2 --source r2://manabot/jobs
```

Stage 2 unchanged continuation and value-clock branch examples (substitute the Stage 1 winner and value λ):

```sh
uv run etude continue --run tla_turn_lambda/policy-050@40902 --until updates=300
uv run etude continue --run tla_turn_lambda/policy-050@40902 --until updates=300 --config '{"value_lambda_clock":"own-turn","value_lambda":0.7}'
```

Stage 3 fresh-seed confirmation quote/launch (run `--job control` and `--job finalist` separately; add `--winner-advantage-quantile 0.5` if the filtered branch wins):

```sh
doppler run -p manabot -c prd -- uv run --extra artifacts etude launch experiments/tla_turn_lambda.py --stage confirm --job finalist --winner-policy-clock own-turn --winner-policy-lambda 0.5 --winner-value-clock own-turn --winner-value-lambda 0.7 --updates 400 --checkpoint-every 50 --rent colab-l4-4x-s2 --source r2://manabot/jobs --quote
```

Frozen MTG-566 value-calibration probe on `mini-r2` (fixed-lambda filtering simulations inside the probe are separate from actual training `selection_groups` retention counts):

```sh
git fetch origin 1a9d996c4eec333ce17bed6cb7974303554e804c
git show 1a9d996c4:experiments/value_calibration.py > /tmp/tla_value_calibration.py
PYTHONPATH=. uv run --extra mlx python /tmp/tla_value_calibration.py run --checkpoint "$checkpoint" --out-dir "$output" --held-out-deals 16 --roots-early 0 --roots-mid 0 --rollouts 0 --seed 202601
```
