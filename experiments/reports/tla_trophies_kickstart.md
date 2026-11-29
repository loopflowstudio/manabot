# Exploratory TLA trophy kickstarting trial: decaying forward-KL teacher loss

This exploratory run tests whether kickstarting fresh self-play policies (`w64` and `w160l8`) with a linearly decaying forward-KL loss toward a frozen trained `w64` teacher (`tla_trophies_floor/tau-x2@40902` update 800, 0.824 vs heuristic) accelerates learning and hands off cleanly to pure self-play on the complete 7,859-pool TLA trophy split. No committed prediction or threshold is declared; observations are directional and will not be cited as findings without a dedicated replicated study.

**Status, 2026-11-29: final.** All six training runs reached update 400 and all 3,808 evaluation matches across all 14 tournaments completed with zero failed matches (`evals-df74eeefb3de` 3,648/3,648 + `evals-ab103ba1594a` 160/160 on owned `mini-r2`). Total launcher-estimated spend is USD13.16 (under the USD25 cap); all rented machines have ended.

## Answer

Decaying forward-KL kickstarting (`fade_updates=200`, exact zero on updates 201–400) strongly accelerates both same-architecture (`w64`) and 17× larger cross-architecture (`w160l8`) self-play, hands off cleanly to pure self-play after update 200 with zero non-finite updates, and allows every kickstarted arm to match or surpass the frozen `w64` update-800 teacher in half the updates (update 400):

- **Same-architecture `w64` (2 seeds each):** Both `w64-ks-0.2-f200` (`0.7773` vs heuristic at u400) and `w64-ks-0.5-f200` (`0.7852` at u400) outperform stored `tla_trophies_floor/tau-x2` (`0.73` at u400) across every matched head-to-head checkpoint (`0.6484 → 0.5586` for `0.2`, `0.6484 → 0.5449` for `0.5`, 512 plays per point). At update 400, both match or beat the frozen update-800 `w64` teacher (`0.5078` for `0.2`, `0.5234` for `0.5`, 256 plays each).
- **Cross-architecture `w160l8` from `w64` teacher (1 seed, `40902`):** `w160l8-ks-0.2-f200` reaches `0.8438` vs heuristic at u400 (vs `0.7109` for fresh `w160l8-fresh`), beats `w160l8-fresh` at every matched update (`0.5938 / 0.5938 / 0.5625 / 0.6094` at u100–u400, 128 plays each), and beats the frozen update-800 `w64` teacher **`0.5547`** at u400 (128 plays) while keeping combat open (`73.8%` attackers declared, `63.7%` blockers declared).
- **Recommended default for follow-up kickstarting:** `policy_weight=0.2` with linear fade over half the target horizon (`fade_updates=200` for 400-update runs). Compared to `0.5`, `0.2` achieved slightly stronger u400 head-to-head vs `tau-x2` (`0.5586` vs `0.5449`), stronger post-fade self-improvement (`0.5625` vs `0.5391` against its own u200 checkpoint), and healthier final policy entropy (`0.358 / 0.350` vs `0.131 / 0.058`) without over-sharpening combat declarations.

## Summary at update 400

| Arm | Size | Seeds | vs heuristic (u400) | vs baseline (u400) | vs u800 teacher (u400) | vs self u200 (u400) | Attack / Block (u400) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `w64-ks-0.2-f200` | `w64` | 2 | `0.7773` (256) | `0.5586` vs `tau-x2` (512) | `0.5078` (256) | `0.5625` (256) | `83.6% / 60.8%` |
| `w64-ks-0.5-f200` | `w64` | 2 | `0.7852` (256) | `0.5449` vs `tau-x2` (512) | `0.5234` (256) | `0.5391` (256) | `86.0% / 60.1%` |
| `w160l8-fresh` | `w160l8` | 1 | `0.7109` (128) | — | — | `0.5391` (128) | `81.1% / 62.4%` |
| `w160l8-ks-0.2-f200` | `w160l8` | 1 | `0.8438` (128) | `0.6094` vs `w160l8-fresh` (128) | `0.5547` (128) | `0.5078` (128) | `73.8% / 63.7%` |

Scores are checkpoint share of points over the 32 held-out TLA trophy deals with seats and decks crossed (128 games per seed per checkpoint; parenthetical numbers give total plays). For reference, stored `tla_trophies_floor/tau-x2` scored `0.73` vs heuristic at update 400 (`0.782` at update 1,000), and the frozen teacher `tau-x2@40902` u800 scored `0.824` vs heuristic.

## Checkpoint curves

### Score against the heuristic (u0–u400)

| Arm | u0 | u50 | u100 | u150 | u200 | u250 | u300 | u350 | u400 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `w64-ks-0.2-f200` (2 seeds) | `0.0703` | `0.6133` | `0.7168` | `0.6797` | `0.7109` | `0.7422` | `0.7344` | `0.7422` | `0.7773` |
| `w64-ks-0.5-f200` (2 seeds) | `0.0703` | `0.6680` | `0.6914` | `0.7461` | `0.7383` | `0.7344` | `0.7656` | `0.7656` | `0.7852` |
| `w160l8-fresh` (seed 40902) | `0.0703` | `0.5547` | `0.6328` | `0.6797` | `0.6953` | `0.7109` | `0.7266` | `0.7734` | `0.7109` |
| `w160l8-ks-0.2-f200` (seed 40902) | `0.0703` | `0.6875` | `0.7422` | `0.7500` | `0.7500` | `0.7500` | `0.8203` | `0.7656` | `0.8438` |

Per-seed held-out scores at u50 / u100 / u200 / u300 / u400 (128 plays per point):
- `w64-ks-0.2-f200@40901`: `0.6172 / 0.7305 / 0.7109 / 0.7031 / 0.8047`
- `w64-ks-0.2-f200@40902`: `0.6094 / 0.7031 / 0.7109 / 0.7656 / 0.7500`
- `w64-ks-0.5-f200@40901`: `0.6562 / 0.6953 / 0.7422 / 0.7422 / 0.7656`
- `w64-ks-0.5-f200@40902`: `0.6797 / 0.6875 / 0.7344 / 0.7891 / 0.8047`

### Head-to-head at matched updates (u100–u400)

| Matchup | Plays / point | u100 | u200 | u300 | u400 |
| --- | ---: | ---: | ---: | ---: | ---: |
| `w64-ks-0.2-f200` vs stored `tau-x2` | 512 | `0.6484` | `0.6191` | `0.5879` | `0.5586` |
| `w64-ks-0.5-f200` vs stored `tau-x2` | 512 | `0.6484` | `0.6484` | `0.6094` | `0.5449` |
| `w160l8-ks-0.2-f200` vs `w160l8-fresh` | 128 | `0.5938` | `0.5938` | `0.5625` | `0.6094` |

### Against itself at half its updates (u100–u400)

| Arm | Plays / point | u100 vs u50 | u200 vs u100 | u300 vs u150 | u400 vs u200 |
| --- | ---: | ---: | ---: | ---: | ---: |
| `w64-ks-0.2-f200` | 256 | `0.5703` | `0.5625` | `0.5508` | `0.5625` |
| `w64-ks-0.5-f200` | 256 | `0.5430` | `0.4961` | `0.5234` | `0.5391` |
| `w160l8-fresh` | 128 | `0.6016` | `0.6797` | `0.6094` | `0.5391` |
| `w160l8-ks-0.2-f200` | 128 | `0.4961` | `0.5156` | `0.5312` | `0.5078` |

### Endpoint (u400) vs frozen `w64` u800 teacher (`tau-x2@40902` u800)

- `w64-ks-0.2-f200`: `0.5078` pooled (`@40901`: `0.5078`, `@40902`: `0.5078`; 256 plays)
- `w64-ks-0.5-f200`: `0.5234` pooled (`@40901`: `0.5156`, `@40902`: `0.5312`; 256 plays)
- `w160l8-ks-0.2-f200@40902`: `0.5547` (128 plays)

## Numerical health, fade handoff, and play behaviour

- **Fade schedule & teacher bypass:** Every kickstarted run logged exactly 200 `teacher_policy_kl` points (`u=1..200`), decaying linearly from `w[1]=0.2/0.5` to `w[200]=0.001/0.0025` and hitting exact `w[201]=0.0`, after which teacher forwards stopped completely and pure self-play ran through u400. Forward KL dropped rapidly during early training (`0.40–0.66` nats at u1 → `0.06–0.23` nats by u50 → `0.07–0.28` nats at u200).
- **Numerical health:** Zero non-finite losses across all 2,400 total updates (`6 × 400`). Final policy entropy at u400: `0.358 / 0.350` (`w64-ks-0.2-f200`), `0.131 / 0.058` (`w64-ks-0.5-f200`), `0.374` (`w160l8-fresh`), `0.398` (`w160l8-ks-0.2-f200`).
- **Held-out play behaviour at u400:** Land play (`98.1–99.9%`), spell casting (`91.5–97.8%`), and average game length (`18.33–18.55` turns) stay healthy across all arms. `w160l8-ks-0.2-f200` stayed the most selective on combat (`73.8%` attackers / `63.7%` blockers vs `w160l8-fresh` `81.1% / 62.4%`), whereas `w64-ks-0.5-f200` sharpened more (`86.0% / 60.1%`, matching its lower u400 entropy).
- **Failed games retained in R2:** Every run kept 4 action-cutoff failure records under `out/failures/` (recovered by `GameErrorPolicy`). In addition, `w160l8-ks-0.2-f200@40902` hit a terminal-step `_managym.ObservationCapacity: observation capacity exceeded: damage relations 65 > 64` at update 321 (retained at `r2://manabot/jobs/tla_trophies_kickstart/w160l8-ks-0.2-f200@40902/out/failures/f9f2f60844924f978a2f9c40a7459ee7.jsonl` and `42dbaa3de72640829e97626f9b59e4ae.jsonl`) because `managym/src/agent/vector_env.rs:878` skipped `recover_capacity` when `out.terminated || out.truncated`. Filed as bug Task `3a40bc` and fixed in `cad7ffa3ee7b` before resuming to u400.

## Design choices & assumptions

- **Distillation loss:** Forward KL `policy_weight * scale * KL(π_teacher ‖ π_student)` over legal offers on actor-selected rows (Schmitt et al., 2018), matching the mode-covering gradient `π_student - π_teacher` and cleanly zero-baselined in nats. Optional value-head distillation (`value_weight`, default `0.0`) is supported in `Kickstart` (scalar MSE or categorical WDL cross-entropy) and left off in this initial policy-only sweep.
- **Fade schedule:** `Kickstart` decays monotonically from 1.0 at update 1 to exact `0.0` once `fade_updates` (or `fade_transitions`) elapse, supporting `"linear"` (default) and `"cosine"`. Once faded to exact zero, teacher admission and forward passes stop completely and the teacher is released from device memory. `tau`, `reference_forward_kl`, and learning-rate schedules stay untouched.
- **Teacher forward placement:** Teacher forwards run under `no_grad` inside learner minibatches on the ~25% advantage-selected rows (with `teacher_admitted = AdmittedRollout(teacher, batch)` so student and teacher architectures/readings/tables are fully independent). Because `DampedPolicyLearning` runs 1 epoch over ~25% retained rows, this does ~4× less teacher inference than collection-time evaluation and needs zero extra rollout storage.
- **Behavior policy:** Pure on-policy student self-play (`behavior="current-self"`), avoiding off-policy importance-sampling bias and giving DAgger-like teacher supervision on the student's visited states.

## Runs and cost

Launcher-reported estimates total **USD13.16** across all six training runs (under the `--max-usd 25` cap); all 3,808 evaluation matches ran on owned `mini-r2` at **USD0.00**. All three RunPod A40 machines ended on completion, `mtg446-a40-48g-s2` was set to `max 0`, and no rented machines remain for this experiment.

| Etude run ID | Commit | Machine(s) | Outcome | Launcher cost |
| --- | --- | --- | --- | ---: |
| `tla_trophies_kickstart/w64-ks-0.2-f200@40901` | `bb403b819627` | `mtg446-a40-48g-s2-158b2582c037` (A40, 2-slot) | succeeded (u400, 1 attempt) | `~$1.90` |
| `tla_trophies_kickstart/w64-ks-0.2-f200@40902` | `bb403b819627` | `mtg446-a40-48g-s2-158b2582c037` (A40, 2-slot) | succeeded (u400, 1 attempt) | `~$1.90` |
| `tla_trophies_kickstart/w64-ks-0.5-f200@40901` | `bb403b819627` | `mtg446-a40-48g-s2-c1a6cb441892` (A40, 2-slot) | succeeded (u400, 1 attempt) | `~$2.08` |
| `tla_trophies_kickstart/w64-ks-0.5-f200@40902` | `bb403b819627` | `mtg446-a40-48g-s2-c1a6cb441892` (A40, 2-slot) | succeeded (u400, 1 attempt) | `~$2.08` |
| `tla_trophies_kickstart/w160l8-fresh@40902` | `bb403b819627` | `mtg446-a40-48g-s2-ec23e9a44ef6` (A40, 2-slot) | succeeded (u400, 1 attempt) | `~$2.46` |
| `tla_trophies_kickstart/w160l8-ks-0.2-f200@40902` | `bb403b819627` → `cad7ffa3ee7b` | `mtg446-a40-48g-s2-ec23e9a44ef6` → `mtg498-colab-l4-s2` (L4) | succeeded (u400, 3 attempts) | `~$2.74` |
| `tla_trophies_kickstart/evals-df74eeefb3de` | `bb403b819627` | `mini-r2` (owned) | succeeded (3,648/3,648 matches) | `$0.00` |
| `tla_trophies_kickstart/evals-ab103ba1594a` | `cad7ffa3ee7b` | `mini-r2` (owned) | succeeded (160/160 matches) | `$0.00` |

## Limits

- **Exploratory sample size:** `w64` arms have 2 training seeds each (256 plays/point vs heuristic, 512 vs `tau-x2`); `w160l8` arms have 1 training seed (`40902`, 128 plays/point). Single-seed u400 gaps (`±0.04` binomial SE on 128 plays) are directional, not replicated findings.
- **Horizon & teacher ceiling:** Runs stopped at 400 updates (200 pure self-play updates after fade-out) using a `w64` u800 teacher. Whether kickstarting preserves its advantage past u1,000+ or when distilling from a stronger `w160l8` u800/u2,000 teacher into larger scaling architectures remains to be tested in follow-up runs.
- **Policy-only distillation:** `value_weight=0.0` was used throughout; value-head distillation was unit-tested but not swept in this run.

## Log

- **2026-11-26:** Implemented kickstarting (`Kickstart`, `SelfPlay.teacher`, decaying forward-KL/value loss, Etude resume validation, diagnostics, unit tests) and [`experiments/tla_trophies_kickstart.py`](../tla_trophies_kickstart.py).
- **2026-11-27 05:58 UTC (commit `bb403b819627`):** Verified real-teacher (`tla_trophies_floor/tau-x2@40902` u800, SHA-256 `3456250f4fb6fe9ee8ef4fb0d2700b1196cceb97a44eac394b012a9c91a2e26f`) loading and fade-to-zero locally on CPU for `w64` and `w160l8`. Sized A40 placement limits in `bb403b819627` and launched all six runs under `--max-usd 25` on three 2-slot RunPod NVIDIA A40s (`mtg446-a40-48g-s2`, $0.59/hr; initial 16-vCPU `mtg446-a40-s2` had no capacity).
- **2026-11-27 13:49–14:26 UTC:** All four `w64` runs and `w160l8-fresh@40902` succeeded at u400 on attempt 1 and all three RunPod A40 machines ended; disabled `mtg446-a40-48g-s2` (`max 0`). `w160l8-ks-0.2-f200@40902` failed at u321 with terminal-step `_managym.ObservationCapacity` (`damage relations 65 > 64`), filed as Task `3a40bc`, and reproduced identically on Colab L4 attempt 2. Launched `evals-df74eeefb3de` (3,648 matches) on `mini-r2`.
- **2026-11-27 18:31–20:58 UTC (commit `cad7ffa3ee7b`):** Fixed terminal/truncated-step `ObservationCapacity` recovery in `managym/src/agent/vector_env.rs` (+ unit test, 27/27 `agent::vector_env::tests` passing). After `evals-df74eeefb3de` succeeded (3,648/3,648 matches, `$0.00`), queued `w160l8-ks-0.2-f200@40902` resume at `cad7ffa3ee7b` on `mtg498-colab-l4-s2` (Google Colab L4) under `--max-usd 25`.
- **2026-11-29 16:04–16:44 UTC:** `w160l8-ks-0.2-f200@40902` completed cleanly at u400 on Colab L4 (`~$2.74` cumulative). Ran final 160 evaluation matches (`evals-ab103ba1594a`, 160/160 succeeded, `$0.00`) on `mini-r2`, confirmed 100% coverage (`nothing to play` on all 14 tournaments) and zero remaining rentals, and recorded final results here.
