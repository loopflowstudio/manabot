# Exploratory TLA trophy kickstarting trial: decaying forward-KL teacher loss

## Exploratory

**Exploratory.** Across six 400-update training runs (`$13.16` launcher-estimated training spend, under the `$25` cap) and 15,232 policy-only evaluation games (`$0.00` on owned `mini-r2`), adding a linearly decaying forward-KL loss toward a frozen `w64` update-800 teacher (`fade_updates=200`, exact zero on updates 201–400) accelerated both same-architecture (`w64`) and 17× larger cross-architecture (`w160l8`) self-play, handed off cleanly to pure self-play with zero non-finite updates and zero post-fade runtime overhead, and brought every kickstarted model to parity with the update-800 teacher in half the updates.

- **Same-architecture (`w64`, 2 seeds each):** Both weight `0.2` (`+5.9 ± 4.7 pts` at update 400, 95% CI `[+1.1, +10.6]`) and weight `0.5` (`+4.5 ± 5.1 pts`, `[-0.6, +9.6]`) stayed ahead of stored pure self-play (`tau-x2`) across all matched milestones from update 100 (`+14.8 pts`) to update 400. Against the heuristic at update 400 they reached `77.7%` and `78.5%` (vs `72.7%` for stored pure self-play).
- **Cross-architecture (`w160l8` from `w64` teacher, 1 seed):** Kickstarting beat fresh `w160l8` at every matched milestone (`+9.4`, `+9.4`, `+6.3`, and `+10.9 ± 6.0 pts` at update 400) and reached `84.4%` vs the heuristic (`+13.3 ± 7.2 pts` paired over fresh `w160l8`'s `71.1%`) while keeping combat more selective (`73.8%` attackers declared, `2.9%` chump attacks).
- **Compute cost:** Teacher forwards added `7.0–7.5 s/update` (`~8–11%` of update time) during updates 1–200 and dropped to `0.00 s/update` on updates 201–400. Kickstarted `w160l8` matched fresh `w160l8`'s speed on the same A40 immediately after fade-out (`71.1` vs `71.9 s/update`, `~13,400 games/hr`).
- **What changes next:** Carry `policy_weight=0.2` with linear fade over half the target horizon as the default kickstarting setting into a dedicated multi-seed finding study at a longer horizon (1,000+ updates) and with a stronger `w160l8` teacher.

This is an exploratory report. Its numbers are directional and will not be cited as findings without a dedicated replicated study.

## Question

On the complete 7,859-pool TLA trophy self-play stack (`tau_scale=0.1`, policy input v11), does a linearly decaying forward-KL teacher loss (`policy_weight * KL(π_teacher ‖ π_student)` fading to exact zero at update 200) accelerate fresh `w64` and `w160l8` self-play over 400 updates, hand off cleanly to pure self-play without locking combat or stalling improvement, and justify its extra learner-step compute?

Because this is an exploratory trial, no committed prediction or decision threshold was declared before scoring.

## Method

All arms are declared in [`experiments/tla_trophies_kickstart.py`](../tla_trophies_kickstart.py) and share the current TLA trophy baseline recipe (`tla_trophies` with `tau_scale=0.1`): 7,859 training / 873 held-out trophy deck pools, closed decklists, policy input v11, `focus_film=True`, `stream_norm=True`, `streams=256`, `transitions=64`, `rows=512`, `workers=4`, `threads=2`, float32 CUDA, bucketed shapes, live tokens, and raw checkpoints every 50 updates. Every run collected pure on-policy student self-play (`behavior="current-self"`) for 400 updates (`~106,300` complete games, `18.5–20.6M` decisions per run).

The frozen teacher is `tla_trophies_floor/tau-x2@40902` at update 800 (`82.4%` vs the heuristic). Inside learner minibatches, teacher logits are computed under `no_grad` on the `~25%` advantage-selected actor rows via `AdmittedRollout(teacher, batch)`, keeping student and teacher architectures and buffers independent with no extra rollout storage. Teacher weight decays linearly from its initial value at update 1 to exact `0.0` at update 201 (`fade_updates=200`), after which teacher forwards stop and the teacher is released from device memory. Value-head distillation (`value_weight`) is implemented and unit-tested but kept at `0.0` here.

| Condition | Model size | Training seeds | Teacher weight (u1 → u200) | Comparison baseline |
| --- | --- | --- | --- | --- |
| Small model, weight 0.2 | `w64` | 2 (`40901`, `40902`) | `0.2 → 0.0` (linear) | Stored `tau-x2` (`40901`, `40902`) |
| Small model, weight 0.5 | `w64` | 2 (`40901`, `40902`) | `0.5 → 0.0` (linear) | Stored `tau-x2` (`40901`, `40902`) |
| Large model, fresh control | `w160l8` (17× `w64`) | 1 (`40902`) | None | — |
| Large model, kickstarted 0.2 | `w160l8` (17× `w64`) | 1 (`40902`) | `0.2 → 0.0` (linear) | Large model, fresh control (`40902`) |

**Separating skill, deck strength, rules, and search:** Every evaluation match is **policy-only** (raw checkpoints, no search) on the same 32 held-out TLA trophy deals with both seats and both decks crossed (4 games per deal = 128 games per seed per checkpoint), cancelling deck strength and play/draw advantage within each deal. Uncertainty intervals are two-sided 95% t-intervals clustered across the 32 deals (`df = 31`, `t = 2.040`). All 3,808 matches (`15,232` scheduled games) completed in the fixed `tla-trophies` evaluation environment; 15,230 games finished decisively, 1 ended in a draw, and 1 timed out at the 120-second game cap (kept in the denominator as missing below).

## Results

### 1. Does kickstarting accelerate same-architecture (`w64`) self-play?

Yes — both kickstarted weights jumped `+14.8 pts` ahead of matched-update pure self-play by update 100 and held a positive lead through update 400 (`+5.9 ± 4.7 pts` for weight `0.2`, 95% CI `[+1.1, +10.6]`; `+4.5 ± 5.1 pts` for weight `0.5`, `[-0.6, +9.6]`), though the head-to-head margin narrowed steadily across updates 200–400 as pure self-play caught up. At update 400, weights `0.2` and `0.5` were statistically indistinguishable in strength on two seeds: whole-deal paired difference (`0.2 − 0.5`) was `+1.4 ± 2.8 pts` (`[-1.4, +4.2]`) head-to-head against stored pure self-play and `−0.8 ± 4.0 pts` (`[-4.7, +3.2]`) against the heuristic.

| Condition (2 seeds each; 512 games/pt head-to-head, 256 games/pt vs heuristic) | vs pure self-play, u100 | vs pure self-play, u200 | vs pure self-play, u300 | vs pure self-play, u400 | vs heuristic, u400 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Small model, weight 0.2 | `64.8% ± 4.8` | `61.9% ± 5.3` | `58.8% ± 4.9` | **`55.9% ± 4.7`** (`55.9 / 55.9`) | `77.7% ± 5.8` (`80.5 / 75.0`) |
| Small model, weight 0.5 | `64.8% ± 5.1` | `64.8% ± 5.7` | `60.9% ± 5.8` | **`54.5% ± 5.1`** (`53.9 / 55.1`) | `78.5% ± 5.6` (`76.6 / 80.5`) |
| Stored pure self-play (`tau-x2`, reference) | `50.0%` | `50.0%` | `50.0%` | `50.0%` | `72.7%` (`73.4 / 71.9`) |

Parenthetical pairs show independent seeds `40901 / 40902`. Against the heuristic, weight `0.2` climbed `7.0% → 61.3% → 71.7% → 71.1% → 73.4% → 77.7%` across updates `0 / 50 / 100 / 200 / 300 / 400`; weight `0.5` climbed `7.0% → 66.8% → 69.1% → 73.8% → 76.6% → 78.5%`.

### 2. Does a small (`w64`) teacher transfer cleanly to a 17× larger (`w160l8`) student?

Yes — on the single tested seed (`40902`), distilling from the `w64` teacher lifted the `w160l8` student ahead of fresh `w160l8` immediately (`+13.3 ± 7.9 pts` paired vs the heuristic at update 50) and maintained a `+6.3` to `+10.9 pt` head-to-head lead across every milestone through update 400 (`60.9% ± 6.0 pts`, 95% CI `[54.9%, 67.0%]`). Unlike `w64`, the head-to-head gap did not visibly shrink during updates 200–400, though with one training seed and a fresh-baseline dip between updates 350 and 400 (`77.3% → 71.1%` vs the heuristic), the exact update-400 heuristic gap (`+13.3 ± 7.2 pts`) is noisier than the steady head-to-head curve.

| Update (1 seed, 128 games/pt) | Large model, fresh vs heuristic | Large model, kickstarted vs heuristic | Paired delta vs heuristic (32 deals) | Kickstarted vs fresh H2H |
| --- | ---: | ---: | ---: | ---: |
| u0 | `7.0% ± 5.2` | `7.0% ± 5.2` | `0.0 pts` | — |
| u50 | `55.5% ± 6.4` | `68.8% ± 7.2` | `+13.3 ± 7.9 pts` | — |
| u100 | `63.3% ± 7.2` | `74.2% ± 5.8` | `+10.9 ± 8.9 pts` | **`59.4% ± 7.2`** |
| u200 | `69.5% ± 6.8` | `75.0% ± 6.5` | `+5.5 ± 6.8 pts` | **`59.4% ± 6.8`** |
| u300 | `72.7% ± 8.1` | `82.0% ± 6.6` | `+9.4 ± 8.5 pts` | **`56.3% ± 6.5`** |
| **u400** | `71.1% ± 7.6` | **`84.4% ± 6.8`** | **`+13.3 ± 7.2 pts`** | **`60.9% ± 6.0`** |

At intermediate checkpoints not shown above, fresh `w160l8` scored `68.0%` (u150), `71.1%` (u250), and `77.3%` (u350) vs the heuristic; kickstarted `w160l8` scored `75.0%`, `75.0%`, and `76.6%`.

### 3. Do kickstarted students at update 400 reach the frozen update-800 teacher?

All three kickstarted conditions reached statistical parity with the frozen update-800 `w64` teacher (`82.4%` vs the heuristic) in half the updates, scoring `50.8%` to `55.5%` head-to-head. Every 95% confidence interval crosses `50%`, so these runs demonstrate parity in half the updates rather than a statistically separated win over the teacher.

| Condition at update 400 | Seeds (games) | H2H vs frozen u800 teacher | 95% deal-clustered CI | Per-seed scores |
| --- | ---: | ---: | ---: | --- |
| Small model, weight 0.2 | 2 (256) | `50.8% ± 7.3` | `[43.5%, 58.1%]` | `50.8% / 50.8%` |
| Small model, weight 0.5 | 2 (256) | `52.3% ± 7.5` | `[44.9%, 59.8%]` | `51.6% / 53.1%` |
| Large model, kickstarted 0.2 | 1 (128) | `55.5% ± 8.8` | `[46.7%, 64.3%]` | `55.5%` |

### 4. Does fade-out hand off cleanly without locking combat or stalling self-improvement?

Yes — every kickstarted run logged exact linear decay across updates 1–200, hit exact `0.0` at update 201 with zero non-finite losses across all 2,400 updates, and kept improving after teacher supervision turned off. Forward KL dropped quickly early on (`0.40–0.66` nats at u1 → `0.06–0.23` nats by u50 → `0.07–0.28` nats at u200).

Comparing weights `0.2` and `0.5` on `w64` highlights why `0.2` is the cleaner default: weight `0.2` kept steadier self-improvement after fade-out (`56.3% ± 4.0 pts` at u400 vs its own u200 checkpoint, both seeds positive, vs `53.9% ± 5.4 pts` for weight `0.5` after a `49.6%` stall at u200 vs u100) and stayed more open on combat (`24% / 15%` saturated probe attacks vs `32% / 18%` for weight `0.5`, and `83.6%` vs `86.0%` held-out attackers declared). Kickstarted `w160l8` stayed the most selective of all arms (`5.7%` saturated probe attacks, `73.8%` attackers declared, `2.9%` chump attacks, and `4.4%` off-turn casts vs `2.2%` for fresh `w160l8`), though its half-training steps were flat within single-seed noise (`49.6%` to `53.1%`) after its fast jump to `68.8%` by u50.

| Condition (u400 held-out play & u390–400 probes) | u400 vs self u200 | Mean entropy (u390–400) | Probe attack gap (sat.) | Attackers / Blockers declared | Chump attacks | Off-turn casts |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Small model, weight 0.2 (2 seeds) | `56.3% ± 4.0` (256g) | `0.32 / 0.38` nats | `4.58 / 3.60` (`24% / 15%`) | `83.6% / 60.8%` | `4.8%` | `3.9%` |
| Small model, weight 0.5 (2 seeds) | `53.9% ± 5.4` (256g) | `0.24 / 0.44` nats | `5.60 / 4.45` (`32% / 18%`) | `86.0% / 60.1%` | `5.9%` | `3.7%` |
| Large model, fresh control (1 seed) | `53.9% ± 6.5` (128g) | `0.41` nats | `2.48` (`0.9%`) | `81.1% / 62.4%` | `4.6%` | `2.2%` |
| Large model, kickstarted 0.2 (1 seed) | `50.8% ± 6.7` (128g) | `0.39` nats | `1.79` (`5.7%`) | `73.8% / 63.7%` | `2.9%` | `4.4%` |

Land play (`97.0–99.9%`), spell casting (`91.5–97.8%`), and average game length (`18.1–18.7` turns) stayed healthy across every run. On the one half-training checkpoint with a missing game (`w160l8` kickstarted u100 vs u50, 127 decided + 1 timed-out game = 128 scheduled), score on decided games was `49.6% ± 6.4 pts`; counting the missing game as either 0 or 1 bounds the point to `[49.2%, 50.0%]`.

### 5. What does kickstarting cost in training speed and compute?

During updates 1–200, running the `w64` teacher forward inside learner minibatches cost **`7.0–7.5 s/update`** (`~8–11%` of total update time) on a 2-slot RunPod A40, and dropped to **`0.00 s/update`** on updates 201–400. On `w160l8`, kickstarted updates 1–200 were `17.3 s/update` slower overall than fresh `w160l8` (`91.0` vs `73.7 s/update`) — roughly half from teacher forward (`7.5 s/update`) and half from longer early games (`19.58M` vs `18.47M` total decisions over the same `106.4k` games as stronger play extended games). Immediately after fade-out on the same A40 (`u201–320`), kickstarted `w160l8` matched fresh `w160l8` (`71.1` vs `71.9 s/update`, `13,460` vs `13,330 games/hr`), confirming zero lingering runtime overhead.

| Condition (400 updates, ~106.3k games/seed) | Active pace u1–200 (teacher forward) | Post-fade pace u201–400 (teacher forward) | Decisions / s (u1–400) | Train time / seed | Launcher cost / seed |
| --- | --- | --- | ---: | ---: | ---: |
| Small model, weight 0.2 (2-slot A40) | `63.1–63.7 s/upd`, `15.0–15.2k g/hr` (`7.0–7.1 s`) | `50.0–50.8 s/upd`, `18.8–19.1k g/hr` (`0.00 s`) | `841–849` | `6.36–6.37 h` | `~$1.90` |
| Small model, weight 0.5 (2-slot A40) | `64.5–69.6 s/upd`, `13.8–14.8k g/hr` (`7.1–7.5 s`) | `51.7–55.2 s/upd`, `17.3–18.6k g/hr` (`0.00 s`) | `825–841` | `6.49–6.97 h` | `~$2.08` |
| Large model, fresh control (2-slot A40) | `73.7 s/upd`, `13.0k g/hr` (`—`) | `74.1 s/upd`, `12.9k g/hr` (`—`) | `625` | `8.26 h` | `~$2.46` |
| Large model, kickstarted 0.2 (A40 → L4*) | `91.0 s/upd`, `10.5k g/hr` (`7.5 s`) | `71.1 s/upd`, `13.5k g/hr` on A40 u201–320 (`0.00 s`) | `564` | `9.72 h` | `~$2.74` |

\*Kickstarted `w160l8` ran updates 1–321 on the same 2-slot RunPod A40 as fresh `w160l8` and resumed updates 321–400 on Colab L4 after a terminal-step capacity bug fix (`cad7ffa3ee7b`); `u201–400` combined pace was `82.5 s/update` (`11.6k games/hr`). Against amortized total compute, remember that producing the frozen u800 teacher itself cost 800 prior updates — kickstarting pays off whenever an existing checkpoint is already on disk and reused to bootstrap a new architecture or recipe.

## What this supports

- **Implementation & operational readiness:** Decaying forward-KL kickstarting (`Kickstart`, `SelfPlay.teacher`, cross-architecture `AdmittedRollout`, exact-zero post-fade bypass, and Etude resume verification) works end to end across both same-architecture and 17× larger students with zero numerical incidents and `0.00 s/update` post-fade overhead.
- **Directional sample-efficiency win (exploratory):** Kickstarting with a frozen `w64` u800 teacher gave a consistent early and u400 head-to-head advantage over matched-update fresh self-play (`+5.9 pts` on `w64`, `+10.9 pts` on `w160l8`) and brought students to parity with the u800 teacher in 400 updates (~6.4–9.7 hours) at an extra `~11%` learner-side compute cost during the first 200 updates.
- **What these runs cannot settle:** Whether kickstarting preserves its advantage past 1,000+ updates (note the narrowing `w64` margin from `+14.8` at u100 to `+5.9` at u400), whether a kickstarted student reliably *surpasses* its teacher (all u400-vs-teacher intervals span 50%), whether `0.2` beats `0.5` on final strength, or how much multi-seed variance exists on `w160l8`.

## Recommendation

1. **Default kickstarting recipe for follow-up runs:** Use `policy_weight=0.2`, `value_weight=0.0`, `schedule="linear"`, fading over half the training horizon (`fade_updates = updates // 2`). Compared with `0.5`, `0.2` delivered equivalent u400 strength (`+1.4 ± 2.8 pts` H2H) with stronger post-fade self-improvement (`56.3%` vs `53.9%` against self u200) and less combat saturation (`24% / 15%` vs `32% / 18%`).
2. **Next experiment before claiming a finding:** Run a replicated multi-seed study (at least 3 independent seeds per arm) comparing fresh vs kickstarted `w160l8` (and/or a larger successor architecture) out to 1,000+ updates — including a stronger `w160l8` teacher and contemporaneous fresh controls — to test whether cross-architecture kickstarting improves long-horizon wall-clock time-to-strength or final ceiling.
3. **Optional ablation worth one cheap check:** Test a shorter fade (`fade_updates=100` vs `200`) and small value-head distillation (`value_weight=0.1`) once multi-seed `w160l8` runs are underway.

## Caveats

- **Strongest confound — teacher lineage and non-contemporaneous `w64` baseline:** The frozen teacher (`tau-x2@40902` u800) comes from the same `tla_trophies_floor/tau-x2` lineage and training split as the stored `w64` comparison baseline (and shares seed `40902` with one of its two seeds), and stored `tau-x2` was trained at an earlier commit than `bb403b819627`. The `w160l8` comparison did train fresh and kickstarted controls side by side on the same commit and machine, removing the historical-baseline confound there, but with only one training seed.
- **Small seed count & noise floor:** `w64` arms have 2 training seeds (`±4.7–5.8 pt` 95% deal intervals); `w160l8` arms have 1 training seed (`±6.0–8.8 pt` intervals). Single-seed u400 differences are directional only.
- **Mid-run resume across hardware on `w160l8` kickstarted:** `w160l8-ks-0.2-f200@40902` stopped at update 321 due to a terminal-step `_managym.ObservationCapacity` recovery bug (`damage relations 65 > 64`), fixed in `cad7ffa3ee7b` (Task `3a40bc`), and resumed updates 321–400 on Colab L4. That fix only affected terminal-step error recovery, not game rules or the learning update, but updates 321–400 ran on a different GPU than fresh `w160l8`.
- **Amortized teacher cost:** Kickstarting saves wall-clock time only when reusing a checkpoint that already exists; training a teacher from scratch purely to kickstart a same-size student does not save total compute.
- **Evaluation missing games & training recoveries:** One of 15,232 evaluation games timed out (`w160l8-ks-0.2-f200@40902` half-training u100 vs u50, Deal 28, 120s wall cap; retained in the denominator above). During training, every run kept 4 action-cutoff recovery records under `out/failures/` handled cleanly by `GameErrorPolicy`.

---

## Appendix: runs, changes, and admission state

### Arm-to-run mapping and cost ledger

Launcher-reported estimates total **`$13.16`** across all six training runs (under the `--max-usd 25` cap); all 3,808 evaluation matches ran on owned `mini-r2` at **`$0.00`**. All rented RunPod A40 machines ended on completion, `mtg446-a40-48g-s2` was set to `max 0`, and no rented machines remain for this experiment.

| Etude run ID | Commit | Machine(s) | Outcome | Launcher cost |
| --- | --- | --- | --- | ---: |
| `tla_trophies_kickstart/w64-ks-0.2-f200@40901` | `bb403b819627` | `mtg446-a40-48g-s2-158b2582c037` (RunPod A40, 2-slot) | Succeeded (u400, 1/4 attempts) | `~$1.90` |
| `tla_trophies_kickstart/w64-ks-0.2-f200@40902` | `bb403b819627` | `mtg446-a40-48g-s2-158b2582c037` (RunPod A40, 2-slot) | Succeeded (u400, 1/4 attempts) | `~$1.90` |
| `tla_trophies_kickstart/w64-ks-0.5-f200@40901` | `bb403b819627` | `mtg446-a40-48g-s2-c1a6cb441892` (RunPod A40, 2-slot) | Succeeded (u400, 1/4 attempts) | `~$2.08` |
| `tla_trophies_kickstart/w64-ks-0.5-f200@40902` | `bb403b819627` | `mtg446-a40-48g-s2-c1a6cb441892` (RunPod A40, 2-slot) | Succeeded (u400, 1/4 attempts) | `~$2.08` |
| `tla_trophies_kickstart/w160l8-fresh@40902` | `bb403b819627` | `mtg446-a40-48g-s2-ec23e9a44ef6` (RunPod A40, 2-slot) | Succeeded (u400, 1/4 attempts) | `~$2.46` |
| `tla_trophies_kickstart/w160l8-ks-0.2-f200@40902` | `bb403b819627` → `cad7ffa3ee7b` | `mtg446-a40-48g-s2-ec23e9a44ef6` → `mtg498-colab-l4-s2-8354ff427b00` (L4) | Succeeded (u400, 3/4 attempts) | `~$2.74` |
| `tla_trophies_kickstart/evals-df74eeefb3de` | `bb403b819627` (`e483461d7fad` tree) | `mini-r2` (owned) | Succeeded (3,648/3,648 matches) | `$0.00` |
| `tla_trophies_kickstart/evals-ab103ba1594a` | `cad7ffa3ee7b` (`e36dc43d7ef8` tree) | `mini-r2` (owned) | Succeeded (160/160 matches) | `$0.00` |
| **Total** | | | **6/6 train, 3,808/3,808 eval matches** | **`~$13.16`** |

### Provenance, artifacts, and admission receipts

- **Artifact store:** All training runs, 54 raw checkpoints, metric blocks, and 14 evaluation tournaments are stored under `r2://manabot/jobs/tla_trophies_kickstart/`.
- **Frozen teacher checkpoint:** `r2://manabot/jobs/tla_trophies_floor/tau-x2@40902/out/policies/00000800-raw.safetensors` (SHA-256 `3456250f4fb6fe9ee8ef4fb0d2700b1196cceb97a44eac394b012a9c91a2e26f`, `5,671,658` bytes).
- **Evaluation coverage:** `etude.page.Pages.build` verified 100% scheduled match coverage across all 14 tournaments (`played = 3,808`, `failed = 0`, `unplayed = 0`, `absent = 0`; `15,232` game rows: `15,230` win/loss, `1` draw, `1` timeout on match `f64a78b8c39c22e83e41fa00acd9e1b0e9c9b0e0b4784bd56e21414cb25ac3ac`).
- **Retained training failure records (`ObservationCapacity` bug, Task `3a40bc`):** `r2://manabot/jobs/tla_trophies_kickstart/w160l8-ks-0.2-f200@40902/out/failures/f9f2f60844924f978a2f9c40a7459ee7.jsonl` and `42dbaa3de72640829e97626f9b59e4ae.jsonl` (`managym/src/agent/vector_env.rs:878` skipped `recover_capacity` when `out.terminated || out.truncated`; fixed in `cad7ffa3ee7b`).
- **Peak training RSS:** `3.53–3.59 GB` across all six runs (`0` dropped or incomplete counters).

### Dated change log

- **2026-11-26 (`ecc269805`):** Implemented decaying teacher-loss kickstarting (`Kickstart`, `SelfPlay.teacher`, forward-KL/value distillation, Etude resume validation, diagnostics, unit tests) and added [`experiments/tla_trophies_kickstart.py`](../tla_trophies_kickstart.py).
- **2026-11-27 05:58 UTC (`bb403b819627`):** Verified real-teacher loading and fade-to-zero locally on CPU for `w64` and `w160l8`. Sized A40 placement hours and budget overrides and launched all six runs under `--max-usd 25` on three 2-slot RunPod NVIDIA A40s (`mtg446-a40-48g-s2`, `$0.59/hr`; initial 16-vCPU `mtg446-a40-s2` had no capacity).
- **2026-11-27 13:49–14:26 UTC:** All four `w64` runs and `w160l8-fresh@40902` succeeded at u400 on attempt 1; all three RunPod A40 machines ended and `mtg446-a40-48g-s2` was set to `max 0`. `w160l8-ks-0.2-f200@40902` hit terminal-step `_managym.ObservationCapacity` at u321 (filed as Task `3a40bc`, reproduced on Colab L4 attempt 2). Launched `evals-df74eeefb3de` (3,648 matches) on owned `mini-r2`.
- **2026-11-27 18:31–20:58 UTC (`cad7ffa3ee7b`):** Fixed terminal/truncated-step `ObservationCapacity` recovery in `managym/src/agent/vector_env.rs` (+ unit test, 27/27 `agent::vector_env::tests` passing). After `evals-df74eeefb3de` succeeded (3,648/3,648 matches, `$0.00`), queued `w160l8-ks-0.2-f200@40902` resume on `mtg498-colab-l4-s2` (Google Colab L4) under `--max-usd 25`.
- **2026-11-29 16:04–16:44 UTC (`e8a5260d9`):** `w160l8-ks-0.2-f200@40902` completed cleanly at u400 on Colab L4 (`~$2.74` cumulative). Ran final 160 evaluation matches (`evals-ab103ba1594a`, 160/160 succeeded, `$0.00`) on `mini-r2` and verified 100% coverage across all 14 tournaments.
- **2026-11-29:** Verified all 15,232 evaluation games and training profiles from R2, added 32-deal confidence intervals, paired differences, teacher-forward timing overhead, and the missing-game audit (`1/15,232` timeout), and finalized the report.
