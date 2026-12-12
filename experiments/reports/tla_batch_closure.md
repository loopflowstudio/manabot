# Does exact-quota self-play learn more in the same training time on Scene?

**Answer: yes.** Closing each update at exactly 64 decisions per stream
(`batch_closure="exact-quota"`) instead of finishing every game
(`complete-games`) made a stronger Scene policy in the same five active hours
on both training seeds. It won **56.7%** of head-to-head games against the
complete-games policy (95% deal interval 54.6–58.9%; 58.4% and 55.0% per seed)
and scored **+5.3 points** higher against the `native-v4` heuristic (+2.6 to
+7.9; +8.3 and +2.3 per seed). It also ran 1.27× as many decisions per second
and used ~2 GiB less VRAM. Scene `tla-v4` now defaults to it.

## Question

Should the standing Scene self-play recipe stop finishing every game before
each update? Complete-games collection waits for the slowest games in a batch
to end, leaving most of the 256 streams idle while a few stragglers play on.
An exact quota stops at a fixed decision count and bootstraps the unfinished
games from the critic. It removes the idle time, but it also makes each
update ~2.5× smaller, which moves the update-indexed learning-rate and `tau`
schedule faster per hour. The question is whether the speed survives as
playing strength, and which of those two effects carries it.

An earlier v11 `w384l8` screen on Colab L4 (appendix) found a large one-seed
win, but the other seed's control never ran. That recipe stays as it was.

## Method

Three arms, two independent training seeds each (40901, 40902), six runs
packed onto shared Colab G4 (RTX PRO 6000) machines:

| Arm | Closure | Decisions per stream per update | Decisions per update | What it isolates |
| --- | --- | ---: | ---: | --- |
| Complete games *(control, what ran before)* | `complete-games` | ≥64, then finish games | ~41,000 | — |
| Exact quota | `exact-quota` | 64 | 16,384 | The change as it would ship |
| Exact quota, matched batch | `exact-quota` | 160 | 40,960 | Idle-time removal alone, at the control's batch size |

Every run trains Scene `W256L12_P6` (RMSNorm + SwiGLU, 19.25M parameters,
EMA 0.99 with warm-up, EMA checkpoints) on the 7,859 closed-decklist TLA
trophy training pools with the standing damped-policy learner and
`IterationSchedule(steps=4000)`, and stops at **5.0 active hours**
(collection plus learning). Only closure and quota differ.

Evaluation is policy-only on held-out TLA trophy deals, with both decks and
both seats crossed in four games per deal. Each arm's 5-hour endpoint plays
160 deals (640 games) against `native-v4` and 160 deals against each other
arm. A second set of endpoints, matched on learner decisions instead of time,
separates "more data per hour" from "better use of each decision".
Thirty-two-deal curves track every checkpoint. Wins score 1, draws ½;
intervals resample whole deals (pairing arms on the same deal) and pool the
two seeds. All 4,992 scheduled deals (19,968 games) finished; none are
missing. Scoring ran on a local M4 Max in MLX bf16 at no cost.

The strongest confound is that the shipped change couples two things: less
idle time, and smaller, more frequent updates that walk the update-indexed
schedule ~3.7× faster per hour. The matched-batch arm and the equal-decision
endpoints are there to pull them apart.

## Results

### Strength at the same training time

Exact quota beat complete games on both seeds, head to head and against the
heuristic. The matched-batch arm also beat complete games, by less, and tied
exact quota head to head.

| 5.0 active hours | Seed 40901 | Seed 40902 | Both seeds (320 deals) |
| --- | ---: | ---: | ---: |
| **Exact quota vs complete games** (head to head) | 58.4% | 55.0% | **56.7%** (54.6–58.9) |
| Matched batch vs complete games (head to head) | 52.8% | 55.6% | 54.2% (52.2–56.3) |
| Exact quota vs matched batch (head to head) | 52.3% | 49.2% | 50.8% (48.5–53.0) |

| Score vs `native-v4`, 5.0 active hours | Seed 40901 | Seed 40902 | Difference from complete games (both seeds) |
| --- | ---: | ---: | ---: |
| Complete games | 63.4% | 67.7% | — |
| **Exact quota** | **71.7%** | **69.9%** | **+5.3 pp** (+2.6 to +7.9) |
| Matched batch | 68.0% | 71.6% | +4.2 pp (+1.8 to +6.6) |

Seed 40902's gap is the smaller one, and it is the seed where placement
favoured the control (see caveats): its complete-games and matched-batch runs
spent 3–4 hours on a lighter-loaded machine, while its exact-quota run stayed
on the busier one and still won.

### Where the gain comes from

At equal learner decisions (~33–35M on seed 40901, ~44–45M on seed 40902),
the two mechanisms separate cleanly:

- **Cutting games mid-stream costs nothing per decision.** The matched-batch
  arm tied complete games head to head (**49.2%**, 47.1–51.3) and against the
  heuristic (+1.5 pp, −1.1 to +4.1), even though ~55% of its seat
  trajectories ended in a bootstrap. Its time-matched win is therefore the
  throughput gain: 1.29× decisions per second from removing 94–119M idle
  stream-steps per run.
- **Smaller, more frequent updates help per decision.** Exact quota at
  64 led complete games by **+4.1 pp** against the heuristic at equal
  decisions (+1.5 to +6.7; 53.6% head to head) and led the matched-batch arm
  by **+2.6 pp** (+0.2 to +5.0; 51.3% head to head, an interval that includes
  even).

So exact quota at 64 wins twice: it collects more decisions per hour, and it
learns slightly more from each one. Part of the second effect is the
schedule: at five hours exact quota had reached update ~2,670 of 4,000, with
the learning rate down to 3.1e-5 and `tau` to 0.0071, while complete games
sat at update ~800 with the learning rate still at 1e-4.

### Speed, memory, and cost

| Seed 40901, all arms on the same machines | Decisions/s | Updates/hour | Decisions in 5 h | Collection share of time | Peak VRAM / RSS |
| --- | ---: | ---: | ---: | ---: | --- |
| Complete games | 1,924 | 142 | 34.7M | 75% | 9.2 / 4.2 GiB |
| **Exact quota** | **2,440** | **536** | **43.9M** | **61%** | **7.3 / 3.5 GiB** |
| Matched batch | 2,489 | 219 | 44.8M | 67% | 6.8 / 3.7 GiB |

Seed 40901 is the clean speed comparison because all three arms shared the
same machines for the whole run. On seed 40902 the two arms that shared the
lighter machine show the same ratio (3,259 vs 2,512 decisions/s, 1.30×).
Fixed-size batches also removed the memory spikes from long-tail games:
peak VRAM fell 1.8–2.6 GiB and peak RSS 0.5–0.7 GiB. Bootstrapping the cut
games cost ~0.02 s per update (<0.4% of active time).

All six runs cost **~$6.92** in Colab G4 rental (of a $25 cap); evaluation
was free.

### How play changed

Against `native-v4`, exact-quota policies made fewer chump attacks (4.3–4.4%
of attacks versus 5.1%) and cast instants on the opponent's turn ~60% more
often (3.9–4.0% of decisions versus 2.4–2.5% for complete games and 2.9–3.0%
for matched batch). Game length, land drops and mana use did not move.

| 160-deal endpoint vs `native-v4` | Attack rate (chump) | Block rate (chump) | Off-turn casts |
| --- | --- | --- | ---: |
| Complete games, seeds 40901 / 40902 | 56% / 61% (5.1%) | 77% / 69% (28% / 24%) | 2.4% / 2.5% |
| Exact quota | 58% / 57% (4.3% / 4.4%) | 70% / 68% (23% / 26%) | 4.0% / 3.9% |
| Matched batch | 58% / 60% (4.8% / 4.2%) | 65% / 70% (27% / 30%) | 3.0% / 2.9% |

### Health, opening shock, and combat saturation

- **Numerics:** zero nonfinite values and zero rejected steps in 9,468
  updates. The pre-step behaviour log-ratio stayed below the 0.2 bound
  (max 0.16 for exact quota, 0.10 matched batch, 0.075 complete games).
  Critic explained variance ended at 0.95 in every arm.
- **Opening shock:** with synchronous starts, exact quota's first update
  finished 0–4 games, so 98–100% of trajectories bootstrapped from an
  untrained critic; seed 40901 skipped that one update (`empty_actor_batch`).
  Value-target spread recovered within ~10 updates and nothing downstream
  shows it. Staggered starts are not needed.
- **Combat saturation follows update count, not closure.** The share of
  probe positions with a declare/decline gap above 9.2 rose with update
  number in every arm as `tau` decayed. In the same update window, exact
  quota was at or below complete games (u401–700: 6–12% attack versus
  18–21%). Because exact quota reaches far more updates per hour, its
  five-hour endpoint read 55–57% attack and 34–39% block saturation, far
  above the `tla-v2` v11 ceilings (9.3% / 4.6%), yet those policies made
  the fewest chump attacks and scored highest. On Scene, saturation needs an
  update-matched control to mean anything.

| Probe saturation, attack · block (seeds 40901 / 40902) | Complete games | Matched batch | Exact quota |
| --- | --- | --- | --- |
| u1–200 | 0.9 / 0.4% · 0.9 / 0.6% | 0.4 / 4.6% · 0.1 / 2.0% | 0.1 / 0.0% · 1.1 / 0.0% |
| u401–700 | 18.2 / 21.4% · 14.7 / 11.4% | 13.2 / 19.2% · 5.9 / 10.8% | 6.0 / 11.6% · 4.7 / 9.8% |
| u701–900 | 14.3 / 27.5% · 13.7 / 15.3% | 20.2 / 26.5% · 10.8 / 13.0% | 15.9 / 14.6% · 8.8 / 13.9% |
| u901–1100 | — | 30.9 / 36.8% · 13.0 / 21.5% | 31.6 / 26.5% · 15.2 / 13.7% |
| u2001–2700 | — | — | 57.4 / 55.2% · 39.0 / 33.8% |

## What the results support

- **Supported:** exact quota at 64 makes a stronger Scene `W256L12_P6`
  policy than complete games at five active hours, on both seeds, with less
  memory and no numerical or critic cost.
- **Supported:** bootstrapping games cut mid-stream does not hurt learning
  per decision at matched batch size; the time-matched gain of the
  matched-batch arm is throughput.
- **Supported, with a confound:** smaller, more frequent updates add a
  further per-decision gain, but at five hours that gain is entangled with
  exact quota having annealed further down the update-indexed schedule.
- **Not settled:** whether the advantage holds at the `W384L12_P6` default
  width, past the end of the 4,000-update schedule (~7.5 active hours for
  exact quota at this pace), or on sets other than TLA.

## Recommendation

**Promote `batch_closure="exact-quota"` with `transitions=64` into the Scene
`tla-v4` recipe** (`manabot/recipes/tla_trophy.py`); the deprecated v11
`tla-v3` path keeps `complete-games`. Scene runs also keep the standing
combat probe on, since it now scores Scene policies.

The case rests on the two-seed time-matched win, the per-decision parity of
the matched-batch arm (which rules out bootstrap damage), and the memory
saving that lets more runs share a GPU. Keep `transitions=64` rather than
160: the larger quota tied it head to head and trailed it at equal decisions.

What would change this: a loss at `W384L12_P6` or on another set; or, for
runs longer than ~7.5 active hours, exact quota stalling once it reaches the
end of the update-indexed schedule. For long runs, scale `schedule_steps` by
the ~3.7× update-rate ratio or index the schedule by decisions; that is the
next lever this result points to.

## Caveats

- **Two seeds.** Both seeds agree in sign on every primary comparison, but
  the pooled intervals describe deal variance across two trained pairs, not
  training-seed variance. Seed-level effects ranged +2.3 to +8.3 pp.
- **Machine placement on seed 40902.** Its complete-games and matched-batch
  runs spent 3–4 hours on a 2–4-way shared G4 while its exact-quota run stayed
  on 6–8-way shared G4s, giving the control ~1.04× exact quota's decisions.
  This favours the control; seed 40901 shared machines throughout.
- **Schedule coupling.** At five hours exact quota sat at learning rate
  3.1e-5 and the control at 1e-4. Some of the time-matched gain may be
  annealing that the control would also get later.
- **Scope.** Policy-only, TLA trophy pools only, `W256L12_P6` rather than the
  `W384L12_P6` default, one opponent (`native-v4`), five-hour horizon.
- **Training-time game failures** were recovered by the standing
  game-error policy; two machine disk-full events forced resumes from the
  rolling state (appendix). No run lost progress.

## Appendix

### Run ledger

All six training runs launched from `03116a25d2703f94385502463da279b6746e2a52`
under `--experiment tla_batch_closure_scene` (`$25` cap) and resumed after
operational fixes at `02548c6805c7` and `8ceb4dd6b371` (training settings
unchanged). Checkpoints, update rows and evaluation tables live in the Etude
run store (`r2://manabot/jobs/tla_batch_closure_scene/`).

| Run | Etude UID | Final commit | Attempts | Machines | Outcome | Launcher cost |
| --- | --- | --- | ---: | --- | --- | ---: |
| `scene-complete-games@40901` | `815182e983bc4cbb806a4e43a0bbfe02` | `8ceb4dd6b371` | 5 | `colab-g4-s8-d0ce0baad4f6` → `4cea2837dde6` | u711, 5.004 h, 34.67M decisions | ~$0.90 |
| `scene-complete-games@40902` | `dc52bdd5effa40abbe6aaf5e056fa8bc` | `02548c6805c7` | 3 | `d0ce0baad4f6` → `d3f1fda07e0c` → `4cea2837dde6` | u890, 5.008 h, 45.29M | ~$1.45 |
| `scene-exact-quota@40901` | `11f7446a24374da1a432658b0a31173d` | `8ceb4dd6b371` | 5 | `d0ce0baad4f6` → `4cea2837dde6` | u2681, 5.000 h, 43.93M | ~$0.92 |
| `scene-exact-quota@40902` | `044404047de34de096027e6059a033d9` | `8ceb4dd6b371` | 4 | `d0ce0baad4f6` → `4cea2837dde6` | u2659, 5.001 h, 43.57M | ~$0.89 |
| `scene-exact-quota-matched@40901` | `08cdc327e1fb4831aab8e8b183122aad` | `8ceb4dd6b371` | 5 | `d0ce0baad4f6` → `4cea2837dde6` | u1094, 5.000 h, 44.81M | ~$0.90 |
| `scene-exact-quota-matched@40902` | `48fb02f9fb1b4b66a510b59d93b498e3` | `02548c6805c7` | 3 | `d3f1fda07e0c` → `4cea2837dde6` | u1433, 5.002 h, 58.70M | ~$1.62 |
| 53 local evaluation runs (`565f63d5…` to `1cedcd50…`) | — | `90463f51450c` / `8ceb4dd6b371` | 1 | M4 Max, MLX bf16, 1 worker | 4,992 / 4,992 deals | $0.00 |

Experiment total: ~$6.92 committed (`etude limits`, 2026-12-12).

| Arm | Seed | Updates | Decisions/s | Completed games | Idle stream-steps | End LR / `tau` |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| Complete games | 40901 | 711 | 1,924 | 189,020 | 93.8M | 1.00e-4 / 0.0106 |
| Complete games | 40902 | 890 | 2,512 | 234,010 | 118.7M | 1.00e-4 / 0.0099 |
| Exact quota | 40901 | 2,681 | 2,440 | 218,867 | 0 | 3.09e-5 / 0.0071 |
| Exact quota | 40902 | 2,659 | 2,420 | 222,819 | 0 | 3.12e-5 / 0.0071 |
| Matched batch | 40901 | 1,094 | 2,489 | 242,952 | 0 | 8.29e-5 / 0.0093 |
| Matched batch | 40902 | 1,433 | 3,259 | 307,181 | 0 | 6.16e-5 / 0.0086 |

### Endpoints and full tables

Equal-time endpoints are each arm's final checkpoint. Equal-decision pins:
seed 40901 complete games u711 (34.67M), exact quota u2000 (32.77M), matched
batch u800 (32.77M); seed 40902 complete games u890 (45.29M), exact quota
u2659 (43.57M), matched batch u1100 (45.06M).

| Head to head, W/D/L | Seed 40901 | Seed 40902 | Both seeds |
| --- | --- | --- | --- |
| Exact quota vs complete games, equal time | 374/0/266 · 58.44% (55.31–61.56) | 352/0/288 · 55.00% (52.19–57.97) | 726/0/554 · 56.72% (54.61–58.91) |
| Matched batch vs complete games, equal time | 338/0/302 · 52.81% (50.16–55.62) | 356/0/284 · 55.62% (52.66–58.59) | 694/0/586 · 54.22% (52.19–56.25) |
| Exact quota vs matched batch, equal time | 335/0/305 · 52.34% (49.22–55.47) | 315/0/325 · 49.22% (46.09–52.34) | 650/0/630 · 50.78% (48.52–52.97) |
| Matched batch vs complete games, equal decisions | 47.19% | 51.25% | 49.22% (47.11–51.33) |
| Exact quota vs complete games, equal decisions | 52.19% (49.22–55.31) | 55.00% (52.19–57.97) | 53.59% |
| Exact quota vs matched batch, equal decisions | 52.97% | 49.53% | 51.25% (49.22–53.28) |

| vs `native-v4`, 160 deals | Seed 40901 | Seed 40902 |
| --- | --- | --- |
| Complete games, final | u711 · 63.44% (59.84–66.88) | u890 · 67.66% (64.69–70.62) |
| Exact quota, final | u2681 · 71.72% (68.59–74.84) | u2659 · 69.92% (66.56–73.28) |
| Exact quota, equal decisions | u2000 · 69.38% | (= final) |
| Matched batch, final | u1094 · 67.97% (65.00–71.09) | u1433 · 71.56% (68.75–74.53) |
| Matched batch, equal decisions | u800 · 64.84% | u1100 · 69.22% |

One draw occurred across all `native-v4` games and none head to head.

32-deal curves against `native-v4`:

- Complete games 40901: u100 25.0% → u300 51.6% → u500 50.8% → u700 59.4% → u711 57.0%
- Complete games 40902: u100 30.5% → u300 50.8% → u600 65.6% → u890 68.0%
- Exact quota 40901: u250 31.2% → u1000 50.8% → u2000 65.6% → u2681 77.3%
- Exact quota 40902: u250 34.4% → u1000 48.4% → u2000 65.6% → u2659 68.8%
- Matched batch 40901: u100 28.1% → u500 57.8% → u900 72.7% → u1094 68.0%
- Matched batch 40902: u100 31.2% → u500 57.8% → u1000 66.4% → u1433 70.3%

### Evaluation receipts

Every evaluation row records `backend="mlx"`, `device="mlx"`,
`precision="bf16"`, `engine_source_sha256="dfd1270ddd6f03ca3a573a928bd5bcee2e3d4a3f16c81c97279d88a4149fcdb0"`
and `content_digest="85ca88642b2043d8aa6b66d367cb8dd5f27c61937deed22baf175e4141a1e589"`.
Peak evaluation RSS was 2.05–2.86 GiB of 128 GiB.

### Software added for this study

- Scene exact-quota cuts need a bootstrap read for the seat that is not
  acting: `project_for_player` (`managym/src/scene/mod.rs`) through
  `_scene_rows_for_players` to `SceneSpace.read_vector_for_players` and
  `_freeze_cut_bootstraps` for Scene collection.
- `manabot/training/combat_probe.py` scores Scene two-offer declare/decline
  gaps and saturation without v11 board edits; self-play now runs it on
  Scene.

### Dated operational log (question and settings unchanged)

- **2026-12-10 22:44 UTC** — First `colab-g4-s8` launch got Colab HTTP 503
  (no G4 capacity); cancelled at $0.
- **2026-12-11 21:21–21:42 UTC** — Resumed all six runs on two Colab G4s
  (`d0ce0baad4f6`, shared with another experiment; `d3f1fda07e0c`).
- **2026-12-11 23:08–23:28 UTC** — `d0ce0baad4f6` hit its lease deadline.
  Raised training jobs to `max_hours=11.9, max_attempts=6` (`02548c6805c7`)
  and rented `4cea2837dde6` for 11.9 h. Started local curve evaluations.
- **2026-12-12 02:32–03:04 UTC** — `d3f1fda07e0c` hit its deadline and the
  shared `4cea2837dde6` ran out of disk on 120–696 MB game-attempt ledgers,
  which also broke R2 multipart uploads and left one truncated ledger line.
  Fixed checkpoint pinning (`90463f51450c`) and made the ledger reader skip an
  unterminated final line (`8ceb4dd6b371`); filed
  [Game-attempts JSONL bloat](loopflow://manabot/task/5b6f3a); resumed.
- **2026-12-12 05:26–07:24 UTC** — Recovered the last three runs after a
  second transient disk-full; all six finished at 5.00 active hours.
- **2026-12-12 07:25–08:01 UTC** — Final local evaluation pass; 4,992 / 4,992
  deals scored.

### Earlier v11 `w384l8` screen on Colab L4 (2026-12-04 – 05, inconclusive)

The first version of this study tested the same switch on the then-standing
v11 `tla-v3` recipe (`w384l8` bf16, 64 transitions, synchronous resets,
TLA + FDN trophy pools, u800), two seeds on two-slot Colab L4, revision
`089437cc159e`, evaluated on `mini-r2` in Torch/MPS float32.

- **Seed 40902** (the only complete pair): exact quota reached u800 in 26% of
  the control's active time (4.25 vs 16.30 h; 857 vs 583 decisions/s). At
  matched active time (exact quota u800 vs complete games u200) it won
  **60.0%** head to head (57.9–62.1) across 320 TLA + FDN deals and scored
  **+7.89 pp** against `native-v4` (+5.31 to +10.39).
- **Seed 40901's control never trained:** Colab returned HTTP 500 creating
  its session and Etude held the allocation until its 2026-12-06 deadline.
  The seed 40902 equal-update evaluation (`evals-d13e35cc0f99`) was still
  queued when the study moved to Scene.
- **Combat saturation:** `exact-quota@40902` read 21.7% attack / 13.1% block
  at u751–800, above both v11 ceilings, while `exact-quota@40901` read
  1.1% / 3.8% and `complete-games@40902` 14.3% / 5.8%. The Scene runs above
  show the same rise with update count in every arm.
- **Opening shock:** both exact-quota seeds finished 4 games at u1 (98.5%
  bootstrapped); value-target spread recovered by u11–50.
- **Verdict for v11:** inconclusive with one seed; `tla-v3` stays
  `complete-games`. v11 is deprecated for removal in 0.4.0, so the question
  was answered on Scene instead.

| v11 run | Machine | Outcome | Launcher cost |
| --- | --- | --- | ---: |
| `tla_batch_closure/exact-quota@40901` | `colab-l4-4x-s2-04298059f100` | u800, 4.72 h | ~$1.27 |
| `tla_batch_closure/exact-quota@40902` | `colab-l4-4x-s2-b9eb8d249180` | u800, 4.25 h | ~$0.73 |
| `tla_batch_closure/complete-games@40902` | `colab-l4-4x-s2-04298059f100` | u800, 16.30 h | ~$1.26 |
| `tla_batch_closure/complete-games@40901` | `colab-l4-4x-s2-3ae718653764` | never started (Colab HTTP 500) | — |

Raw data, u100/u200/u800 policies, per-game evaluation tables and one
reproduced capacity failure (FDN deal 102, 110 permanents against capacity
96) are under `experiments/data/mtg691/` in the
[data manifest](../data.manifest.json).
