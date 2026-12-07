# experiments/

Each experiment pairs `<name>.py` with [`reports/<name>.md`](reports/).
Raw data lives in `data/`.

The [Haiku versus MTG-183 evaluation](reports/haiku-mtg183.md) reports a completed
100-game hosted-model comparison, with full evidence in the experiment cache.

Each experiment people run today is one file: its recipe, built from
[`manabot.recipes.builders`](../manabot/recipes/builders.py), its jobs, and
anything only it needs to run and report. `manabot/` keeps the reusable
instruments. Only a few experiment files are kept, each as the baseline to copy
for the next experiment of its kind; a finished experiment's code is removed
and its report under [`reports/`](reports/) names the last commit with it. The
regime files retired experiments trained stay under `regimes/` as records;
nothing on main reads one as a regime
([saved regimes](../docs/training.md#saved-regimes)). `tla_frontier.py` reads
the deck corpus (`deck_source`) of its record and states every other setting
itself.

## Milestones and digests

Start here if you are catching up on what we have learned since the Elemental era (late October 2026 onward). Each milestone and digest synthesizes a batch of individual experiments via Etude's `tier` and `sources` fields (`uv run etude reports --tier milestone` / `--tier digest`).

| Tier | Report | Synthesizes |
| --- | --- | --- |
| Milestone | [From Elemental to Full-Set TLA](reports/milestone_elemental_to_tla.md) | Elemental baseline, TLA training recipe, throughput/infra, and belief modeling |
| Milestone | [Scene Architecture & Imperfect-Information Search](reports/milestone_scene_and_search.md) | Scene architecture, imperfect-information search, and belief modeling |
| Digest | [Scene Architecture & Program Encoder Digest](reports/digest_scene_architecture.md) | `tla_scene_scale`, `tla_scene_encoder_2x2`, `tla_scene_throughput`, `tla_scene_parity`, `tla_scene_object_stats`, `scene_mode_binding` |
| Digest | [Imperfect-Information Search Digest](reports/digest_search.md) | `search_beta_and_heuristic`, `search_ladder`, `search_world_sampling`, `search_tree_architecture`, `search_filtering`, `search_sweep`, `jace_vs_manabot_search`, `eval_precision_profile` |
| Digest | [TLA Trophy Training Recipe & Curriculum Digest](reports/digest_tla_training_recipe.md) | `tla_trophies`, `tla_trophies_floor`, `tla_trophies_colab`, `tla_trophies_kickstart`, `tla_learning_utilization`, `tla_frontier_snapshots`, `tla_aligned_bf16`, `fdn_vs_fdn_tla`, `tla_fdn_epoch_bracket`, `tla_turn_lambda`, `credit_assignment_forks`, `state_reinjection`, `fra_vow_curriculum` |
| Digest | [Closed-Decklist Deck & Hand Belief Digest](reports/digest_belief_modeling.md) | `deck_belief`, `hand_belief`, `cross_set_deck_belief` |
| Digest | [Training, Evaluation & GPU Packing Throughput Digest](reports/digest_throughput_and_infra.md) | `gpu_packing_bench`, `collection_overlap`, `eval_throughput`, `eval_precision_profile`, `tla_compile`, `tla_teacher_actor_rows`, `etude_execution`, `mini_baseline_backends`, `native_heuristic_v4` |

## Experiment ledger

Check [`ledger.tsv`](ledger.tsv) before designing a trial. Record what future
experiments can learn in the report and update one ledger row per tested lever.
Move the standing recipe forward by integrating verified wins into the applicable
default. The [ledger guide](../docs/experiments.md#experiment-ledger) explains
the verdicts and how to look up earlier results. The [TLA recipe promotion
history](../manabot/recipes/tla_trophy.md) records which settings each version adopted.

## Etude experiment files

```sh
uv run etude report experiments/ --source r2://manabot/jobs --open   # every experiment, with an index
uv run etude launch experiments/elemental.py --revision COMMIT --updates 3200 \
    --hours 11.9 --usd-per-run 9 --rent l40s                          # prefer packed L40S or RTX PRO 6000 (G4) over L4
uv run etude train experiments/belief.py --job policy                 # train one declared job here
uv run etude eval experiments/elemental.py --source r2://manabot/jobs # play what is new, here
```

A file defining `training_jobs()`, `eval_jobs(state)` or `report()` is an Etude
experiment, named for its stem. Its functions are explicit: `train(config)` is
what a run does (its own, or a maintained recipe's imported from
`manabot.recipes`); `training_jobs()` returns every `etude.jobs.TrainingJob`
that should have been run by now, each with a required `name`;
`eval_jobs(state)` returns the `etude.jobs.EvalJob`s whose matches the stored
checkpoints should play; `report()` draws them. A run's address is always
`EXPERIMENT/JOB@SEED`, such as `elemental/elemental@18101`. `etude launch FILE`
and `etude queue FILE` read both declarations and get machines only for what
has not been run, so typing the command again launches what is new.

| file | a baseline for | `training_jobs()` | `eval_jobs(state)` | `report()` |
| --- | --- | --- | --- | --- |
| [elemental](elemental.py) | the current recipe, with a checkpoint ladder | `elemental`: fresh seeds of the ten-deck recipe | 10×10 heuristic grid and checkpoint pairs, played by [`elemental_play`](elemental_play.py) | grid score, deck matrix and rankings, crosstable of pairs |
| [seat_comparison](seat_comparison.py) | comparing method arms | `seat-comparison-one` and `seat-comparison-both`, four seeds each | — | score by update, one-seat dotted |
| [tla_trial_template](tla_trial_template.py) | TLA trophy trials against frozen controls ([standing recipe](../docs/experiments.md#the-standing-tla-recipe), [recipe promotion history](../manabot/recipes/tla_trophy.md)) | standing recipe with an `epochs=2` override on the `MEDIUM` preset | `COMPARISON = "tla-v2"` selects the retained controls and anchor | heuristic, equal-update, equal-time, and anchor curves |
| [tla_trophies](tla_trophies.py) | monitoring combat decisions on the full TLA trophy population | packed w64 seeds on 7,859 training pools | fixed four-leg deals from 873 held-out pools against the capped heuristic | strength, play behaviour and combat probes |
| [four_set_curriculum](four_set_curriculum.py) | continuous expansion across FDN, VOW, FRA and TLA | joint, uniform expansion and 75%-newest expansion, two seeds each | all four held-out formats against native-v4, with same-seed cross-arm and same-arm cross-seed endpoint matches | per-format held-out curves and training metrics |
| [tla_nested_curriculum](tla_nested_curriculum.py) | restricting early deck diversity on TLA | flat human builds, nested card pools and a guild ramp, two seeds each | unchanged held-out human builds at u100, u200, u300, u400 and u600, plus endpoint head-to-heads | held-out curves, training metrics and projection audit |
| [tla_frontier](tla_frontier.py) | comparing model sizes on a deck corpus | one wall-bounded job per size, named for the regime record whose settings it restates | each size against its earlier self, the heuristic and the other size | progress curves and head to head |
| [tla_scene_encoder_2x2](tla_scene_encoder_2x2.py) | Scene program encoder and card frames | matched GRU and Transformer runs, frames off and on, two seeds | TLA and FDN paired deals | training curves in Etude, [complete-deal strength tables](reports/tla_scene_encoder_2x2.md#endpoint-readout) |
| [batched_baseline](batched_baseline.py) | one GPU recipe ([size and batching study](reports/longer-learning-017.md)) | `batched_baseline` | — | self-play performance and learning curves |
| [belief](belief.py) | a job that starts from another run | `policy`, then `sampler` from its final checkpoint once state shows it finished ([guide](../docs/training.md#a-recipe-that-starts-from-another-run)) | — | self-play curves and sampler metrics |
| [deck_belief](deck_belief.py) | closed-decklist deck-completion arms on TLA trophy pools | `uniform`, `trajectory`, `mix` (scratch encoder) and `uniform-frozen` (frozen w64 encoder), three seeds each on local CPU | [report](reports/deck_belief.md) | — |
| [cross_set_deck_belief](cross_set_deck_belief.py) | zero-shot cross-set format × archetype deck belief across FDN, VOW, FRA, and TLA | `e0-tla-s0`–`s3` (primary fold) and `e0-{fdn,vow,fra}-s0`–`s1` (rotation), one target and optimizer seed per job | [report](reports/cross_set_deck_belief.md) | held-out IWAE, paired score tables, and archetype readout diagnostics |
| [search_ladder](search_ladder.py) | matched-wall-time search evaluation and compute-scaling curves ([guide](../docs/evaluation.md#search-evaluation)) | — | calibrated open-deck TLA trophy deals against raw and native-v4 across pinned deployments | [leaderboard](reports/search_program.md) |
| [search_exit](search_exit.py) | Search Expert Iteration (ExIt) vs continued pure RL at equal compute ([loop guide](../docs/training-loop.md#search-expert-iteration-exit)) | `pure-rl`, `exit-pure`, and `exit-hybrid` from warm `champion-u4000` u1600, two seeds each | 64-deal closed-deck TLA H2H, vs warm start and `native-v4`, Value Lens, and `search_benchmark` `SCREEN` | equal-compute learning curves, paired H2H and behavioral breakdown |

[`llm_claude`](llm_claude.py) and [`llm_qwen`](llm_qwen.py) are eval-only files,
a language model against a frozen checkpoint over the Elemental decks; they are
not runnable yet (Etude EXP-70), and each file's docstring says what is missing.

[`elemental_grid`](elemental_grid.py) and [`elemental_long`](elemental_long.py)
hold the frozen evaluation schedules `elemental` plays, and
[`tla_corpus`](tla_corpus.py) and [`tla_pools`](tla_pools.py) build the TLA
deck corpus; they declare no jobs.

The four-set screen deals both players decks from the same format. Its two
expansion arms add a format every 100 updates, with a ten-update blend, and
both return to the joint 25% mix after update 400. The separate
`--updates 400` recipe scales the four edges to 66, 133, 200 and 266 so it
still includes consolidation. Train on packed `colab-g4-s8` with one
worker and one thread per run and evaluate on `mini-r2`. Size `--hours`
to the remaining allocated lease.

The TLA screen expands at u101 and u201, then spends 400 updates on the full
population. The guild ramp ends with every original deck equally likely per
seat, including mirrors. The card-pool arm keeps main-deck sizes, but replaces
excluded cards in the 90- and 180-card stages. Its `out/deck-pool-audit.json`
records replaced and unavailable main-deck copies, duplicates, sideboard loss,
curve and printed land-source changes, and color and guild shares. Printed
sources count potential access, including conditional fixing, not mana
actually available during play. Pool size, card power, copies and deck
coherence all change. The separate 90 → 900 → full deck-count control would
use nested real human builds with zero replacements. It is not one of these
six runs.

### Closed-decklist belief experiment

`experiments/deck_belief.py` compares the format-uniform floor, Full-Corpus
`EM (64)`, Same-Stream `EM (64)`, and live-gameplay-trained
`OpponentDeckHypothesizer` on the TLA trophy split (7,859 train pools split into
fit/validation, 873 held-out pools):

```sh
uv run --extra artifacts python -m manabot.data fetch experiments/data/mtg409/pools-v2/corpus.json
uv run python -m experiments.deck_belief baselines        # Uniform, EM (1), EM (64) + closed root
uv run python -m experiments.deck_belief live --games 3600 --policy w64 --steps 3000
uv run python -m experiments.deck_belief demo --seed 7    # closed root readout with open-decklist ceiling
```

- `live` plays closed-decklist TLA games on the train split (`fit` pools only)
  using `w64` or `heuristic`, recording completed games to `games/live.jsonl` in
  `managym.recording` format. `DeckHypothesisTrainer` ingests newly completed
  games incrementally via `JournalCursor`, updates online empirical
  `CardFrequency` statistics, and trains `OpponentDeckHypothesizer` with
  Rao-Blackwellized random-order cross-entropy (50/50 live trajectory roots with
  viewer-safe `DeckGameplayContext` and uniform reveals from the same realized
  starts — zero external corpus passed to the learner). It then evaluates
  Full-Corpus `EM (64)`, Same-Stream `EM (64)`, `Hypothesizer (live+context)`,
  `Hypothesizer (counts-only)`, and a within-K `shuffled-context` control on all
  873 sequestered held-out pools across uniform reveals, `w64` closed games, and
  `heuristic` closed games, recording order-averaged IWAE upper bounds, paired
  pool-bootstrap deltas, 128-sample land/curve/Brier calibration, and
  `hypothesize_decklist` world feasibility into `live_scores.json`.
- `demo --seed 7` replays one authored TLA decision, comparing Uniform,
  `EM (64)`, and `Hypothesizer (live)` against the open-decklist ceiling.

### Cross-set deck belief experiment

Run the offline comparison on synthetic CPU decks with

```sh
uv run --extra artifacts python -m experiments.cross_set_deck_belief --smoke
```

It prints the dev-selected checkpoint for each fit, full target held-out
scores, paired deltas and partial-deck archetype diagnostics. The frozen folds, fit settings, rental caps and Etude
command are in the [E0 report](reports/cross_set_deck_belief.md).

### Conditional opponent hand belief experiment

`experiments/hand_belief.py` trains `OpponentHandPredictor` offline on closed
TLA games and measures whether conditioning on the viewer's full policy
observation beats the physical deal given the opponent's deck (exploratory,
local, no playing-strength claim):

```sh
uv run --extra artifacts python -m manabot.data fetch experiments/data/mtg409/pools-v2/corpus.json
uv run python -m experiments.hand_belief live --games 1200 --policy heuristic --steps 2000 --device mps --held-out-games 96
uv run python -m experiments.hand_belief demo --seed 7
```

- `live` plays closed-decklist TLA games on the training split, extracts
  viewer-safe roots (skipping roots with `foretold`, `face_down_exile`,
  `retained_selection`, or an observation capacity error), fits
  `OpponentHandPredictor` with Rao-Blackwellized random-prefix cross-entropy
  weighted by hidden hand size, and scores held-out closed TLA games with exact
  sub-multiset dynamic programming (falling back to the multi-order bound above
  512 states). It prints held-out exact nats per hidden hand card for the
  physical deal, the predictor, and a shuffled-observation control by turn
  bucket with paired bootstrap deltas plus the share of sampled worlds that
  materialized, writing `hand_scores.json` under `--out`. For a quick CPU smoke
  run, pass `--games 64 --steps 50 --device cpu --out /tmp/hand-smoke`.
- `demo --seed 7` replays one closed TLA root, printing three sampled worlds
  (each with its deck summary, uniform hand, and predictor hand) followed by
  per-action `closed_flat_mc_scores` for both arms. After a run with
  `live --out <dir>`, pass `--checkpoint <dir>/opponent-hand-predictor.safetensors`.

### Search compute-scaling ladder

`experiments/search_ladder.py` runs the shared open-deck TLA search meta-benchmark
([`manabot.eval.search_benchmark`](../docs/evaluation.md#search-evaluation))
across the `raw → ~0.1 s → ~0.5 s → ~2.0 s/decision` compute ladder for two
pinned deployments (`w64` fp32 and `w384l8` bf16, both eager on RunPod L40S).
Run the small CPU smoke locally or quote a CUDA stage on Etude.

```sh
uv run --extra artifacts python -m experiments.search_ladder smoke --deals 1
MANABOT_SEARCH_STAGE=screen.json \
  uv run --with 'etude-sdk[eval,s3]==0.5.3' --extra artifacts --extra evaluation \
    etude launch experiments/search_ladder.py --rent rp-l40s-s6 \
    --source r2://manabot/jobs/search_ladder --quote
uv run --with 'etude-sdk[eval,s3]==0.5.3' --extra evaluation python -m experiments.search_ladder summarize \
  --run <first-shard> --run <second-shard> --stage screen.json --input r2://manabot/jobs/search_ladder
```

- `smoke --deals 1` plays four replay-verified open-deck fixture legs per arm
  (`raw`, `flat_mirror`, `mirror_tree`, and a registered chooser) and prints
  latency, skip, depth, and calibration diagnostics offline.
- Calibration runs on screen deals `192..207` (16 deals) under the same worker
  count, native search threads, device, precision, and placement class used for confirmation on deals
  `208..271` (64 deals; reserve `380..435`). Budgets freeze before confirmation.
  Each search candidate defaults to playing both raw and native-v4 on the same
  deals, while the raw baseline faces native-v4 without a redundant `raw vs raw`
  shard. Only raw-opponent timings calibrate budgets.
- `MANABOT_SEARCH_STAGE` selects the stage JSON for Etude. Each matchup uses
  its own slot. Set `max_hours_per_job` and `max_usd_per_job` for the quoted
  placement (the defaults are two hours and USD 2.50 per shard), and keep the
  stage's `search_execution.placement` equal to that Etude target. Use
  `calibrate` to propose the next budget from an exact 16-deal screen. A probe
  uses `"deals": 1` and a distinct pass ID.
- `summarize` reads the stored schedule across the supplied `--run` IDs, reports missing or
  incomplete deals with their reasons, and shows both anchor win rates on deals
  that completed against both. It also renders the paired whole-deal
  bootstrap leaderboard tables (95% CIs, target compliance, and in-duel latency
  ratios) tracked in [`reports/search_program.md`](reports/search_program.md).

### Search Expert Iteration (ExIt) experiment

`experiments/search_exit.py` compares online Search Expert Iteration (`exit-pure`
and `exit-hybrid`) against continued pure RL (`pure-rl`) at matched active
GPU-seconds from our plateaued warm `w384l8` checkpoint
(`g4_champion_credit/champion-u4000@65501` u1600) on closed-deck TLA trophy
pools ([loop guide](../docs/training-loop.md#search-expert-iteration-exit)):

```sh
uv run --no-sync etude smoke experiments/search_exit.py --step train --fixture --keep
uv run --no-sync etude smoke experiments/search_exit.py --step train --probe --fixture --keep
```

- The CPU fixtures need neither the warm weights nor the trophy corpus. The
  ExIt arms exercise closed-deck `hypothesize_decklist` and batched
  `rollout_values` (`flat_mirror`, `beta=0.02`). All three arms log `updates`,
  `learner_transitions` and `training_seconds` plus wall seconds, and write a
  `load_policy`-admitted `.safetensors` checkpoint.
- `--probe` selects just `throughput-probe`. It runs a warmup and then crosses
  32, 64, 128, and 256 target rollouts with search probabilities 0.1, 0.25,
  0.5, and 1.0. The default cells start 64, 32, 16, and 8 games respectively
  and search through their final decisions at the cell's probability.
  The GPU job is capped at USD 2 and starts each cell from the
  same warm weights and fresh Adam. The CPU fixture runs two tiny cells. A
  probe writes metrics, not policies. Read `probe/`, `labels/`, `throughput/`,
  and `time/` together, excluding the `probe/warmup=1` row when ranking cells.
  Read `throughput/roots_per_game` and `labels/mean_root_position` (decision
  index divided by completed game length) alongside agreement and gap SE.
  Check GPU timings and memory before choosing the training settings.
- Full training starts all three arms (2 seeds each: `79101`, `79102`) from the
  same warm raw weights with fresh Adam (`warmup_updates=5`, constant hot
  `lr=5e-5`) and packs all 6 jobs onto one shared `rp-pro6000-s8` to a matched
  active compute budget (`max_training_seconds=9000.0`). ExIt warms up in the
  first five Adam steps, not the first five generations.
- Raw-strength jobs on `rp-l40s-s6` hold one shard per seed and milestone
  (4,500 and 9,000 active seconds). Each shard uses the same 64 held-out closed-deck
  TLA deals for the arm pairs, warm start, and `native-v4`, with four crossed
  legs per deal. Jobs appear once all six learner lines have ended and
  reached the milestone. The seated checkpoint records keep the actual
  `training_seconds` of the closest save, even when it falls just before
  the target. Scope `--source` to the matched cohort.
- The post-training `search_benchmark` `SCREEN` uses deals 192–207 with open
  decklists. It seats `flat_mirror` (budget 32, depth 12, beta 0.02) against
  each seed-79101 endpoint's own raw policy and against `native-v4`, with the
  same two comparisons for warm start. This screen measures search lift
  under open-deck information, separately from closed-deck raw strength.
- The Real-Game Value Lens appears with the full-time endpoints. One job captures
  a shared 128-root stratified held-out `RootPack` from warm and scores all six
  endpoints against both warm and own-policy continuations. See the
  [report and readout command](reports/search_exit.md#how-to-read-the-comparison).
  To check active-time selection and exercise all three instruments offline,
  run `uv run --no-sync python -m pytest -q tests/eval/test_search_exit.py`.
- The search teacher determinizes with the opponent's true decklist while
  keeping hands and libraries hidden (privileged over the closed-deck student),
  and `exit-pure`'s critic estimates search-mixed policy values while
  `exit-hybrid` zeros ExIt critic gradients so its shared critic stays on-policy.

Perf and ML details draw self-play's own keys ([`manabot.training.panels`](../manabot/training/panels.py)),
including a flame graph of each update's `time/` seconds. The two-deck
benchmark that scored it was removed with the scalar arena (last commit
`ba4e4967ad`), so `seat_comparison` has no `eval_jobs(state)` yet.

The MTG-183 follower and its report, the MTG-186 pairings and card tables, the
curriculum grid readers, the inference baselines and the LLM campaign drivers
were removed; the last commit with them is `b49df79b49`. The compound-decision
study is at commit `ba3cd58de25bcc5d0b32e0fa3c546ee3d27be52b`.

Reports of finished studies stay as the record. The runners, contracts, plans
and fixtures they cite were removed once nothing current used them; git
history holds them at the commit each report names.

## Data

```bash
uv run --extra artifacts python -m manabot.data fetch                # everything
uv run --extra artifacts python -m manabot.data fetch experiments/data/etu126
uv run --extra artifacts python -m manabot.data publish experiments/data/<new-run>
```

`data/` is not in git. [`data.manifest.json`](data.manifest.json) records each
file's path, sha256 and size; the bytes live once per digest at
`r2://manabot/sha256/<sha256>` and need the team's R2
credentials (`R2_ACCOUNT_ID`, `R2_ACCESS_KEY_ID`, `R2_SECRET_ACCESS_KEY`, in Doppler `manabot/prd`). `fetch` restores files to their original paths, verifies every
digest, skips files already present and refuses to overwrite a file whose bytes
differ. Runs still write results under `data/`; `publish` uploads them (storage
checks each SHA-256; nothing is read back) and updates the manifest, which you
commit with the report. Every worktree on a machine shares one read-only cache,
`$MANABOT_DATA_CACHE` (default `~/.cache/manabot/sha256/<sha256>`), filled by
`publish` and by downloads, so a machine reads each digest from the store at most once. Tests that read data are marked
`experiment_data(...)`: they fetch what they name, or skip with this command
when the store is unreachable. Data committed before the manifest remains in git
history.

## Protocols and regimes

New experiments add nothing under `protocols/` or `regimes/`: an experiment is
its module at a commit and its one report
([work boundaries](../docs/workflows.md#experiments)). The protocol files
still there are read by an experiment module or are the only written record of
an earlier experiment; the regime files are records only. Job, identity and superseded protocol files that nothing reads were
removed from the tree; they remain at
[revision ac601834d](https://github.com/loopflowstudio/manabot/tree/ac601834d/experiments/protocols),
where older documents that name them by path can find them.

Main carries one policy input, v9, so the modules of finished experiments bound
to earlier inputs were removed with their regimes: the TLA trophy pilots, the
state-representation studies, the growing-pool league, the curriculum cohorts
and the throughput C1 readings. Their reports and protocols name those modules
at the source each run pinned; ac601834d is the last revision carrying them.

## Discipline

1. **Build before diagnosing.** Primary experiments exercise a runnable agent,
   teacher, or training loop in the real engine. Use katas and ablations to
   resolve an observed ambiguity or choose between concrete next builds, not
   as admission tests before integration.
2. **Exploratory by default; a finding asks first and decides after.**
   Calibration, throughput, capacity and pilot runs are labelled exploratory.
   A result that will be cited as a finding commits one paragraph *before*
   its runs: question, what is measured against what, the strongest confound
   and a cost cap. No threshold set before the data decides the outcome; the
   report reads the result against the incumbent and recommends, with its
   reasoning. The freeze is the commit and the run ID; a change that keeps
   the question is a dated line in the report
   ([from a result to a decision](../docs/experiments.md#from-a-result-to-a-decision)).
3. **Name the strongest confound.** Every report says how its result could
   be wrong and what would discriminate.
4. **Mechanism over aggregates.** "Can/cannot" claims need a behavioral
   probe (competency scenario, action-level stat, per-bucket metric) — win
   rates alone are strength claims only.
5. **Numbers trace.** Every number in any doc traces to a report; every
   report traces to store rows or data files. Refutations stay on the
   record, dated, never silently edited.
6. **Seeds are the unit.** Game-level CIs quantify one checkpoint's eval
   noise; claims about a *method* need independent training seeds and
   cross-seed uncertainty. Three seeds are three data points.
7. **Protect the instrument.** Engine determinism, throughput, state
   injection, and search primitives are what make experiments cheap —
   changes that break them are failing changes regardless of green tests.
