# Root and interior filtering in neural search

## Question

On held-out open-deck TLA, does keeping low-prior root offers available and filtering later decisions improve game score at the incumbent's mean wall seconds per decision? The primary comparison pits flat search with a 98% confidence gate and full root support against the current 1% root floor, first with equal rollout targets and then at matched decision time. The largest confound is the number and difficulty of decisions each policy reaches. Skipping easy roots can lower median latency while spending much more on the remaining roots. Use replay-verified, deck- and seat-swapped games, report p95 as well as mean time, and cap all screening, confirmation, retries and optional champion play together at **USD 15**.

**Prediction (finding, before play).** At matched mean time (within 10%), the best screened flat candidate will score at least 55% directly against the incumbent. A score below 55% misses the prediction. Prefer the candidate if it gains at least five points over parity, its 95% deal interval excludes parity, and p95 increases by at most 25%. Prefer the incumbent if the interval rules out the five-point gain or the candidate exceeds the latency tolerance. Otherwise leave the decision open. Apply the same cost and score criteria to the tree finalist against the flat finalist.

Three sub-questions break down where any gain or cost comes from:

1. **Root gate versus root pruning in flat rollouts:** Does decoupling a 98% confidence skip gate from full root support beat the current 1% root floor (which skips whenever at most one offer reaches 1% and drops sub-1% offers on searched roots)?
2. **Interior filtering in flat rollouts:** With the 98% gate and full root support, does restricting or sharpening policy sampling after the root move (1% floor, top-two offers, smallest 95%-mass prefix, or temperature 0.5) beat unchanged sampling at depths 12 and 24?
3. **Interior filtering in determinized tree search (PUCT):** Does restricting internal tree nodes to the top two prior offers deepen effective search and beat unchanged PUCT, and how does the stronger tree arm compare to the best flat arm at matched mean decision time?

## Method

- **Frozen policies and compute separation:** Every match uses the same frozen checkpoint in both seats—the hosted width-64 raw TLA policy at update 1,000 (training seed 40902, float32) for primary screening, calibration, and confirmation, and optionally the raw width-384 champion at update 800 (training seed 65501, bf16) for replication. There is no training or learner clock. Pairing a search arm against the raw policy from the same checkpoint separates search-assisted compute from policy-only compute; crossing both seats and both decks on open decklists separates search behavior from deck strength, rules changes, and training exposure. Because each checkpoint is a single frozen training seed from a distinct recipe, deal-level intervals describe each checkpoint separately rather than variation across independent training seeds.
- **Paired four-game deals and replay admission:** Every match crosses two held-out TLA trophy decks with both native seats in four games, sharing shuffles across adjacent legs and keying common decision draws by deal, native seat, and decision number. Wins score 1, draws ½, and losses 0. A four-game block enters analysis only after all four legs replay cleanly to their recorded terminal outcome. Scheduled, complete, and missing blocks stay visible in every denominator; missing games are never scored as zero and never dropped, and an incomplete panel cannot select a winner.
- **Stage 1 — Fixed-budget screen (deals 12–15; parent sweep used 0–11):** All 15 search arms play the raw policy across 4 held-out deals (60 four-game blocks, 240 games). Flat arms target 32 total branches per searched root, rounded up to whole physical worlds, with alpha 0.02 and beta 1 throughout. Four depth-12 controls cross the two skip gates (1% floor skip vs 98% confidence gate) with the two root supports (1% root floor vs full root support), recording single-retained shortcuts and forced decisions separately to separate gate effects from root pruning. Under the 98% gate and full root support, five interior policies (unchanged sampling, 1% floor, smallest 95%-mass prefix, top-two actions, and temperature 0.5) are screened at depths 12 and 24. Two determinized PUCT arms run 32 traversals across 2 worlds with full root support and no confidence gate, comparing unchanged interior priors against top-two interior priors.
- **Timing and diagnostic telemetry:** Policy time is recorded from root encoding through action choice for every decision, including skips, reporting mean, median, and p95 seconds per decision, games per hour, overall and per-deal skip rates, actual branches, simulated Commands, and deepest ply reached per searched root. A blind-spot opportunity is predefined as any root with at least three legal offers, maximum prior below 98%, and a positive offer below 1%; its frequency, low-prior selection rate, and conditional game score are reported alongside all-game score as a descriptive subgroup.
- **Finalist selection and matched-time calibration (deals 12–15):** Finalists are chosen by screen score against raw (ties broken by lower mean decision time, then arm name): the best of the 10 gated full-root flat arms, the best of the 2 tree arms, and the best of the 8 filtered flat arms to supply the interior rule tested at both horizons. On the same GPU model (`workers=1`, one live game), each distinct finalist and interior comparison arm has its budget scaled by the ratio of incumbent to arm mean seconds (rounded to the nearest integer, minimum 1 rollout or 2 PUCT traversals; incumbent stays at 32) and retimed against raw on deals 12–15 (24–28 blocks, 96–112 games, depending on finalist overlap), applying the ratio once more if any arm lands outside ±10% of incumbent mean time. Calibration scores are excluded from selection and confirmation.
- **Stage 2 — Fresh-deal confirmation (deals 16–27) and optional champion replication:** Across 12 fresh deals (8 pairings × 12 deals = 96 four-game blocks, 384 games), confirm the incumbent, flat finalist, and tree finalist against the raw policy; duel the flat finalist against the incumbent and the tree finalist against the flat finalist; compare the selected flat interior filter against unchanged sampling at depths 12 and 24; and duel top-two PUCT against unchanged PUCT. Quote W/D/L and 95% percentile bootstrap intervals over 2,000 resamples of complete four-game deals (shared across arms for paired differences versus raw; direct duels reported separately). Only if width-64 confirmation and the USD 15 ceiling allow, recalibrate on deals 12–15 and repeat confirmation on the width-384 champion.

## Results

**Result: inconclusive.** The launch attempt stopped before play, with 0 of 60 screening blocks and 0 of 96 confirmation blocks completed and USD 0.00 spent on the attempt.

The configured Etude controller was unreachable, so the launch attempt stopped before submission. The run ledger and cumulative USD 15 spending cap could not be verified. No results were delivered for any planned comparison.

- **Decoupled 98% root confidence gate vs 1% root floor:** Unmeasured (0 of 4 screening deals per arm; 0 of 12 confirmation deals). No paired score difference, 95% deal interval, mean or p95 decision time, skip rate, or blind-spot rate was observed.
- **Interior filtering in flat rollouts (depths 12 and 24):** Unmeasured (0 of 4 screening deals per arm; 0 of 12 confirmation deals at each horizon). Neither finalist selection nor matched-time horizon effects could be evaluated.
- **Top-two internal PUCT vs unchanged PUCT and vs flat search:** Unmeasured (0 of 4 screening deals per arm; 0 of 12 confirmation deals). Effective search depth, wall-time ratio against flat rollouts, and paired win rate remain unknown.

Missing blocks and games are retained in every denominator as missing, never scored as zero and never dropped.

### Stage 1: Fixed-budget width-64 screen (deals 12–15, each arm vs raw policy)

Offline validation resolved all 15 arms and their 60 planned four-game blocks (240 games). No blocks were submitted.

| Search arm (vs raw width-64 policy) | Complete / planned blocks | Missing games | Score vs raw (95% deal CI) | Mean s / decision | p95 s / decision | Games / hour |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Incumbent: 1% floor skip, 1% root floor, depth 12 | 0 / 4 | 16 / 16 | — | — | — | — |
| 1% floor skip, full root support, depth 12 | 0 / 4 | 16 / 16 | — | — | — | — |
| 98% confidence gate, 1% root floor, depth 12 | 0 / 4 | 16 / 16 | — | — | — | — |
| 98% gate, full root, unchanged interior, depth 12 | 0 / 4 | 16 / 16 | — | — | — | — |
| 98% gate, full root, 1% floor interior, depth 12 | 0 / 4 | 16 / 16 | — | — | — | — |
| 98% gate, full root, top-2 interior, depth 12 | 0 / 4 | 16 / 16 | — | — | — | — |
| 98% gate, full root, 95%-mass interior, depth 12 | 0 / 4 | 16 / 16 | — | — | — | — |
| 98% gate, full root, temp-0.5 interior, depth 12 | 0 / 4 | 16 / 16 | — | — | — | — |
| 98% gate, full root, unchanged interior, depth 24 | 0 / 4 | 16 / 16 | — | — | — | — |
| 98% gate, full root, 1% floor interior, depth 24 | 0 / 4 | 16 / 16 | — | — | — | — |
| 98% gate, full root, top-2 interior, depth 24 | 0 / 4 | 16 / 16 | — | — | — | — |
| 98% gate, full root, 95%-mass interior, depth 24 | 0 / 4 | 16 / 16 | — | — | — | — |
| 98% gate, full root, temp-0.5 interior, depth 24 | 0 / 4 | 16 / 16 | — | — | — | — |
| Determinized PUCT, full root, unchanged interior (32 traversals, 2 worlds) | 0 / 4 | 16 / 16 | — | — | — | — |
| Determinized PUCT, full root, top-2 interior (32 traversals, 2 worlds) | 0 / 4 | 16 / 16 | — | — | — | — |
| **Total width-64 screen** | **0 / 60** | **240 / 240** | — | — | — | — |

### Stage 2: Matched-time calibration, fresh-deal confirmation (deals 16–27), and optional champion check

Because Stage 1 produced 0 completed blocks, no finalists were selected, no matched-time budgets were calibrated, and no fresh-deal confirmation or champion replication matches were scheduled.

| Planned stage / pairing | Complete / planned blocks | Missing games | Paired score (95% deal CI) | Mean s / decision ratio | p95 s / decision | Games / hour |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Width-64 timing calibration (6–7 arms vs raw, deals 12–15) | 0 / 24–28 | 96–112 | — | — | — | — |
| Width-64 confirmation: incumbent vs raw (deals 16–27) | 0 / 12 | 48 / 48 | — | — | — | — |
| Width-64 confirmation: flat finalist vs raw (deals 16–27) | 0 / 12 | 48 / 48 | — | — | — | — |
| Width-64 confirmation: tree finalist vs raw (deals 16–27) | 0 / 12 | 48 / 48 | — | — | — | — |
| Width-64 confirmation: flat finalist vs incumbent (primary duel) | 0 / 12 | 48 / 48 | — | — | — | — |
| Width-64 confirmation: tree finalist vs flat finalist (secondary duel) | 0 / 12 | 48 / 48 | — | — | — | — |
| Width-64 confirmation: top-2 PUCT vs unchanged PUCT | 0 / 12 | 48 / 48 | — | — | — | — |
| Width-64 confirmation: selected flat filter vs unchanged, depth 12 | 0 / 12 | 48 / 48 | — | — | — | — |
| Width-64 confirmation: selected flat filter vs unchanged, depth 24 | 0 / 12 | 48 / 48 | — | — | — | — |
| Optional width-384 champion replication (conditional) | Not scheduled | — | — | — | — | — |

## What this supports

- **No playing-strength, latency, or depth finding is supported.** With 0 completed games, neither the pre-play prediction (≥55% for the best screened flat candidate against the incumbent at matched mean time within ±10%) nor its refuting threshold has been tested. The effects of full root support, the 98% confidence gate, flat interior filtering, and top-two PUCT pruning remain open.
- **No policy-only versus search-assisted or flat versus tree trade-off is settled.** All planned comparisons between raw policy play, incumbent flat search, filtered flat search, and determinized PUCT remain unmeasured.
- **Offline checks.** The experiment specification in [`experiments/search_filtering.py`](../search_filtering.py) passed offline Etude validation for all 60 screening matches and both frozen checkpoint artifacts were verified present in R2 at USD 0.00 cost.

## Recommendation

**Keep the incumbent search configuration unchanged** (`prior_floor=0.01`, depth 12, alpha 0.02, beta 1, unchanged interior rollout sampling; keep all exploratory filtering options off the published `managym` and `manabot` APIs).

**Reasoning:** Unrun and incomplete panels never justify changing production or default search behavior. Nothing observed here shows that decoupling the root skip gate, keeping sub-1% root offers, filtering interior rollouts, or pruning PUCT internal nodes improves playing strength or justifies any increase in mean or p95 decision latency.

**What would change this recommendation:** Once connectivity to the Etude controller is restored, set the cumulative spending cap (`etude limit set search_filtering --max-usd 15`) and execute the frozen study in order without changing the committed prediction:

1. Complete all 60 width-64 screening blocks (240 games on deals 12–15) and inspect games per hour, latency quantiles, skip rates, blind-spot rates, and remaining budget.
2. Select the flat finalist, tree finalist, and interior rule strictly by the committed screening rule and calibrate budgets on deals 12–15 to within ±10% of the incumbent's mean seconds per decision.
3. Complete all 96 width-64 confirmation blocks (384 games on deals 16–27). Recommend adopting a candidate only if its matched-time direct duel against the incumbent (or flat finalist for PUCT) shows a clear whole-deal paired advantage with uncertainty above parity and acceptable p95 latency (pre-committed bar: ≥55% score, 95% deal interval above 50%, p95 increase ≤25%). Replicate on the width-384 champion only if width-64 confirmation and the USD 15 cap permit.

## Caveats

- **Strongest confound (unmeasured):** Skipping easy roots can lower median latency while shifting the distribution of reached positions and spending substantially more compute on harder remaining roots. Evaluating a candidate therefore requires checking mean time, p95 time, games per hour, skip-rate spread across deals, and blind-spot frequency alongside paired game score once games run.
- **Single frozen training seed per checkpoint:** Width-64 screening and confirmation evaluate one frozen checkpoint (`seed 40902`, update 1,000), and optional champion replication evaluates one frozen checkpoint from a separate recipe (`seed 65501`, update 800). Deal-level bootstrap intervals quantify uncertainty over held-out deals for that fixed policy, not replication across independent training seeds; confirming that a filtering rule generalizes across training runs would require repeating the finalist duel on additional independently trained checkpoints.
- **Finite-sample noise floor:** Even after execution, 4 screening deals (16 games per arm) rank candidates only, and 12 fresh confirmation deals (48 games per duel) carry substantial deal-level variance (for context, the parent 12-deal sweep in [`search_sweep.md`](search_sweep.md) had a 31-percentage-point 95% deal interval on a paired difference, −6.3 to +25.0 pp), so modest gains may remain inconclusive at 12 deals.
- **Asymmetric per-unit work:** Flat rollouts round world counts up to whole physical worlds across retained root offers, while PUCT traversals allocate neural leaf evaluations along a tree with no confidence gate; nominal budget parity does not imply wall-time parity, so matched-time conclusions depend on calibration landing within ±10% of incumbent mean time.

## Appendix: runs, admission checks, and staging

### Run ledger

This attempt submitted no Etude runs and started no rentals. Cost incurred by this attempt was **USD 0.00**. The shared launcher ledger remained unreachable.

| Run ID | Stage | Commit | Planned blocks | Complete / missing | Attempt cost (USD) | State |
| --- | --- | --- | ---: | ---: | ---: | --- |
| None submitted | Width-64 screen (deals 12–15) | `a525c91c3` | 60 (240 games) | 0 / 60 | 0.00 | Blocked before submission (Etude controller unreachable) |
| None submitted | Width-64 calibration (deals 12–15) | — | 24–28 (96–112 games) | 0 / 24–28 | 0.00 | Not scheduled (depends on screen) |
| None submitted | Width-64 confirmation (deals 16–27) | — | 96 (384 games) | 0 / 96 | 0.00 | Not scheduled (depends on calibration) |
| None submitted | Optional width-384 champion replication | — | Conditional | — | 0.00 | Not scheduled |
| **Total for this attempt** | | | | | **0.00** | |

### Dated change log

- **2026-12-04 (`bf7e32f1c`).** Committed the pre-play question, numeric prediction, refuting criteria, and USD 15 total cost cap before play.
- **2026-12-04 (`8f31990c3`).** Implemented the replay-verified paired arena and the 15-arm screen, calibration, and confirmation stages in [`experiments/search_filtering.py`](../search_filtering.py).
- **2026-12-04 (`a525c91c3`).** Recorded the cumulative Etude limit command (`etude limit set search_filtering --max-usd 15`).
- **2026-12-04 (`4aca460c9`).** Offline Etude check at `a525c91c3` resolved all 60 screening matches (240 games on deals 12–15), and both checkpoint objects were present in R2. The configured Etude server, `mini-heart.local`, was unreachable over both Tailscale and LAN, so the run ledger and cumulative USD 15 limit could not be verified. This attempt submitted no run and started no rental. The shared `r2://manabot/jobs/search_filtering/` prefix contained no delivered blocks (0/60). Finalist selection and confirmation remain pending.
- **2026-12-04 (report closeout).** Re-checked Etude status read-only (`ssh: connect to host mini-heart port 22: Operation timed out`), found no delivered blocks, and finalized the report with the controller ledger still unavailable.
- **2026-12-04 (draft review).** Gave each calibration pass its own match identity so Etude records fresh timings when an allocation stays fixed. Validated all planned deals, checked that screen, calibration and confirmation match keys are disjoint, and exercised flat and PUCT choices locally with the frozen width-64 policy. The controller still timed out.

### Admission checks and frozen artifact identities

- **Experiment declaration:** [`experiments/search_filtering.py`](../search_filtering.py), arena `tla-search-filtering`, open decklists, `workers=1`, `max_hours=4`, `max_usd=7` per job, `max_attempts=1`.
- **Width-64 checkpoint:** `tla_trophies_floor/tau-x2@40902`, update `1000`, float32, `r2://manabot/jobs/tla_trophies_floor/tau-x2@40902/out/policies/00001000-raw.safetensors`, SHA-256 `e99899b91d7a20a86ff69645dc094eb475894afb491b9eee5d08f84506a20bbd`, `5,671,666` bytes (verified present in R2 at `a525c91c3`).
- **Optional width-384 champion checkpoint:** `tla_fdn_champion/w384l8@65501`, update `800`, bf16, `r2://manabot/jobs/tla_fdn_champion/w384l8@65501/out/policies/00000800-raw.safetensors`, SHA-256 `07581df36235ce7ce25735521ae7c09be7d709f84ec38f9413eb55bbaf1b929b`, `106,746,778` bytes (verified present in R2 at `a525c91c3`).
- **Shared output prefix:** `r2://manabot/jobs/search_filtering/` — `0 / 60` screening blocks delivered, `0 / 96` confirmation blocks delivered. No result artifacts were generated or added to `experiments/data.manifest.json`.

### Condition keys and stage launch reference

Plain labels in the report correspond to the following arm keys in [`experiments/search_filtering.py`](../search_filtering.py): `incumbent` (1% floor skip, 1% root floor, depth 12), `floor-gate-open` (1% floor skip, full root, depth 12), `confidence-pruned` (98% confidence gate, 1% root floor, depth 12), `flat-{plain,floor,top2,mass95,sharp}-{12,24}` (98% gate, full root, five interior rules at depths 12 and 24), `tree-plain` (PUCT, full root, unchanged interior), and `tree-top2` (PUCT, full root, top-2 interior).

From the repository root, `PYTHONPATH=. uv run etude check experiments/search_filtering.py` resolves the 60 width-64 screening matches (240 games) offline. Confirmation schedules eight pairings on each of 12 fresh deals (384 games). Before the first rental, set the shared ceiling with `etude limit set search_filtering --max-usd 15`, and inspect the screen's games per hour and the Etude ledger before reserving the next stage.

Set `MANABOT_FILTER_BUDGETS` after screening. For example, if the two finalists are depth-24 sharpened flat search and top-two PUCT, and sharpening is the selected filter, the input has this shape (illustrative budgets):

```json
{"flat":"flat-sharp-24","tree":"tree-top2","interior":"sharp","budgets":{
  "flat-sharp-12":24,"flat-plain-12":23,"flat-sharp-24":12,"flat-plain-24":12,
  "tree-top2":16,"tree-plain":16
}}
```

With those settings, `MANABOT_FILTER_CALIBRATE=1` schedules the first timing pass on the screen deals. Use `MANABOT_FILTER_CALIBRATE=2` for the retiming pass after adjusting budgets. The two passes have distinct match identities even if some budgets stay fixed. Unset the calibration flag for confirmation. Set `MANABOT_FILTER_CHECKPOINT=champion` for the optional bf16 replication and calibrate from the champion's own initial 32-branch timings. Each seating records its resolved policy and allocation.
