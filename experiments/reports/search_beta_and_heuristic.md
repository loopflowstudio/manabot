# Mirror beta sweep and w384 model + search benchmark against native-v4

**Finding (preregistered before scoring).** On held-out open-deck TLA trophy deals, does loosening magnetic-mirror regularization `beta` below `1.0` (`beta ∈ {0.02, 0.05, 0.1, 0.25, 1.0}`) improve replay-verified game score for 32-world flat mirror search (depth 12, `alpha = 0.02`, `prior_floor = 0.01`, ~0.2 s/decision on compact CUDA) and for the 98%-skipped full mirror tree (`mirror_tree.py`) at matched mean wall seconds per decision, and what absolute win rate and paired search lift over raw policy does the strongest width-384 checkpoint (`tla_fdn_champion/w384l8@65501`, update 800, `bf16`) achieve directly against the viewer-safe `native-v4` heuristic (`max_actions = 64`) at Quick (~0.2 s/decision) and Thorough (~0.8–1.0 s/decision) interactive search budgets? Part 1 compares search arms on identical frozen checkpoints (`w384l8@65501` u800 primary, `tla_trophies_floor/tau-x2@40902` u1000 width-64 control) across paired four-game crossed deals (12-deal screen on deals `280–291`, 32-deal fresh confirmation on deals `300–331`, 128 games per duel), matched on mean decision wall time on rented compact eager CUDA GPUs (`colab-g4-s8` or `rp-pro6000-s8`, `workers = 1`, `threads = 1`, `MANABOT_TORCH_COMPILE = 0`; `mini-r2` excluded from all evaluation jobs). Part 2 seats raw w384, incumbent Quick (`beta = 1.0`, 16 worlds), winning Quick-tier (~0.2 s/decision), and winning Thorough-tier (~0.8–1.0 s/decision) search against `native-v4` on the exact same 40 fresh deals (`340–379`, 160 games per arm, decks and seats crossed). The strongest confounds are that loosening `beta` shifts the trajectory of reached positions and skip rates, that each model width is a single training seed (making the unit of inference held-out deals for these frozen checkpoints rather than cross-seed training variance), and that Part 2 compares an open-deck searching neural policy against a viewer-safe ~4.4 µs heuristic (measuring end-to-end model+search strength anchored by raw policy on the same open-deck deals, not compute-matched policy skill). The open decision is whether to move Academy's standing Quick/Thorough flat-mirror default `beta` off `1.0` (or advance the loose 98%-skipped full mirror tree) and what interactive budget to recommend for w384 play; moving the default is favored by consistent positive fresh-deal confirmation across w384 and w64 plus supportive lift against raw policy and `native-v4` without tail-latency blowup, while parity, negative paired score, or degraded latency/stability favors retaining `beta = 1.0`. Cumulative Etude spend across all stages, calibrations, screens, confirmations, heuristic benchmarks, starts, and retries is capped at **USD 20.00**.

## Predictions before play

Committed before any scored run; verdict withheld until scoring completes:

1. **Flat mirror `beta` sweep (Part 1a & 1c):** On the width-384 champion at 32 worlds and depth 12 (`alpha = 0.02`, `prior_floor = 0.01`), loosening `beta` into `{0.02, 0.05, 0.1, 0.25}` will outperform `beta = 1.0`, with the screen winner (`beta ∈ {0.02, 0.05, 0.1}`) scoring **≥ 55%** directly against `beta = 1.0` on the 32 fresh confirmation deals (128 games) at matched mean decision time (realized ratio within `[0.90, 1.10]`), and likewise scoring **≥ 55%** at Academy's 16-world Quick budget and on the width-64 control. *Refutation:* A fresh confirmation score ≤ 50% (or a whole-deal 95% bootstrap upper bound below 55%) refutes a ≥5 pp advantage on these deals; a realized mean-time ratio outside `[0.90, 1.10]` disqualifies an equal-time interpretation.
2. **98%-skipped full mirror tree at loose `beta` (Part 1b):** Applying the winning loose `beta` inside `mirror_tree.py` will beat `beta = 1.0` tree on the 12-deal screen (**≥ 53%**) while keeping p95 decision latency ≤ 0.85× flat mirror at matched mean decision time. However, because a 2–4 world tree evaluates far fewer hidden-hand determinizations than 32-world flat search, 32-world loose flat will score **≥ 50%** against the matched-time 98%-skipped loose tree on w384. *Refutation:* Loose tree beating 32-world loose flat by ≥ 55% at matched time refutes flat's advantage (and advances the loose tree into 32-deal confirmation); loose tree scoring ≤ 50% against `beta = 1.0` tree refutes the value of loosening `beta` inside the tree.
3. **Tactical / contested decisions (pre-defined positions):** Define *contested roots* as nonforced decisions with `≥ 2` retained offers and `max_prior < 0.85`, and *rare-offer roots* (matching MTG-720/MTG-756) as decisions with `≥ 3` legal offers, `max_prior < 0.98`, and `min_prior < 0.01`. Loose `beta` (`0.02–0.1`) will increase policy top-1 override rate on contested roots by **≥ 2×** over `beta = 1.0` without losing ground on legs containing rare-offer roots. *Refutation:* Override rate `< 1.5×` incumbent on contested roots refutes the hypothesis that `beta = 1.0` over-damping suppressed search value; a net loss on rare-offer-root legs despite higher overrides indicates rollout-value overfitting.
4. **w384 champion + search vs `native-v4` heuristic (Part 2, 40 fresh deals / 160 games per arm):**
   - **Raw w384 champion (`bf16`) vs `native-v4`:** **60–72%** win rate (for reference, closed-deck `w160l8@u2000` scored `66.1%` vs `native-v4` in [`native_heuristic_v4.md`](native_heuristic_v4.md)).
   - **w384 + winning Quick-tier mirror search (~0.2 s/dec) vs `native-v4`:** **+6 to +12 pp** paired lift over raw w384 on the exact same 40 deals (reaching **~70–82%**), and **≥ +3 pp** paired lift over incumbent `beta = 1.0` Quick (`16 worlds`).
   - **w384 + winning Thorough-tier mirror search (~0.8–1.0 s/dec) vs `native-v4`:** an additional **+2 to +6 pp** paired lift over Quick-tier search on the same 40 deals (reaching **~74–86%**).
   - *Refutation:* Quick-tier search gaining `< +3 pp` over raw w384 (or a 95% paired deal-bootstrap CI spanning 0) refutes meaningful interactive search lift against a non-self-play heuristic opponent; Thorough-tier scoring ≤ Quick-tier on the same 40 deals refutes scaling worlds from ~0.2 s/dec to ~0.9 s/dec.

## Motivation and prior evidence

Three independent open-deck TLA studies point to `beta = 1.0` over-damping magnetic-mirror search:

- **MTG-677 ([`search_sweep.md`](search_sweep.md)):** On 12 held-out deals on width-64 (`16 worlds × depth 12`, `alpha = 0.02`, `prior_floor = 0.01`), `beta = 0.02` scored `70.8% [60.4%, 81.3%]` against raw policy versus `beta = 1.0`'s `62.5% [47.9%, 77.1%]` (`+8.3 pp`, paired CI `[−6.3, +25.0]`), keeping `beta = 1.0` only because the 12-deal paired interval crossed zero.
- **MTG-720 ([`search_filtering.md`](search_filtering.md)):** Under `alpha = 0.02, beta = 1.0`, flat mirror stayed anchored so tightly to the prior that 75–92% of swapped games played identical action sequences and `0/574` blind-spot opportunities selected a sub-1% offer.
- **MTG-756 ([`jace_vs_manabot_search.md`](jace_vs_manabot_search.md)):** On width-64 fresh deals, default 16-world Jace S2 beat `beta = 1.0` Quick `30–10` (`75.0%`), yet trailed 16-world `beta = 0.02` loose flat `17–23` (`42.5%`) despite spending `3.93×` more latency; on the width-384 champion at matched calibration time (`~0.19 s/dec` on Blackwell G4), 32-world `beta = 0.02` loose flat beat 1-world Jace S2 `51–17` (`75.0%`, capped at `46.9%` max for S2 even with 28 missing games).

Meanwhile, no prior TLA search study has measured `w384` model + search directly against the `native-v4` heuristic — all prior search trials evaluated search only against raw policy or against another search arm.

## Method

All runs declare their schedules in [`experiments/search_beta_and_heuristic.py`](../search_beta_and_heuristic.py) under a shared **USD 20.00** Etude ceiling.

### Frozen checkpoints and opponents

- **Width-384 champion (primary, compact eager CUDA `bf16`):** `r2://manabot/jobs/tla_fdn_champion/w384l8@65501/out/policies/00000800-raw.safetensors` (`106,746,778` bytes, SHA-256 `07581df36235ce7ce25735521ae7c09be7d709f84ec38f9413eb55bbaf1b929b`).
- **Width-64 control (compact eager CUDA `float32`):** `r2://manabot/jobs/tla_trophies_floor/tau-x2@40902/out/policies/00001000-raw.safetensors` (`5,671,666` bytes, SHA-256 `e99899b91d7a20a86ff69645dc094eb475894afb491b9eee5d08f84506a20bbd`).
- **Heuristic opponent (Part 2):** Viewer-safe `native-v4` (`managym.Heuristic(max_actions=64)`), matching standing TLA evaluation (`trophy_heuristic("native-v4")`).
- **Corpus:** Held-out split of `experiments/data/mtg409/pools-v2/corpus.json` (873 held-out pools, SHA-256 `fcf307a506405682936f8310f6eb1059cba23c2ee2ff947e6b137af449004ecb`).

### Experimental controls and execution rules

- **Disjoint fresh deals:** All deal indices start at `280`, completely disjoint from prior search studies (`0–11` `search_sweep`, `12–27` `search_filtering`, `28–95` `search_tree_architecture`/`jace_vs_manabot_search`, `200–271` `search_world_sampling`). Each deal crosses both held-out decks across both seats in four legs (`open` decklists, `skip_trivial = True`).
- **Replay verification and missing games:** Every leg is recorded with `ScalarCapture` and replayed through native semantic Commands (`managym.replay.walk`) before entering the score. Unfinished or failed deals stay in the denominator as missing.
- **Hardware and packing:** All Etude evaluation jobs run on rented shared multi-slot CUDA GPUs (`--rent colab-g4-s8` or `--rent rp-pro6000-s8`, `workers = 1`, `OMP_NUM_THREADS = 1`, `MKL_NUM_THREADS = 1`, `MANABOT_TORCH_COMPILE = 0`, `torch.set_num_threads(1)`, eager compact CUDA `compiled = False`). `mini-r2` is excluded from all evaluation and benchmark jobs. Deal slices (`BETA_DEAL_SLICE`) and pairing filters (`BETA_PAIRINGS`) allow packing 4–8 concurrent jobs per rented GPU without single-slot timeouts.
- **Uncertainty:** Whole-deal 95% bootstrap confidence intervals (10,000 resamples over intact 4-game deal blocks, shared resamples for paired differences).

### Five-stage protocol

1. **Stage 0 — Common-position timing & budget calibration (deals `280–283`, 4 deals / 16 games):** Play `raw` vs `raw` and time candidate flat and 98%-skipped full mirror tree allocations on every 16th decision in rotated order with identical seeds. Select:
   - the 98%-skipped full mirror tree allocation (`tree<W>c<C>`) whose mean decision time matches `flat32` within `±10%` on the target CUDA GPU;
   - the Thorough-tier flat world count (`flat<W>`, depth 12) whose mean decision time lands in `~0.8–1.0 s/decision` on w384 `bf16` (starting from Academy's 128-world Thorough preset).
2. **Stage 1a — Flat mirror `beta` sweep screen (deals `280–291`, 12 deals / 48 games per pairing, w384 primary + w64 control):** Sweep `beta ∈ {0.02, 0.05, 0.1, 0.25, 1.0}` on 32-world depth-12 flat mirror (`alpha = 0.02`, `prior_floor = 0.01`), playing each loose `beta` directly against `flat32-b1.0` and all five `beta` values against `raw`. Select `BEST_BETA` as the loose `beta` with the highest direct score vs `flat32-b1.0` on w384 (tie-break: highest paired score vs `raw`, then lowest `beta`).
3. **Stage 1b — 98%-skipped full mirror tree at `BEST_BETA` (deals `280–291`, 12 deals / 48 games per pairing, w384):** At the calibrated matched-time tree budget, play `tree(BEST_BETA)` vs `tree(beta=1.0)`, `tree(BEST_BETA)` vs `flat32(BEST_BETA)`, and `tree(BEST_BETA)` vs `raw`. If `tree(BEST_BETA)` beats or ties `flat32(BEST_BETA)` at matched mean time (within `[0.90, 1.10]`), include it alongside flat mirror in Stage 1c confirmation (`BETA_INCLUDE_TREE=1`).
4. **Stage 1c — Fresh confirmation (deals `300–331`, 32 fresh deals / 128 games per duel, w384 primary + w64 control):** Confirm `flat32(BEST_BETA)` vs `flat32(beta=1.0)` (~0.2 s/dec pure `beta` isolation) and `flat16(BEST_BETA)` vs `flat16(beta=1.0)` (Academy's standing Quick default), plus `tree(BEST_BETA)` if qualified in Stage 1b.
5. **Stage 2 — Best w384 model + search vs `native-v4` heuristic (deals `340–379`, 40 fresh deals / 160 games per arm):** Play four paired arms against `native-v4` on the exact same 40 fresh deals:
   - `raw` w384 champion vs `native-v4`
   - `flat16-b1.0` (incumbent Quick) vs `native-v4`
   - Winning Quick-tier search (~0.2 s/dec) vs `native-v4`
   - Winning Thorough-tier search (~0.8–1.0 s/dec) vs `native-v4`

## Assumptions recorded at design

- Both checkpoints use open decklists (`decklists = "open"`) to match Academy's physical-deal mirror search and prior search studies (MTG-677, MTG-720, MTG-740, MTG-756, MTG-782); Part 2 anchors raw w384 on the exact same open-deck deals so paired search lift isolates search compute cleanly.
- `native-v4` uses `max_actions = 64`, matching standing TLA trophy evaluation (`manabot/eval/tla_trophy_deals.py`).
- Part 2 uses 40 fresh deals (160 replay-verified games per arm), centered in the planned 32–48 deal range to balance CI precision (~±4–5 pp paired SE) against the USD 20 ceiling.

## Results

*Pending scored runs (`experiment-run` step).*
