# MTG-525 — Learned sorted-residual DeckCompleter and the held-out TLA deck-belief report

Slice 2B of closed-decklist search. It builds on MTG-524 (PR #654, the stack
parent: `DeckEvidence`, `DeckBelief`, `MixtureDeckBelief`, `deck_data`,
`deck_fit`, `deck_worlds`). Design source:
`/Users/jack/src/manabot.sampling/scratch/plan.md` (Task 2B) and
`slice2-fable.md` §2.4, §3.4, §4 beside it. This plan keeps that design and
records what the probes below pinned down. The MTG-524 plan this file replaced
is in git (`git show 9bd2d78c6:scratch/plan.md`); its findings 2–10 still hold.

## Outcome

A third `DeckBelief`, learned, sits beside the format floor and the EM
mixture: given what a viewer has proven about a closed opponent deck it
proposes complete legal decks and scores any deck's exact probability. A
committed report says whether it predicts held-out trophy decks better than
the mixture, whether training on real game snapshots beats training on
uniform reveals, and what each path cost in wall-clock time. No
playing-strength claim; the mixture stays the shippable belief if the
prediction is refuted.

## Done when

- `LearnedDeckBelief(completion, fmt)` passes every `DeckBelief` check the
  mixture passes: legal decks, determinism by seed, class sightings,
  `validate_deck`, `closed_flat_mc_scores` on a closed TLA root.
- On a four-card format, the completer's probabilities over every multiset of
  the residual sum to 1, and a sample's `log_probability` equals the scored
  value of that same deck.
- `experiments/reports/deck_belief.md` opens with the finding paragraph in a
  commit older than any held-out score, and reports uniform, trajectory, 1:1
  mix and EM (64) on all 873 held-out pools over K ∈ {0, 4, 8, 12, 16, 20, 28}
  for uniform reveals, heuristic closed games and w64 closed games, with the
  collection and training wall-clock beside them.
- `uv run python -m experiments.deck_belief demo --seed 7` prints a closed
  root's known cards, three decks per belief, per-action scores per belief and
  the open-decklist scores as the ceiling.
- `manabot/belief/deck_completion.py`, `protocol.py` and `deck_fit.py` import
  with Torch blocked. `PUBLIC_MODULES` is untouched.

## Demo

```
uv run etude train experiments/deck_belief.py        # the arms, local CPU
uv run python -m experiments.deck_belief score       # held-out tables → scores.json
uv run python -m experiments.deck_belief demo --seed 7
```

## Findings that shape the design

Kickoff probes ran in the parent checkout (`manabot.beee73-add-deckbelief-protocol`,
`9bd2d78c6`, debug engine) with `PYTHONPATH=. uv run --no-sync`.
Pass 1 installed this checkout's engine with `uv sync --locked --extra artifacts`.
No Rust change in this Task.

1. **The headline target is at risk.** A counts→next-card MLP with a per-card
   input (no semantic encoder, no sorted decoder) reaches **3.63** nats per
   draw at K = 12 on the 873 held-out decks, ordered along one random shuffle,
   against the mixture's 3.733. Full row, K = 0/4/8/12/16/20/28:
   3.72 / 3.67 / 3.65 / 3.63 / 3.61 / 3.60 / 3.56. It gets there in 15 s of
   CPU, overfits from epoch 10 (H = 512: validation 3.625 → 3.73 by epoch 70),
   and dropout 0.4 gives the same 3.63. That number is an upper bound on the
   report metric for that model (Jensen: the metric is the log of the mean
   density over orders). So: beating the mixture at every K is likely,
   **≤ 3.45 is not shown to be reachable, and the refutation line of 3.60 is
   close**. The data (7,073 fit decks) is the limit, not capacity. What the
   real model adds over the probe: token-shared card representations, an exact
   multiset probability, an explicit basic-land total (worth about 0.03 nats
   per draw by the 3.1-vs-1.5 land-count std) and weight decay. Pass 1 answers
   this on validation before anything else is built. The committed bar stays
   as the Task states it; a refuted prediction is a valid report.
2. **Trajectory collection is cheap and local.** 40 heuristic-vs-heuristic
   closed games on train pools: 646 ms per game on the debug engine, 248
   decisions per game, zero errors or step caps. `known_decklist(viewer)`
   costs 1.2 ms, so reading it at every decision is half the game's time; a
   viewer's evidence changes only 11 times per game (debug timing; the
   skip it suggested is dropped, R6). K over distinct evidence
   states: median 9, quartiles 4 and 14; 25% are K < 4 and 1.3% are K ≥ 28.
   Mean K by turn: 1.4 at turn 3, 3.4 at 5, 6.9 at 8, 11.3 at 12. So real-game
   K = 28 is thin (about 130 states over 436 held-out games) and is reported
   with its count.
3. **The card encoder is small and standalone.**
   `SemanticCardEncoder(catalog_tables("world", records=False,
   decision_memory=False), 64)` has 121,152 parameters. All 347 format cards
   map to a catalog row (`definition_rows[card_def_id + 1]`, none missing);
   programs are 45–773 tokens, mean 132, over a 1,502-token vocabulary.
   `catalog_programs(tokens, lengths, rows)` builds the packed input without a
   `Prepared` batch. One forward and backward over the 347 programs takes
   138 ms on CPU, so a scratch-encoder run of 3,000 steps is about 7 minutes.
   Everything trains on the laptop; rental cost is USD 0.
4. **The frozen w64 policy exists as one record.**
   `experiments/tla_trophies_kickstart.py` `TEACHER`:
   `tla_trophies_floor/tau-x2@40902` update 800 (0.824 against the heuristic),
   `r2://manabot/jobs/tla_trophies_floor/tau-x2@40902/out/policies/00000800-raw.safetensors`,
   SHA-256 `3456250f…2e26f`, 5.7 MB. It is both the frozen-encoder arm's
   source and the second behavior policy. Pass 1 admitted it as v11 and opened
   a closed root with the fitted frozen-encoder completer.
5. **Sort keys cannot come from Academy.** `managym.academy.card_faces.colors`
   is what the experiment file uses, and `manabot` never imports Academy.
   `card_definitions_json()` gives `mana_cost.cost` (seven counts) and
   `mana_cost.mana_value`; the order is built from those.
6. **Likelihood refuses sightings.** `residual_counts`
   (`manabot/belief/deck_belief.py:409`) raises when evidence carries class
   sightings or the format has a copy cap; the learned belief lifts only the
   cap refusal (R1). Real-game rows with a hidden
   foretold card (Sozin's Comet, about 0.1% of decks) are counted and left out
   of density; they stay in the feasibility readout.
7. **`sample_decks` is mixture-shaped.** Its sighting loop
   (`deck_belief.py:496`) updates component posteriors in place. The learned
   belief needs the same loop with a different predictive.
8. **Existing surface.** `experiments/deck_belief.py` has one command,
   `baselines`, with a smoke test (`tests/belief/test_deck_belief_demo.py`).
   `manabot/backends/torch/__init__.py` lists backend files in `_FILES`.
   `manabot/recipes/belief_sampler.py` is the precedent for a small tracked
   fit: `with track(clocks=[...], config=config) as run: … run.checkpoint(path, steps=n)`.

## Concept reviews

**Pre-implementation (b04573e43), settled.** R1 one host copy budget
(`capacities [B, C]`), R2 bind by definition key (hard to undo once Slice 3
reads v1), R3 Torch-free `deck_completion.py`, R4 sighting density
`log p_sightings + log P(r') − log(R'!/∏ r'_c!)`, R5 cached `E`, causal pick
state, soft next-card targets at 0.1, R6 `DeckSnapshot` rows read every
decision, R7 hybrid in the sort key, R8 w64 open check first. All built.

**Post-implementation (7584f7c0e), queued for Pass 5.** Verdict: capacities,
exact multiset mass, `draw_sightings`, `bind_program_tokens` and the report
are sound. Four leaks, each checked against the code and taken at the
recommended option (headless; marked for review):

- **C1 module vs checkpoint record (1a; hard to undo once Slice 3 calls
  `save_deck_completer`).** `DeckCompleter` holds `metadata` and
  `checkpoint_identity` (`backends/torch/deck_completion.py:126`); `.identity`
  serializes a checkpoint and raises without metadata, so tests fabricate
  `corpus_digest="a" * 64` (`tests/sim/test_closed_deck_search.py:139`,
  `tests/belief/test_deck_completer_torch.py:96`). `train(); eval()` on a
  rebound load changes identity; re-saving writes stale `keys`/`sort_keys`
  through unvalidated `model_copy`; `load_state_dict` leaves `embedding_cache`
  and identity stale. Fix: `save_deck_completer(completer, path, metadata)`
  validates metadata against the live axis and creates `path.parent`; a fresh
  model's identity hashes live weights, order and bound programs; an
  unmodified loaded checkpoint keeps `sha256(file bytes)` so the 12 published
  checkpoints keep bit-identical seeded streams; a `load_state_dict` hook
  clears the cache and identity. On-disk `deck-completer/v1` unchanged.
  Passed over: mutable `model.metadata` plus a fallback hash (1b), a separate
  `LoadedDeckCompleter` wrapper.
- **C2 batched scoring on the protocol (2a).** `ScorableDeckBelief` declares
  only scalar `log_probability`, so `experiments/deck_belief_scores.py:88`
  branches on `isinstance(belief, LearnedDeckBelief)`. Add
  `log_probabilities(rows)` to the protocol for Format, Mixture and Learned
  beliefs, delete the branch, and return 0.0 when `remaining_main == 0` even
  with class sightings (matching `residual_counts`, `deck_belief.py:432`).
- **C3 one collection policy (3a).** `collect_deck_snapshots`
  (`belief/deck_data.py:84`) takes XOR-guarded `players` and `batch_policy`.
  Keep one `policy(observations) -> actions` with `batch_size=1`, delete
  `DeckSnapshotPlayer`, check `target_seats` before `known_decklist`, validate
  strictly increasing `root_bands` and drop K below the first band (today
  `bisect_right - 1` stores band −1), and exclude `inspect` time from
  `seconds` (removes the subtraction at `experiments/deck_belief.py:584`).
- **C4 one basics owner (4a).** Store frozen `basics` on `DeckAxis` and drop
  the four re-slicing sites; `DeckCompleter(max_basics=None)` defaults to
  `fmt.min_cards` (today 40 at `deck_completion.py:84` and `:457`, which
  assigns −inf to a legal 60-card Constructed deck with more basics).

Deferred: the shared printed-colour helper (below).

## Design

### Belief and container — `manabot/belief/deck_completion.py` (Torch-free)

`DeckCompletion` protocol: a fitted completer on a format's card axis.

- `identity: str`, `keys: tuple[str, ...]`, `basics: np.ndarray` (one owner of
  the basic/non-basic split).
- `sample(known, remaining, capacities, *, seed) -> (picks [B, C], log_multiset [B])`.
- `log_probability(known, residual, capacities) -> [B]`: exact log multiset mass.
- `next_card(known, capacities) -> [B, C]`.

`LearnedDeckBelief(completion, fmt, sideboard=pad_sideboard)` owns evidence
encoding, capacities, virtual sightings, the sideboard, `validate_deck` and
the density space (R4). `log_probability` scores capped formats; it still
raises on evidence with class sightings. It refuses evidence of another
format at call time. Identity: completion identity, format identity,
sideboard fill. The module also holds the sort order and the `deck-completer/v1`
safetensors reader/writer and metadata inspection.

The sighting loop in `deck_belief.py` becomes one shared function taking a
predictive callback; `sample_decks` and `LearnedDeckBelief` both call it, and
the mixture's 240 seeded proposals stay bit-identical.

### Model — `manabot/backends/torch/deck_completion.py`

`DeckCompleter(nn.Module)`, `H = 64`; no per-card parameter (scores are
`query · E_c`, `E` from `SemanticCardEncoder` over the catalog rows).

- **Order.** Non-basics by (WUBRG mask from cost + hybrid + `color_override`,
  mana value, key). Stored in the checkpoint; an unseen format card is encoded
  from its program and inserted by its sort key.
- **Context.** Attention pool over known `(E_c, count)`; causal running state
  over picks; scalars (main size, K, slots left, known basics, basics left,
  stage).
- **Stage 1.** `b ∈ [max(0, R − nonbasic_cap), min(R, basic_cap, max_basics)]`.
- **Stage 2.** `R − b` non-basics at or after the last pick, offered only when
  `suffix_sum(cap_rem)[i] ≥ slots_left`. One sequence per multiset.
- **Stage 3.** basics in key order, each in `[max(0, left − later_cap), min(left, cap_rem)]`.
- **Next card.** Known-only context, soft targets, weight 0.1.

Checkpoint: decoder, encoder GRU and bound token table (the frozen arm stores
the w64 encoder weights, so unseen cards still encode), metadata (ordered keys,
basics, training format identity, corpus digest, H, `max_basics`, encoder
arm, data path, seed, fit metrics). `deck_completion` and
`deck_completion_fit` join the Torch backend's `_FILES`.

### Fit — `manabot/backends/torch/deck_completion_fit.py`

`fit_deck_completer(examples, validation, *, encoder, steps, batch_size,
learning_rate, weight_decay, dropout, seed, check) -> DeckCompleterFit`, a
visible loop. Loss: exact stage NLL per residual card + 0.1 × next-card soft
cross-entropy. AdamW; keep the best validation step. `encoder`: `"scratch"`
or the frozen w64 encoder. Example sources `(rng, count) -> batch`: uniform
(K uniform on 0..N, fresh each step), snapshot (stored state, true deck),
mix (half each). Same step count for every arm. Each arm validates on its own
path and on uniform reveals; selection uses its own path.

### Data — `manabot/belief/deck_data.py`

- `validation_ids(pool_ids, fraction=0.1)`: `held_out_ids`' salted ranking,
  own salt, train pools only.
- `DeckSnapshot(target_pool_id, viewer_pool_id, seed, viewer_seat, turn,
  known_main, known_sideboard, hidden_exile)`; the true deck is looked up by
  pool id.
- `collect_deck_snapshots(pairs, players, *, seed, check)`: plays each pair
  once, reads `known_decklist` at every decision, keeps distinct states,
  returns wall-clock seconds. Pairs are drawn inside one split.

### Experiment — `experiments/deck_belief.py`

| Command | Does |
| --- | --- |
| `baselines` | unchanged output, through the shared scoring function |
| `collect` | heuristic games on fit and validation pools → `experiments/data/deck_belief/snapshots.jsonl.gz` + timing sidecar |
| `score` | every arm on the three held-out surfaces → `scores.json` |
| `demo --seed N` | closed root readout with the open ceiling |

`training_jobs()`: `uniform`, `trajectory`, `mix` (scratch) and
`uniform-frozen` (w64 encoder), seeds 0–2, CPU, `max_usd` 1 each under the
USD 10 cap; the snapshot file and `TEACHER` are declared Etude inputs as in
`experiments/tla_trophies.py`. `train(config)` resolves the Torch backend,
fits under `track`, logs validation curves and fit seconds, checkpoints.
Checkpoints, snapshots and `scores.json` are published with
`manabot.data publish`, left untracked.

**Behavior policies.** Native heuristic (`managym.Heuristic(max_actions=64)`)
both seats for training and surface (b); frozen w64 (finding 4) both seats
for surface (c), same pairs and seeds.

**Held-out surfaces.** (a) prefixes of `baselines`' seed-0 shuffle (mixture
reproduces 3.733 at K = 12). (b), (c) closed games over the 873 held-out pools
(R6), replayed in `score`; every distinct state scored by every arm, bucketed
[K, next K) with counts. Feasibility: 16 decks per arm at up to four states
per game through `hypothesized_worlds`, counting infeasible and exhausted.

**Metrics.** Nats per draw and total multiset NLL per arm, surface and K,
paired bootstrap over pools for learned − mixture. 128 samples per root at
K ∈ {0, 12}, seed 0 of each arm: inclusion ECE and Brier overall and on 20
named cards; rank histograms and 80% coverage for basics total, colour pair,
mean mana value, creature count. Committed coverage claim: basics at K = 12.
Collection seconds, fit seconds and USD per arm side by side.

**Finding paragraph**, committed in `experiments/reports/deck_belief.md`
before `score` first runs on held-out pools:

> **Question.** Does a learned conditional completer predict held-out trophy
> decks better than a 64-archetype mixture, given the cards a viewer has seen,
> and does training on real game snapshots beat training on uniform reveals?
> **Prediction.** At 12 known cards on uniform reveals the completer scores at
> most 3.45 nats per draw against the mixture's 3.74, and its 80% interval for
> basic-land total covers 75–85% of held-out decks. **Refuted if** it scores
> above 3.60, or worse than the mixture at K = 0. **Cost cap.** USD 10.

### Absent and error states

| State | Result |
| --- | --- |
| Checkpoint trained on another format | bound by definition key; training identity kept as provenance |
| Evidence for another format | `ValueError` at call time |
| Format card absent from the checkpoint | encoded from its program, inserted by sort key |
| Evidence with class sightings, in `log_probability` | `ValueError` |
| Format cannot fill the main deck | `ValueError`, as the mixture raises |
| K = N | every sample is the known main; log probability 0.0 |
| No published checkpoint or snapshot file | CLI error naming the `manabot.data fetch` command |
| w64 policy fails to open (checked in Pass 1) | surface (c) and the frozen arm fall back: native `random` policy, scratch only; report says so |
| Game error or step cap in collection | dropped, counted in the sidecar |

## Choices made for review

- **Heuristic trains, w64 tests the shift.** Passed over: 7,000 w64 games to
  train on.
- **Etude training jobs, run locally.** Passed over: a bare `fit` command.
- **Encoder arm on the uniform path only.** Passed over: the 3 × 2 grid.
- **20 named cards hand-picked** from the train split before scoring.
- **Real-game K bucketed**; **128 samples at K ∈ {0, 12}**; **`baselines` stays**.
- **Post-implementation options 1a–4a** (C1–C4), passed-over options above.
- **Review options 1a–5a** (R1–R6). Passed over: the step callback with
  capped refusal (1b), strict `format_identity` pinning (2b — the only one
  hard to undo once Slice 3 reads v1), the split across `protocol.py` /
  `deck_fit.py` (3b), weight-1.0 one-hot next-card loss (4b), the
  visible-card skip and 872/873 pools (5b).

## Tests

- `tests/belief/test_deck_completion.py` (Torch-free, fake `DeckCompletion`):
  capacities from main + sideboard + sightings, off-format `remaining`,
  sighting density (R4), sideboard, wrong-format evidence refusal, key
  rebinding with a reordered axis, determinism, K = N, mixture proposals
  unchanged.
- `tests/belief/test_deck_completer_torch.py`: enumeration sums to 1 on a
  four-card format, also under a cap and with `include_basics=False`; sample
  log probability equals scored; no dead end under a cap; checkpoint round
  trip with a reordered axis, an inserted card (`definition_ref` remap) and an
  unseen card; planted-archetype fit beats the unigram in seconds.
- `tests/belief/test_deck_snapshots.py`: both seats in one split, known ⊆
  true deck, sideboard kept, same seed same states.
- `tests/belief/test_deck_belief_demo.py`: `score` and `demo` on the tiny corpus.
- `tests/test_package_boundaries.py`: `deck_completion.py`, `protocol.py` and
  `deck_fit.py` import Torch-blocked; no library module imports `manabot.backends`.

Checks before publishing: those files, `tests/sim/test_closed_deck_search.py`,
`tests/test_public_api_contract.py`, `uv run python scripts/public_api.py check`,
`tests/infra/test_experiment_data_untracked.py`.

## Exclusions

Closed mode in `LocalUpdateTeacher`, receipts and admission (Slice 3); any
playing-strength claim; a learned sideboard; a Constructed model claim;
behavioural evidence; a learned hand belief over hypothesized decks;
`Env.hidden_slot_classes`; any Rust change.

## What goes

`sample_decks`' inline sighting loop and `baselines`' scoring loop each move
into one shared function. The token-binding core moves out of
`manabot/policy/binding.py` into the shared helper both call.
`scratch/qa.html`, `qa.page.html` and `tour.yaml` are MTG-524's (already gone).

## Docs

Drafted in place before implementation (read these during implementation so API
names and CLI behavior match what shipped docs promise):

- `manabot/README.md` (`## Closed-decklist beliefs and search`, `### Learned deck-completion belief`, `### Evidence, protocols, and limits`, `### Training and simulation ownership`)
- `manabot/backends/README.md` (`## Layout`, `### Inspection and belief`, `## The torch backend`)
- `experiments/README.md` (`## Etude experiment files`, `### Closed-decklist belief experiment`)
- `README.md` (`## Beside the loop` — one-line mention of `LearnedDeckBelief`)

- `score` and `demo` prefer manifest-verified installed checkpoints and otherwise
  admit the corresponding local Etude receipts.
- `demo --seed 7` displays seed 0 of all four learned arms beside Uniform,
  EM (64), and the open-decklist ceiling.
- **Checkpoint API names settled by the docs.** `read_deck_completer_metadata(path)`
  in `manabot.belief.deck_completion` (Torch-free), and
  `load_deck_completer(path, fmt)` / `save_deck_completer(completer, path)` in
  `manabot.backends.torch.deck_completion`.

## Deferred findings

- **Shared printed-colour helper in `managym`** (outside Academy) imported by
  `managym.academy.card_faces` and `manabot.belief.deck_completion`, about 30
  lines plus a boundary test. Keeps hybrid/indicator rules from drifting.
  This Task reads `color_override`, `cost` and `hybrid` locally instead.

## Passes

1. **Uniform model and fit.** `ff0f7c2e3`. w64 opens; short fits trail EM on validation.
2. **Snapshots and training.** `7d95be3d1`; 97,872 snapshots, 12 checkpoints verified.
3. **Report.** `6c9198b72`. 873 pools on all three surfaces; EM (64) won all 21 surface × K cells.
4. **Demo and docs.** `050a693b8`. `demo --seed 7` ran all four seed-0 checkpoints, 18 proposals, 24 rollouts per comparison, zero capped; three CLI tests passed.
5. **Concept fixes C1–C4 (next).** Delivers the four fixes above in one pass,
   with tests that fail on the old code: fresh `DeckCompleter` in
   `LearnedDeckBelief` without metadata; `train(); eval()` keeps a loaded
   identity; re-save after rebinding reloads; `load_state_dict` refreshes the
   cache; `log_probabilities` on all three beliefs with the `remaining_main == 0`
   sighting row; `root_bands=(4, 12, 20)` keeps no K = 0 root; a 60-card
   format with more than 40 basics scores finitely. Teaches whether the
   published checkpoints still load with the same identity: verify one seed-0
   checkpoint's `identity` equals its file SHA-256 and rerun `demo --seed 7`
   (or its CLI tests) and `tests/sim/test_closed_deck_search.py`. Update
   `manabot/README.md` and `manabot/backends/README.md` where they name
   `save_deck_completer` or `collect_deck_snapshots` signatures. No rescore:
   scores and checkpoints must not move.

### Uniform fit results

Corpus SHA-256 `fcf307a506405682936f8310f6eb1059cba23c2ee2ff947e6b137af449004ecb`.
Seed 0, 7,073 fit pools, 786 validation pools, 64 decks per update and two
CPU threads. Selection pooled K = 0 and K = 12. Nats per ordered draw:

| Fit | Steps | Dropout | Weight decay | K = 0 | K = 12 | Fit seconds |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| EM (64) | 80 | | | 3.780 | 3.703 | |
| Scratch | 450 | 0.15 | 0.01 | 4.277 | 4.219 | 123.3 |
| Scratch | 450 | 0.05 | 0.03 | 4.273 | 4.215 | 116.7 |
| Frozen w64 | 1,500 | 0.05 | 0.03 | 4.952 | 4.823 | 12.0 |
| Scratch with EM context | 450 | 0.05 | 0.03 | 4.311 | 4.203 | 62.0 |

The EM context probe added four times the posterior-weighted card embedding
mean to the known-card pool. It improved K = 12 by 0.012 and worsened the
pooled validation loss. Keep the four planned arms and the original held-out
prediction. Scratch validation was still improving at step 450. Use the
planned full training budget before interpreting the held-out comparison.

The frozen checkpoint went through save, load and closed TLA search with three
feasible decks, 24 completed rollouts and zero exhausted worlds. The shared
sighting loop reproduced 240 seeded mixture decks and their densities exactly.
The admitted teacher is cached at `.runs/deck-completion/teacher.safetensors`.

### Snapshot collection

`experiments/data/deck_belief/collection.json` records 87,862 fit states in
284.7 s and 10,010 validation states in 32.4 s. All 7,859 train pools appear as
targets. Across 3,930 release-engine games there were zero errors, caps or
hidden-exile states. The JSONL gzip SHA-256 is
`adb01a9e48538a6cf4016acbdbe7966e75e62b8437b81de35914e0a61ef22680`.
Every saved main and sideboard count is a subset of the target's true deck.
There are 55 fully revealed states and 3,751 with K ≥ 28 (3.8%).
In a timed rerun of the first 40 games, `known_decklist` took 2.885 s of the
3.375 s total across 11,873 decisions (243 µs per call).

### Fitted checkpoints

Etude finished all 12 runs on source `7d95be3d1`, for USD 0. Their addresses
are `deck-belief/{uniform,trajectory,mix,uniform-frozen}@{0,1,2}`. Local run
folders are under `~/.etude/track/deck-belief/`; each has a verified
`checkpoints/deck-completer.steps-3000.json` record pointing to
`out/deck-completer.safetensors`. The checkpoint header has the exact
validation nats, selected update and fit seconds for the report.

On the common uniform validation set pooled across K = 0 and 12, all
scratch runs scored 3.870–3.902 nats per draw and the frozen runs scored
4.809–4.821. Scratch fits took 531–560 s with concurrent local jobs, and the
frozen fits took 26.5–26.9 s. Seed 0 of every arm loaded and completed all 24
closed-root rollouts with no infeasible, exhausted or capped worlds.
The [held-out report](../experiments/reports/deck_belief.md) compares these fits.
