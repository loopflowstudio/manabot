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
- `manabot/belief/protocol.py` and `deck_fit.py` still import with Torch
  blocked. `PUBLIC_MODULES` is untouched.

## Demo

```
uv run etude train experiments/deck_belief.py        # the arms, local CPU
uv run python -m experiments.deck_belief score       # held-out tables → scores.json
uv run python -m experiments.deck_belief demo --seed 7
```

## Findings that shape the design

Probes ran in the parent checkout (`manabot.beee73-add-deckbelief-protocol`,
`9bd2d78c6`, debug engine) with `PYTHONPATH=. uv run --no-sync`; scripts were
throwaway. This checkout has no `.venv` and no extension: build first (root
`maturin build --release`, CLAUDE.md "Commands"). No Rust change in this Task.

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
   viewer's evidence changes only 11 times per game. K over distinct evidence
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
   source and the second behavior policy. **Not verified:** that it opens on
   this branch after #612. That is the first check of pass 3.
5. **Sort keys cannot come from Academy.** `managym.academy.card_faces.colors`
   is what the experiment file uses, and `manabot` never imports Academy.
   `card_definitions_json()` gives `mana_cost.cost` (seven counts) and
   `mana_cost.mana_value`; the order is built from those.
6. **Likelihood refuses sightings.** `residual_counts`
   (`manabot/belief/deck_belief.py:409`) raises when evidence carries class
   sightings or the format has a copy cap. Real-game rows with a hidden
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

## Design

### Protocol and wrapper (Torch-free)

`manabot/belief/protocol.py` gains `DeckCompletion`: a fitted completer as
arrays on a format's card axis.

- `identity: str` and `keys: tuple[str, ...]` (definition keys in its order).
- `sample(known, sizes, available, *, seed) -> (picks [B, C], log_multiset [B])`.
  `available` is the host's mask callback over `fmt.available`; the format is
  the authority at sampling time.
- `log_probability(known, residual, sizes) -> [B]`: exact log multiset mass.
- `next_card(known, sizes) -> [B, C]`: probabilities of the next revealed card.

`LearnedDeckBelief(completion, fmt, sideboard=pad_sideboard)` in
`manabot/belief/deck_fit.py` owns evidence encoding, virtual sightings, the
sideboard, `validate_deck` and the density space: it returns
`log P(multiset) − log(R!/∏ r_c!)` from both `sample` and `log_probability`,
the contract `ScorableDeckBelief` already states. Identity is the completion's
identity, the format identity and the sideboard fill.

The sighting loop in `deck_belief.py` becomes one shared function taking a
predictive callback; `sample_decks` and `LearnedDeckBelief` both call it, and
the mixture's proposals stay bit-identical (240 seeded proposals, the check
MTG-524's compress pass used).

### Model — `manabot/backends/torch/deck_completion.py`

`DeckCompleter(nn.Module)`, `H = 64`.

- **Cards.** `E [C, H]` from `SemanticCardEncoder` over the format's catalog
  rows. No per-card parameter anywhere: card scores are `query · E_c`.
- **Order.** Non-basics sort by (cost colours as a WUBRG bitmask with
  `color_override` applied, mana value, definition key). Lands and other
  colourless cards share mask 0. The checkpoint stores the keys in this order,
  so the order is data, not a rule re-derived at load.
- **Context.** Two attention pools over `(E_c, count)`, one for known cards
  and one for picks so far, plus scalars: main size, K, slots left, known
  basics, basics still to place, stage.
- **Stage 1.** `b ~ Cat(0..R)`: one head over 0..60 masked to `≤ R`.
- **Stage 2.** `R − b` steps over non-basics at or after the previous pick
  with a copy left, repeats allowed. With a copy cap, a card is offered only
  if the copies available from it onward cover the slots left, so a sorted
  sequence never dead-ends. One sequence per multiset.
- **Stage 3.** `b` split over the format's basics in key order by a chain of
  `Cat(0..left)`; the last is forced.
- **Next card.** A head on the known-only context, trained on one uniformly
  drawn residual card per example.

Teacher forcing computes every step of a deck in one forward. Training builds
the stage-2 mask on-device from `fmt.cards`, `fmt.unlimited` and
`fmt.max_copies`; a test checks it against `fmt.available` on random decks
for `Limited` and `Constructed`.

**Checkpoint.** safetensors, format `deck-completer/v1`: decoder arrays, GRU
arrays, token-embedding rows bound by `(kind, value)` token pair (a token the
checkpoint lacks reads the zero row), and metadata: ordered keys, format
identity, corpus digest, hidden size, encoder arm, data path, seed, fit
metrics. It reuses the shared policy reader's token binding and
`manabot.belief.checkpoint.validate_parameters`; it adds no second binder.
`deck_completion` joins the Torch backend's `_FILES`.

### Fit — `manabot/backends/torch/deck_completion_fit.py`

`fit_deck_completer(examples, validation, *, encoder, steps, batch_size,
learning_rate, weight_decay, dropout, seed, check) -> DeckCompleterFit`. It is
a function with a visible loop. Loss: mean exact stage NLL per residual card
plus next-card cross-entropy. AdamW; the kept weights are the best validation
step. `encoder` is `"scratch"` or a frozen definition table read from the w64
policy.

An example source is a callable `(rng, count) -> (known, residual)` batch:

- **Uniform.** K uniform on 0..N, K cards without replacement, fresh each step.
- **Trajectory.** A stored evidence state drawn uniformly, with its true deck.
- **Mix.** Half of each batch from each.

All arms take the same number of steps, so the time comparison isolates
collection. Each arm validates on its own path's validation rows and on
uniform reveals; selection uses its own path.

### Data — `manabot/belief/deck_data.py`

- `validation_ids(pool_ids, fraction=0.1)`: the salted ranking
  `manabot.pools.held_out_ids` uses, with its own salt, over train pools only.
- `DeckTrajectory(pool_id, opponent_pool_id, seed, seat, turn, known_main,
  hidden_exile)`: one distinct evidence state. The true deck is looked up by
  pool id, so the file holds no decklists.
- `collect_deck_trajectories(pairs, players, *, seed, check)`: plays each
  closed pair once, reads `known_decklist` only when the viewer's evidence can
  have changed, and returns states with wall-clock seconds. Pools are paired
  inside one split by a seeded shuffle.

### Experiment — `experiments/deck_belief.py`

| Command | Does |
| --- | --- |
| `baselines` | unchanged output, now through the shared scoring function |
| `collect` | heuristic games on fit and validation pools → `experiments/data/deck_belief/trajectories.jsonl.gz` and a timing sidecar |
| `score` | every arm on the three held-out surfaces → `scores.json` |
| `demo --seed N` | the closed root readout with the open ceiling |

`training_jobs()` declares the arms for `etude train`: `uniform`,
`trajectory`, `mix` (scratch encoder) and `uniform-frozen` (w64 encoder),
seeds 0–2 each, CPU, `max_usd` 1 each under the USD 10 cap. `train(config)`
resolves the Torch backend, fits under `track`, logs validation curves and
fit seconds, and checkpoints the artifact. The report cites the commit and
the Etude run IDs. Selected checkpoints, the trajectory file and `scores.json`
are published with `manabot.data publish` and left untracked.

**Behavior policies.** Trajectory training and surface (b) use the native
heuristic (`managym.Heuristic(max_actions=64)`, the trophy `HEURISTIC`) on
both seats. Surface (c) is the frozen w64 policy of finding 4 on both seats,
over the same 436 held-out pairs and seeds.

**Held-out surfaces.**

- (a) Uniform reveals: prefixes of the seed-0 shuffle `baselines` already
  uses, so the mixture row reproduces 3.733 at K = 12.
- (b), (c) Closed games: 436 held-out pairs, replayed inside `score` because
  feasibility needs the live engine. Every distinct evidence state is scored
  by every arm; rows are reported in buckets [K, next K) with counts.
  Feasibility: 16 decks per arm at up to four states per game through
  `hypothesized_worlds`, counting infeasible and exhausted.

**Metrics.** Nats per draw and total multiset NLL per arm, surface and K, with
a paired bootstrap over pools for learned minus mixture. From 128 samples per
root at K ∈ {0, 12} for seed 0 of each arm: inclusion ECE and Brier overall
and on 20 named cards; rank histograms and 80% interval coverage for basics
total, colour pair, mean mana value and creature count. The committed
coverage claim is basics total at K = 12. Collection seconds, fit seconds and
USD per arm, side by side.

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
| Checkpoint for another format identity | `ValueError` at `LearnedDeckBelief` construction |
| Format card absent from the checkpoint's keys | encoded from its program; appended in order by its sort key |
| Evidence with sightings or a copy cap, in `log_probability` | `ValueError` (unchanged from 2A) |
| Format cannot fill the main deck | `ValueError`, as the mixture raises |
| K = N | every sample is the known main; log probability 0.0 |
| No published checkpoint or trajectory file | CLI error naming the `manabot.data fetch` command |
| w64 policy fails to open | surface (c) falls back to the native `random` policy; the report says so |
| Game error or step cap in collection | the game is dropped and counted in the sidecar |

## Choices made for review

- **Heuristic trains, w64 tests the shift.** The heuristic is native,
  Torch-free and 0.65 s per game. Passed over: collecting 7,000 games of w64
  inference to train on, with the heuristic as the held-out policy.
- **Etude training jobs, run locally.** A finding freezes on a commit and an
  Etude run ID, and Etude records wall-clock per run. Passed over: a bare
  `fit` command.
- **Encoder arm chosen on the uniform path only** (`uniform` against
  `uniform-frozen`); trajectory and mix use the scratch encoder. Passed over:
  the full 3 × 2 grid.
- **The 20 named removal spells and bombs are a hand-picked list** committed
  in the experiment file from the train split's most-played non-basics, before
  scoring. Card definitions carry no rarity or removal tag.
- **Real-game K is bucketed**, not matched exactly.
- **Sampling metrics use 128 samples at K ∈ {0, 12}**, not the design's 256 at
  {0, 8, 16}: K = 12 is where the committed coverage claim sits.
- **`baselines` stays** as the Torch-free command.

## Tests

- `tests/belief/test_deck_completion.py` (Torch-free, a fake `DeckCompletion`):
  multiset-to-ordered conversion, sightings, sideboard, wrong-format refusal,
  determinism, K = N, mixture proposals unchanged by the shared sighting loop.
- `tests/belief/test_deck_completer_torch.py`: probabilities sum to 1 by
  enumeration; sample log probability equals scored; training mask equals
  `fmt.available` for `Limited` and `Constructed`; no four-of exceeded and no
  dead end under a cap; checkpoint round trip with a reordered axis and an
  unseen card; a planted-archetype fit beats the unigram in seconds.
- `tests/belief/test_deck_trajectories.py`: both seats in one split, known ⊆
  true deck, same seed gives the same states.
- `tests/belief/test_deck_belief_demo.py`: `score` and `demo` on the tiny
  corpus with a tiny fitted checkpoint.
- `tests/test_package_boundaries.py`: the new library modules never import
  `manabot.backends`; `protocol.py` and `deck_fit.py` stay Torch-blocked.

Checks before publishing: those files, `tests/sim/test_closed_deck_search.py`,
`tests/test_public_api_contract.py`, `uv run python scripts/public_api.py check`,
`tests/infra/test_experiment_data_untracked.py`.

## Exclusions

Closed mode in `LocalUpdateTeacher`, receipts and admission (Slice 3); any
playing-strength claim; a learned sideboard; a Constructed model claim;
behavioural evidence (turn, draws, missed land drops); a learned hand belief
over hypothesized decks; `Env.hidden_slot_classes`; any Rust change.

## What goes

Nothing is deleted outright. `sample_decks`' inline sighting loop and the
scoring loop inside `baselines` each move into the one function both callers
share. `scratch/qa.html`, `qa.page.html` and `tour.yaml` are MTG-524's and are
not carried forward.

## Docs

`manabot/README.md` (`## Closed-decklist beliefs and search`: the learned
belief and its checkpoint), `manabot/backends/README.md` (the new backend
file), `experiments/README.md` (the commands).

## Passes

1. **The model, on uniform reveals — the pass that can prove the plan wrong.**
   Protocol, wrapper, shared sighting loop, `DeckCompleter`, fit, checkpoint
   and their tests; then one scratch-encoder fit on the fit split. It shows
   validation nats per draw at K = 0 and K = 12 against the mixture on the
   same validation decks. Above 3.60 at K = 12, the levers in order: weight
   decay and dropout, the frozen encoder, the mixture posterior as a context
   feature. The Task's bar does not move either way.
2. **Trajectories.** `validation_ids`, collection, the trajectory and mix
   sources, `training_jobs()`, `collect`; run collection and all arms.
3. **Report.** Open the w64 policy first. Commit the finding paragraph, then
   `score` on the three surfaces, publish the data, write the report.
4. **Demo and docs.** `demo --seed 7` with the open ceiling, the README
   sections, the smoke tests.
