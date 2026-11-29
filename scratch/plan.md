# MTG-524 — DeckBelief protocol, EM archetype mixture, closed flat-MC plumbing

Slice 2A of closed-decklist search. Design source:
`/Users/jack/src/manabot.sampling/scratch/plan.md` (Task 2A) and
`slice2-fable.md` beside it. This plan keeps that design and records what the
probes below changed or pinned down.

## Outcome

A search caller in a closed-decklist game can ask "what do my actions score
against the decks this opponent could be playing": one function reads the
viewer's evidence, a belief proposes complete legal decks, the engine deals
each on an isolated branch, and flat Monte Carlo returns one weighted score per
offered action. Two beliefs ship, both NumPy only: a format-uniform floor and
an EM archetype mixture with an exact posterior. No playing-strength claim.

## Done when

- `closed_flat_mc_scores` returns one finite score per offered action on a
  closed TLA root, for both beliefs, and the same seed gives the same
  `DeckBatch` and the same scores.
- Two real games whose hidden opponent decks differ, but which agree on
  everything the viewer saw, give identical evidence digest, batch and scores.
- A hidden foretold card no longer empties the support: the Sozin's Comet
  fixture materializes every sample with class sightings and raises
  `EmptyDeckSupport` when they are stripped from the evidence.
- The mixture fitted on the trophy train split scores about 3.73 nats per draw
  at 12 known cards on held-out decks (format floor 5.85, `components=1` 4.55).
- `manabot/belief/deck_*.py` and `manabot/sim/search/deck_worlds.py` import
  with Torch blocked. `PUBLIC_MODULES`, `LocalUpdateTeacher`, open-search
  receipts and `local_search_source_sha256()` inputs are untouched.

## Demo

```
uv run python -m pytest tests/belief/test_deck_belief.py tests/belief/test_deck_mixture.py tests/sim/test_closed_deck_search.py -q
uv run python -m experiments.deck_belief baselines
```

The second prints held-out nats per draw for the format floor, `components=1`
and `components=64` at K ∈ {0, 4, 8, 12, 16, 20, 28}, then one closed root:
known cards, three sampled decks per belief (land count, colours) and the
per-action scores with ESS and feasibility counts. The full run uses the
trophy corpus (`experiments.tla_trophies.corpus_path()`). The command's smoke
test writes its own tiny corpus.

**Choice made for review:** `experiments/deck_belief.py` is not in the Task's
three scope items. It is added, with only the `baselines` command, because
tests alone do not show the incumbent's number and Task 2B builds its training
and report in that same file. Passed over: tests only, or a `main` inside
`manabot/belief/` that 2B would then duplicate.

## Findings that shape the design

Probes ran against the cp313 extension in
`manabot.mtg-515-add-constructed-and` (has both #647 and #646); scripts were
throwaway.

1. **Base.** The checkout was one commit behind #646; `lf sync` moved it to
   `68efe8197`. This checkout has no `.venv` and no extension: build first
   (root `maturin build`, CLAUDE.md "Commands"). No Rust changes in this Task.
2. **Card axis.** `managym.format` arrays are indexed by `card_def_id`
   (1,209 rows). `json.loads(card_definitions_json())[i]["name"]` and
   `catalog_tokens()["keys"][i]` give name and key per row. Over
   `Limited.of_boosters(["tla"])` (347 cards, already including the TLE bonus
   sheet; `of_boosters(["tla", "tle"])` raises) names are unique and every row
   has a key. So a belief works on the format's own columns
   (`np.flatnonzero(fmt.cards)`), names map to columns only inside the format,
   and anything else a viewer has seen is `off_format`.
3. **`available` rejects what evidence can contain.** It raises `ValueError`
   for an off-format card (`not legal in this format`), for a count above
   `max_copies`, and for a deck above `max_cards`. So the mask input is
   `known_main + known_sideboard + picks` with off-format names removed and
   counts clamped to the copy limit, and `max_cards` is
   `main_size + sideboard_size` less what was removed. The removed cards stay
   in the sampled deck. `available` on 64 rows × 40 steps costs 12 ms.
4. **Constructed.** `Constructed.of_sets(["tla"])`: 286 cards, 5 unlimited
   basics, `max_copies=4`, `max_sideboard=15`. A card at four copies offers 0.
   The engine's `sideboard_size` is a fact and wins over `max_sideboard`.
5. **Staleness.** `PhysicalHandSampler.prepare`
   (`manabot/sim/search/sampling.py:84`) is the check to copy: revision,
   viewer state hash and schema of `semantic_observation_json(viewer)` against
   `ViewerHistory`. `KnownDecklist.to_dict()` carries the same
   `source_observation`, and `hypothesize_decklist` rejects a stale one, so
   `known_json` rebuilt with `KnownDecklist.from_dict` fails in the engine if
   the batch outlives its root.
6. **Hidden foretold slots are not marked in the viewer's observation.**
   `opponent_cards` omits the card and no field says "foretold"; only
   `opponent.zone_counts[exile]` exceeds the opponent exile cards the viewer
   can see. `deck_evidence` reads that difference as the foretold count.
   Bearers are definitions with a `{"Foretell": …}` entry in `statics` (one in
   the world: Sozin's Comet). The engine's feasibility rule
   (`managym/src/known_decklist.rs:255`) is unseen bearer copies ≥ foretold
   slots. **Limit:** a hidden face-down exile card that was not foretold is
   counted too; one card in the world makes those (`managym/cards/src/hob.rs`
   `face_down: true`), none in TLA. The exact owner is the tracked follow-up
   `Env.hidden_slot_classes(viewer)`.
7. **Zero leakage is testable from Python.** `{Mountain: 40}` against
   `{Mountain: 24, Swamp: 16}` on the same seed: on 13 of 40 seeds the viewer
   saw the same two cards, and on all 13 the revision, viewer state hash,
   `known_decklist`, branch `hidden_hand_constraints_json` and flat-MC scores
   were identical. A branch cannot stand in as the second truth:
   re-hypothesizing one raises `already-hypothesized`.
8. **Cost.** `hypothesize_decklist` 0.27 ms; `flat_mc_scores(1, 4, …)` on the
   branch 15 ms. One hand per deck is the right default; nothing needs
   batching.
9. **The incumbent's numbers reproduce.** EM on 7,859 train mains, held-out
   873, uniform reveals: `components=64` 3.80 / 3.73 / 3.75 nats per draw at
   K = 0 / 12 / 28; `components=1` 4.55; uniform 5.85. The fit takes 0.26 s,
   so no fitted artifact is committed and tests fit small synthetic corpora.
   Train main sizes are 40–48 plus one 60.

10. **`known_main` includes seen history** (corrected by the second concept
    review). `KnownDecklist::from_evidence` (`managym/src/known_decklist.rs:349`)
    starts from the monotone `seen.main` ledger and takes the max with current
    `exact + unlocated`; `VisibleDeck::rewrite` (`:251-266`) subtracts only the
    current copies before counting free bearers. So drawing `hidden_exile`
    bearers on top of `known_main` matches the engine while every known bearer
    is still located, but a bearer seen earlier, hidden again and then foretold
    forces a phantom extra copy: a true 1-copy deck gets zero support. Python
    cannot read the current located count exactly; the fix is the deferred
    engine surface below. Documented as a limit, not patched in Python.

## Design

### `manabot/belief/deck_belief.py`

- `DeckFormat` (Protocol): `cards`, `unlimited`, `basics`, `min_cards`,
  `max_copies`, `max_sideboard`, `available(decks, max_cards)`,
  `issues(deck)`; satisfied by `Limited(cards=…)` and `Constructed`.
- Card axis built once per format: columns, names, keys, `format_identity`
  (keys, `unlimited`, `min_cards`, `max_copies`, `max_sideboard`).
- `ClassSighting(kind="foretold", cards, count)`; `DeckBinding(viewer,
  history_identity, known_json)`; `DeckEvidence(format_identity, main_size,
  sideboard_size, known_main, known_sideboard, class_sightings, binding)` with
  `.digest` over every field (`off_format` removed in pass 4).
- `deck_evidence(engine, history, fmt)`: `known_decklist(viewer)` and one
  `observation_for_player(viewer)` for the hidden-exile count. Raises
  `ValueError` on stale history or `known.complete`. A sighting whose format
  has no bearer keeps empty `cards`.
- `DeckSample(deck, log_probability, weight=1.0)`, `DeckBatch(
  distribution_identity, evidence, seed, samples)`, `DeckBelief` (Protocol:
  `kind`, `identity`, `format`, `sample(evidence, *, count, seed, check)`),
  `validate_deck`.
- One shared sequential completion over `(axis, evidence, next-card weights,
  rng)`, batched over rows, one `fmt.available` per step; sightings and the
  residual both go through it.
- `FormatDeckBelief`: uniform weights, identity
  `format-sequential-uniform/v1` + format identity + fill identity.
- RNG from `(identity, evidence.digest, seed, count)`.

### `deck_mixture.py`, `deck_data.py`, `deck_fit.py`

- `ArchetypeMixture`: keys, weights `[Z]`, probabilities `[Z, cards]`,
  `unseen_probability [Z]`, `alpha`, `iterations`, `seed`, corpus digest;
  content-digest identity; safetensors I/O keyed by definition key.
- `fit_archetype_mixture(decks, keys, *, components=64, alpha=0.05,
  iterations=80, seed=0)`.
- `MixtureDeckBelief(mixture, fmt, sideboard=pad_sideboard)`: log-space
  posterior; off-format known cards carry no likelihood term.
- `deck_data.py`: `DeckExample`, `corpus_decks(PoolCorpus, split)`,
  `reveal(deck, rng)` and a fixed-K form.
- `deck_fit.py`: `DeckArmMetrics`, `score_deck_arm` (nats per draw from
  `log_probability`, multiset NLL, inclusion calibration via
  `CalibrationBin`/`calibration_error`), evidence built with `binding=None`.

### `manabot/sim/search/deck_worlds.py`

- `DeckWorld(sample, engine, deal_seed)`, `DeckWorlds(worlds, infeasible,
  exhausted)`, `EmptyDeckSupport`.
- `hypothesized_worlds(engine, batch, fmt, *, seed, attempts=4, check)` — the one
  admission point: known-vs-evidence check and `validate_deck` per sample.
- `closed_flat_mc_scores(engine, belief, history, *, decks, rollouts, seed,
  max_steps, check=None)` → `ClosedScores(scores, ess, batch, infeasible,
  exhausted, simulations, cap_hits, seconds)`; pooled `Σ w·v / Σ w`, length
  asserted equal to the root's action count.

### Absent and error states

| State | Result |
| --- | --- |
| History behind the engine | `ValueError` from `deck_evidence` |
| Open decklist | `ValueError`: open games use open search |
| Evidence from another format | `ValueError` from `sample` |
| Off-format or over-limit known card | kept in every deck; in-format counts still condition the mixture |
| Tampered or invalid batch | `ValueError` from `hypothesized_worlds` before any branch |
| K = N | every sample is the known main |
| Batch after the root moved | engine `AgentError` |
| Not the viewer's decision, or game over | `ValueError` before sampling |
| Every deck infeasible or exhausted | `EmptyDeckSupport` with both counts |
| Short known sideboard, no unlimited basic | `ValueError` naming the fill |

## Tests

- `tests/belief/test_deck_belief.py`: evidence and digest; stale, open and
  wrong-format refusals; `validate_deck`; K = N; off-format and over-limit
  known cards on a 40+0 deck (the `min_cards` cap case); Constructed three
  main + one sideboard never adds a fifth; determinism; hand-computed
  `log_probability` on a three-card format.
- `tests/belief/test_deck_mixture.py`: planted archetypes; `components=1`
  frequencies; brute-force posterior; safetensors round trip with reordered
  axis and an unseen card at `unseen_probability`; a sighting moves `π(z)`;
  `reveal`; metrics.
- `tests/sim/test_closed_deck_search.py`: the seven Task cases plus
  wrong-viewer refusal.
- `tests/test_package_boundaries.py`: the five modules Torch-blocked.

Checks before publishing: the three files, `tests/test_package_boundaries.py`,
`tests/test_public_api_contract.py`, `uv run python scripts/public_api.py check`.

## Exclusions

Learned completer, report, sighting-bias measurement (Task 2B); closed mode in
`LocalUpdateTeacher`, receipts, admission (Slice 3); a Constructed model
claim; `Env.hidden_slot_classes`; any Rust change; the viewer's own deck.

## Deferred findings

- **`Env.hidden_slot_classes(viewer)`** (review f7): expose
  `commitments.hidden_slots(...).exile_counts()`
  (`managym/src/possible_worlds.rs:451`) so evidence reads exact foretold
  counts; removes the observation read, the `Foretell` statics scrape and the
  `hob.rs` face-down false positive. Also expose the current located bearer
  count (or the extra bearer copies required above `known_main`) so the
  seen-then-foretold zero-support case (finding 10) goes away. A Rust Task of
  its own.

## Docs

Written ahead of implementation:

- `manabot/README.md` (`## Closed-decklist beliefs and search`, plus brief entries under `## Architecture` and the module layout)
- `docs/engine.md` (cross-link from `### Closed-decklist hypotheses`)
- `README.md` (short notes under `## Beside the loop`)
- `experiments/README.md` (mention `experiments/deck_belief.py`)

Details pinned down while writing the examples:

- `manabot.belief.deck_belief.deck_counts(decks, fmt) -> tuple[np.ndarray, tuple[str, ...]]` maps named deck dicts (`Sequence[Mapping[str, int]]`) onto the format's card axis so callers can pass `(counts, keys)` to `fit_archetype_mixture` without reaching into internal axis objects.
- `save_archetype_mixture(mixture, path)` and `load_archetype_mixture(path)` in `manabot.belief.deck_mixture` own safetensors persistence (matching `save_belief_sampler`/`load_belief_sampler` and keeping `ArchetypeMixture` a pure record).
- `check` defaults to `None` on `DeckBelief.sample`, `hypothesized_worlds`, and `closed_flat_mc_scores`; `max_steps` defaults to `2000` on `closed_flat_mc_scores` (matching `managym.Env.flat_mc_scores`).

## Passes

1. **Evidence, floor and plumbing** — `a6050c202`, including the floor's sequential sightings and all 20 focused tests.
2. **Mixture and sightings** — `6d279a20a`; 28 focused tests and six Torch-free import checks passed. Over all 873 held-out trophy decks at K=12, the floor, unigram, and 64-component mixture scored 5.8493, 4.5483, and 3.7333 nats per draw.
3. **Baselines command** — `5809935f0`, verified against the full trophy corpus and with a synthetic-corpus CLI smoke test.
4. **Second-review fixes** — `1248ae6e0`. Beliefs own likelihood, branches admit the whole batch, and baselines skip calibration draws. Focused tests, package boundaries and the public API snapshot passed. The K=12 losses remain 5.849 / 4.548 / 3.733.

5. **Third-review fixes** (next; queued from `scratch/concept-review.html`
   on `89e752528`, options 1a and 2a taken):
   - `ScorableDeckBelief.log_probability` (`manabot/belief/deck_fit.py:15`)
     documents `log P(residual | evidence) - log(R!/∏ r_c!)`, the log of the
     mean ordered density (not the mean of log densities), which is the
     identity `score_deck_arm`'s `multiset_nll` assumes and 2B's
     order-dependent completer must meet.
   - One `residual_counts(axis, evidence, residual) -> np.ndarray | None` in
     `deck_belief.py` beside `completion_counts`, used by both
     `FormatDeckBelief.log_probability` (`deck_belief.py:534`) and
     `MixtureDeckBelief.log_probability` (`deck_mixture.py:259`): rejects
     other-format evidence, non-int or negative counts and residuals whose
     total differs from the remaining main slots; returns zeros when nothing
     remains (K = N on Constructed scores 0.0 like `sample`); keeps the
     uncapped/no-sightings `ValueError` only when draws remain; zero-count keys
     are ignored and a positive off-axis card gives `None` (→ `-inf`) in both.
     Reproductions: `{"Forest": -2}` gave +3.219 / +1.394; a 1-card residual
     on 40-card evidence scored; `{"OffFormat": 0}` gave -inf vs 0.0;
     `{"Forest": 1, "OffA": 1, "OffB": -1}` gave -0.697 on the mixture.
   - `validate_deck` (`deck_belief.py:290`) excuses a public
     `evidence.main_size < fmt.min_cards` the way it already excuses
     `sideboard_size > max_sideboard`, matching `completion_counts`'s cap.
     Reproduction: 20-card roster under `Limited(cards=["Forest","Island"])`
     samples then raises "requires at least 40 main-deck cards".
   - `ClassSighting.__post_init__`: `kind == "foretold"`, positive int
     `count`, unique names stored sorted (an empty `cards` stays allowed: a
     format without a bearer, see `deck_evidence`). `DeckEvidence.__post_init__`
     rejects non-int (including `bool`) section sizes.
   - Tests for each reproduction in `tests/belief/test_deck_belief.py` and
     `test_deck_mixture.py`; rerun the three focused files, package
     boundaries and `scripts/public_api.py check`. Sorted bearer names can
     change the evidence digest only for multi-bearer formats; TLA has one
     bearer, so the Foretell seed-2 fixture should hold. If the PR tables
     move, rerun `experiments.deck_belief baselines` and update them.

Use `uv run --no-sync` with this checkout's debug engine and locked environment.

### Baselines run for the PR description

The published trophy corpus supplied 7,859 training decks and 873 held-out
decks. Each reveal count used prefixes of one seeded shuffle per held-out deck.

| Known cards | Uniform | EM (1) | EM (64) |
| ---: | ---: | ---: | ---: |
| 0 | 5.849 | 4.553 | 3.800 |
| 4 | 5.849 | 4.553 | 3.753 |
| 8 | 5.849 | 4.550 | 3.740 |
| 12 | 5.849 | 4.548 | 3.733 |
| 16 | 5.849 | 4.545 | 3.729 |
| 20 | 5.849 | 4.549 | 3.734 |
| 28 | 5.849 | 4.564 | 3.747 |

Values are nats per unknown draw. On turn three, seat zero knew one opponent
Plains. Removing `off_format` changed the evidence digest and deck draws. The
sampled main decks now had 2/5/3 lands for uniform, 13/19/19 for EM (1), and
19/14/19 for EM (64). Each arm scored both offers with ESS 3.00 and 24 rollouts,
with zero infeasible decks, exhausted decks, or capped rollouts.

| Offer | Uniform | EM (1) | EM (64) |
| --- | ---: | ---: | ---: |
| Cast Fire Nation Cadets | 0.917 | 0.250 | 0.250 |
| Pass priority | 0.917 | 0.250 | 0.333 |
