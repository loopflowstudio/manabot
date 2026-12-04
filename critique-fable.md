# Adversarial review of `scratch/plan.md` (closed-decklist search)

Read against the code at `bc4d2ac17f`. Nothing was built or run; every claim
below is from reading. Items marked **verify** are ones I could not settle by
reading alone.

Verdict: the core move (hypothesize a deck, then the closed game is an open
game) survives. Six things in the plan do not, and three of them are my own
earlier recommendations.

| # | Finding | Severity |
|---|---------|----------|
| A1 | `sideboard_size` is not viewer knowledge; with a finite metagame it identifies the deck | blocks Slice 1 |
| A2 | `seen` is derived from current state, so it forgets cards the viewer has seen | blocks the contract |
| A3 | Public ids encode the true deck's alphabetical layout; the §1.4 test cannot pass as written | blocks the proof |
| A4 | The opponent's decision log (true hands) is carried into the branch | verify, likely leak |
| B1 | `hand=` cannot be computed by any existing sampler without redoing engine arithmetic | drop it |
| B2 | "Runs unchanged" is false for `LocalUpdateTeacher` | re-scope Slice 1 |
| C1 | `MetagameBelief` on `tla_trophies` measures deck lookup, not closed search | changes the experiment |
| C2 | Refusal → weight zero is statistically wrong and breaks the pure filter | redesign |
| C3 | `CardPoolBelief` is the old "independent remainder" flaw under a new name | replace |
| D1 | `DeckBelief[State]` is a second history fold with no staleness binding | redesign |

---

## A. Engine: leaks and edge cases

### A1. `KnownDecklist.sideboard_size` discloses what a closed game hides

`player_data` (`managym/src/agent/observation.rs:1430`) gives a closed viewer
no sideboard counts at all. The plan adds `sideboard_size` to a "viewer-safe"
record and then filters on it: `MetagameBelief`'s indicator includes
`|d_sb| = sb_size`.

In `experiments/tla_trophies.py:78-84` a deck's sideboard is the rest of its
draft pool (`pool.cards − human_build`), so its size varies by pool. Over a
finite metagame that one integer can cut the support to a handful of decks
before a card is played. A closed-trained policy never sees it. This is a real
information leak into search, and it flatters the Slice 1 result.

`main_size` is fine (library + hand + public zones are all counted publicly).

Fix: remove `sideboard_size` from the record. `hypothesize_decklist` requires
`|deck.sideboard| ==` the true outside-game count internally (it must, to fill
the slots), but a mismatch has to be handled without telling the caller the
size: pad or truncate the hypothesized sideboard deterministically in the
engine, or accept `sideboard` as "at least the seen Lessons" and fill the rest
from the hypothesized list in canonical order. Either way the size never
crosses the boundary. My earlier five-field record had this hole too.

### A2. `seen` is a snapshot, not what the viewer has learned

The plan computes `seen_main` from public zones, `known_hand`,
`library_facts` and inspection. Those are current-state facts. `known_hand`
minima are dropped when hand cards leave (CLAUDE.md: "removing hand cards
clears hand minima"), and library facts die at a shuffle. So a card the viewer
watched go back into a hidden zone (shuffled in from the graveyard, revealed
from the library top before a shuffle) leaves `seen`. Consequences:

- `hypothesize_decklist` accepts a deck without a card the viewer knows is in
  the list. The branch contradicts the viewer's knowledge. This breaks the
  repo's own rule for hidden-card facts (lossy is fine, wrong is not).
- `seen` is not monotone, so `update(state, seen, obs)` receives shrinking
  evidence. `∏ C(d_c, seen_c)` computed from the current snapshot silently
  forgets it. A Python-side running maximum cannot repair this: it cannot tell
  one copy seen twice from two copies.

Fix: the engine owns one monotone per-viewer fact, "physical cards of the
opponent whose identity this viewer has learned", kept as a `CardId` set and
updated by the same hooks that maintain `known_hand`/`known_library`.
`KnownDecklist.seen_*` is its name-count projection, and the slot rewrite is
then trivially defined: rewrite exactly the cards not in the set. One caveat
to decide deliberately: a `CardId` ledger can over-claim by one copy when a
revealed-then-hidden copy and a later-played copy are the same name and the
viewer could not have told them apart. The sound version counts the maximum
number of copies simultaneously provable. Pick one and write it down.

### A3. Public ids already leak the true list, and they break §1.4

`Game::new` allocates objects in `deck.main` map order
(`managym/src/flow/setup.rs:79-95`), so a card's `PublicId` and slot are its
alphabetical rank in the true decklist. Observations expose `id`
(`observation.rs:48, 371, 901`). In a closed game, seeing the opponent's
Mountain with id 60 says 18 of their cards sort before "Mountain". That is a
pre-existing closed-decklist leak, independent of this plan, and it should be
its own bug Task (shuffle the roster allocation order under `Closed`, or
allocate ids at first reveal).

It matters here twice:

- §1.4 cannot be built as written. Two games with different opponent decks do
  not reach "the same viewer-visible state": the seen cards carry different
  ids. The test either fails or quietly uses decks crafted to align ranks.
- Slot order is not neutral. The plan sorts free slots by `ObjectId::slot()`
  and assigns names in order, which makes the result a function of rank. But
  the seen cards sit at true-deck ranks among them, so anything ordered by
  slot (action-space order, default trigger order, `first-legal` truncation)
  differs between two true decks under the same `(deck, seed)`. "Byte-identical
  seeded rollout trajectories" fails whenever a seen card's relative slot
  differs.

Better proof, and cheaper to write: a metamorphic test in the style of
`conformance.rs:1028-1037`. Take one closed game. Clone it and replace every
viewer-unseen opponent printing with a different admissible multiset (a
different true deck with identical public history and ids, by construction).
Call `hypothesize_decklist(viewer, deck, seed)` on both. Assert the two
branches are equal as whole states (snapshot bytes), not just as observations.
Whole-state equality enumerates every leak mechanically, including the ones
below that nobody has listed yet.

### A4. What else in the branch still depends on the true deck

Rewriting printings is necessary, not sufficient. From reading:

- **Opponent decision log.** `branch_from_game` (`agent/env.rs:280-284`)
  forks both seats' `DecisionLog`s. The opponent's log holds its own-view
  snapshots, i.e. its true past hands. A rollout policy that reads decision
  memory then acts on the true list inside a "hypothesized" world. The open
  path has the same shape (true hand history), but under `Open` the list is
  not secret; under `Closed` it is exactly the secret. **Verify** what an
  own-view record contains; if it names hand cards, the opponent's log must be
  blanked or rebuilt in a hypothesized branch (`blank_decision_memory` exists
  as a seat ablation).
- **Rules RNG.** `determinize` leaves the game RNG alone
  (`flow/search.rs:41-42`). **Verify** that `Rollout` reseeds before stepping;
  otherwise a branch replays the real game's future shuffles.
- **`reset_setup`.** The branch `Env` keeps the true `GameSetup`
  (`env.rs:292`). Any accessor that returns it from a branch returns the real
  list.
- **Opponent's private suspended choice.** `refresh_sampled_decision` rebuilds
  the listed decision kinds. A hypothesized deck can make a retained selection
  predicate unsatisfiable in ways an open redeal never does (no card of that
  type left in the list). See C2.
- **Admission strictness.** `admit_deck` is submitted-deck admission. Fixed
  setups (`PlayerConfig::new`) bypass it, so a real opponent deck can be one
  that admission rejects. Then the truth is outside the hypothesis support.
  The hypothesis check should be "defined non-token cards", no stricter than
  what created the game. **Verify** what `admit_deck` enforces beyond that.

### A5. Smaller engine points

- `determinize_zones` and `HiddenHandConstraints::for_viewer` assert
  `decklist_known` (`search.rs:173-176`, `possible_worlds.rs:431-434`), which
  the plan keeps closed-false. §1.3 has to change those two asserts to the
  sampling authority, or every hypothesized branch panics.
- "Free slots = unseen minus known_hand/known_library witnesses" requires
  naming the witness object, and the true copy's slot is true-deck-dependent.
  Rewrite all unseen slots (including the known-hand and known-library names)
  and let `hidden_hand_partition` / `reserve_library_facts` pick canonical
  witnesses, as they already do.
- `foretold` does not belong on a decklist record. It is a zone count the
  viewer's observation already carries. `KnownDecklist` should be about the
  list: `main_size`, `seen_main`, `seen_sideboard`, `complete`, source identity.
- `hypothesized_for` must stay out of the state digest and viewer hash (or the
  identity postcondition fails) and needs a decision for snapshots
  (`state/hash.rs`, `flow/interchangeable.rs` destructure exhaustively). The
  safe default: not serialized, so a restored branch fails closed.
- Step 5 (open ⇒ deck must equal the real one) makes the call a renamed
  `determinize` under `Open`. Fine, but say so; do not let callers branch on
  mode.

---

## B. API: what is irreversible

`managym` is published and `main` is patch-clean, so `known_decklist_json` and
`hypothesize_decklist` are permanent until 0.3.0 the day they merge.
`manabot.belief` is not in `PUBLIC_MODULES`, so `DeckBelief` can change. What
is frozen forever on the manabot side is evidence: receipt schemas, belief and
metagame identities, registration `player_spec` keys.

### B1. Drop `hand=` from `hypothesize_decklist`

This is the largest new crack, and it undoes the point of naming the deck.

- No existing sampler can produce the argument. A hand sampler needs
  `hidden_hand_constraints_json`, which is refused on the closed root and only
  exists on a hypothesized branch. To call `hypothesize_decklist(hand=…)` the
  caller must compute `deck − seen`, the known-library reservation, known-hand
  minima and the foretold bound in Python: the caller-side zone arithmetic the
  concept review removed.
- `KnownDecklist` cannot support it either. It merges "seen and public" with
  "seen but still hidden" (known hand, known library), and the hand pool needs
  them apart.
- It gives the call two contracts. `materialize_hand` is acting-viewer-only
  (`possible_worlds.rs:511-513`, `UnsupportedActingPrompt`); `determinize`
  works at any root. So the same function is legal or not depending on an
  optional argument.
- The stated saving is one clone per world. A clone is small next to a
  depth-N batched rollout.

The composition already exists and is the open path:
`b = hypothesize_decklist(viewer, deck, seed)`, then
`b.hidden_hand_constraints_json(viewer)` and `b.materialize_sampled_hand(…)`.
Ship that. If a joint (deck, hand) network later shows the extra clone
matters, add the argument then, with a measurement.

### B2. `LocalUpdateTeacher` does not run unchanged

`search` (`manabot/sim/search/local_update.py:316-350`) prepares the hand
sampler against the root and reads `engine.hidden_hand_constraints_json` on
the root. Under a hypothesis the constraints are per deck, so preparation,
`validate_hand`, `world_identity`, `belief_digest` and the single `HandBatch`
in the receipt all become per-world. `verify_replay` and
`local_search_source_sha256` follow. That is a new receipt schema and a new
arena source identity: frozen evidence, not a wiring detail.

For the `MetagameBelief` slice no hand sampler is needed at all: the
`determinize` inside `hypothesize_decklist` is already the exact uniform deal,
which is what `PhysicalHandSampler` computes. So the honest Slice 1 shape is a
third sampling mode ("deck belief, native deal") with its own receipt version,
and the per-world hand-sampler path is a later slice.

### B3. Receipts under-record the belief

The plan records `deck.identity()`, `deck_belief.identity` and `log_p`.
Existing receipts also bind the sampling distribution at that root
(`belief_digest`, `sampling_probabilities`). Without a digest of the belief
state, replay cannot check that the decks were drawn from the claimed
posterior. Add it before the schema freezes.

### B4. Registration

`local_update` specs are validated by exact key set
(`registration.py:167-184`). Adding a deck-belief key needs the same
"older records keep their bytes" handling as `rollout_evidence`. Derive "this
kind samples hidden worlds" from the kind table; a self-declared flag is the
name list again. Record the metagame in `information_boundary`: a player that
holds the opponent's exact deck population is not on equal footing with a
checkpoint player, and arena tables should show it.

---

## C. Statistics and ML

### C1. `MetagameBelief` on `tla_trophies` is not the experiment it looks like

I recommended this baseline. It is exact for its generative model and that is
the problem.

- With a finite population of distinct draft decks, two or three seen
  nonland cards identify the deck. From then on the search has an open
  decklist. Slice 1 would report "closed search works" from a run that is
  open search after turn three, on training decks.
- The corpus has a held-out split (`manabot/pools.py`). Every held-out
  opponent has zero support. Slice 1 has no fallback, so the player errors
  mid-game the first time a seen card contradicts every deck. Worse is the
  step before that: seen cards happen to fit a wrong deck, and the search is
  confidently wrong.
- Real Limited opponents are always novel decks. The baseline does not
  degrade toward that case; it falls off.

The likelihood itself is right under "plays are a uniform sample": the
unknown-hand and library factors cancel because all supported decks share
`N`. Selection by the opponent's policy (lands and cheap spells show first)
is ignored, which is acceptable for a baseline if stated.

### C2. Refusal → zero weight is wrong twice

- `determinize` gives up after 64 seeded attempts (`search.rs:138-162`). A
  feasible deck can be refused by bad luck; zeroing it biases the posterior.
  `selection_hidden_weight` already computes exact feasibility; the engine
  should return a typed "infeasible" distinct from "sampling exhausted".
- Even exact feasibility is the wrong evidence. The correct factor is
  `P(commitment satisfiable | deck)`, a fraction, and the 64-retry loop
  conditions the deal on the deck while discarding that factor across decks.
  Rejecting the (deck, deal) pair jointly and redrawing both is correct and
  simpler: one attempt per pair, no retry loop inside.
- The protocol has no way to express it. `State` is immutable and owned by
  the player; "zero that deck out" from inside the search loop is hidden
  mutation, and replay must reproduce the rejection sequence.

Same family: the `[unseen_foretell(d) ≥ foretold]` indicator is 0/1 while the
engine's own hand measure weights by `falling(bearers, F)`
(`possible_worlds.rs:1036-1044`). The joint over (deck, hand) is then not one
coherent measure. Small, but note it in the belief's docstring.

### C3. `CardPoolBelief` is the flaw the concept review rejected

A uniform or frequency-weighted completion "with no colour heuristics" is not
unopinionated. It is a strong prior that decks are five-colour piles with
arbitrary land counts. Rollouts against it face an opponent that cannot cast
its draws, values come out optimistic, and the search overextends. The plan
moved this from v1 to Slice 2, but it is the only belief with support exactly
where closed search matters (C1).

A heuristic-free prior with full support exists and is one class, not two
plus a fallback switch: **metagame deck with substitutions**. Generative
model: pick a population deck `m` by prior, then replace `k` of its cards with
pool cards, `k` geometric with rate `ρ`. Posterior over `m` is the plan's
formula with each seen card absent from `m` costing a factor instead of
zeroing it; sampling takes `m`, swaps the missing seen cards in for random
unseen ones of `m`, and returns an admitted deck. Land counts, colours and
curves come from data. `ρ = 0` is `MetagameBelief` exactly. It never has zero
support, so there is no cliff and no second class.

### C4. Deck × hand coupling

The factorization is exact. The learned factors are not interchangeable the
way the plan (and my earlier review) says:

- A learned hand sampler is bound to one rollout policy and one vocabulary
  (`SamplerSchema.card_names`, `sampler.policy_identity`). An open-trained
  checkpoint is neither the closed policy's sampler nor wide enough for a
  population. "Zero engine changes" is true; "reuse the checkpoint" is not.
- At inference the hand sampler conditions on a hypothesized deck that may
  contradict the behaviour in its history features (they held up two blue
  mana; the sampled deck has no blue instants). It was trained only on true
  decks. That is out of distribution in exactly the worlds where the deck
  belief is wrong, and it will not announce itself.
- Behavioural evidence bears on both factors. A deck belief that ignores
  behaviour plus a hand belief that uses it double-uses nothing, but it also
  leaves the largest signal (what they did with which mana) out of the deck
  posterior. Fine for the baseline; say that the first learned model should be
  the deck one, since hand-given-deck is already near-hypergeometric.

### C5. `sample` returns an undefined float

`list[tuple[Deck, float]]`: log-probability, importance weight, or a receipt
field? For the metagame it is exact. For any sampler with rejection or repair
(C3, a masked autoregressive net) the normalized probability is intractable
and the sampler's proposal differs from its posterior. Define the estimator:
`DeckSample(deck, weight)` with root values `Σ wᵢvᵢ / Σ wᵢ`. That also lets
the metagame belief return distinct decks with weights (stratified) instead of
K draws with replacement from a three-deck posterior.

`log_prob(...) -> float` cannot train anything: no gradient, no batch, and
library code may not pick a backend. Keep it off the protocol; the metagame
class can expose it for evaluation.

---

## D. `DeckBelief[State]`

### D1. A second fold over the same history, without the guard the first has

`ViewerHistory` (`manabot/belief/state.py:70-136`) is already an ordered,
immutable fold over transitions, and it refuses to advance out of order or be
used at a stale root (`current_revision`, `current_viewer_state_hash`; the
teacher checks both at `local_update.py:317`, `sampling.py:88-93`). The plan
calls it an "order-invariant bag-of-events". The bag is the feature encoder in
`public_sampler_input`; the history is ordered.

The plan adds a parallel fold with an opaque `State`:

- Nothing ties a `State` to the root being searched. The existing invariant
  (belief matches this observation) is lost for the new, more dangerous
  variable.
- `update(state, seen, obs)` does not receive the transition. A filter has to
  diff snapshots to learn what the opponent did; `advance` gets the receipt
  and the actor.
- The two motivating implementations want different things. An amortized net
  needs only the latest evidence, so `initial/update` is ceremony. A recurrent
  filter needs every transition exactly once in order, so call cadence becomes
  unstated contract (forced decisions are skipped; rollout data has to replay
  the fold).
- `managym.Observation` is ambiguous: the native live object or
  `managym.decision.Observation` (semantic JSON)? They differ (`focus`,
  events). Decision memory is only present when capture is on.

Simpler: one evidence value, one owner. The player keeps `ViewerHistory`
(extended if the deck model needs more than commitments), and

```python
class DeckBelief(Protocol):
    identity: str
    def sample(self, known: KnownDecklist, history: ViewerHistory,
               *, count: int, seed: int, check: Callable[[], None]
               ) -> DeckBatch: ...
```

matching `SearchHandSampler` (`seed` and `check`, not a `Generator`, so
receipts replay). A filtering implementation memoizes on `history.identity`.
`DeckBatch` carries the decks, weights and a digest of the distribution (B3).
No type parameter, no cadence contract, staleness checked where it already is.

### D2. Naming

`Metagame` is fine. `hypothesize_decklist` is fine. `seen_main` under `Open`
meaning "the whole list" is a stretch; `known_main` reads correctly in both
modes and matches the record's name.

---

## E. Slices

The plan's Slice 1 is engine + new receipt schema + admission rule + belief +
a result on training decks. Proposed:

1. **Engine only.** Monotone seen ledger (A2), `known_decklist_json` without
   sideboard size or foretold, `hypothesize_decklist(viewer, deck, seed)`
   without `hand=`, sampling authority, typed infeasible error, the
   metamorphic whole-state test (A3). File the public-id leak separately.
2. **Plumbing proof.** K hypothesized branches × native `flat_mc_scores`. It
   needs no receipt change and proves the loop. Its number is not evidence:
   random playouts barely care which deck they face. (That is the flaw in my
   earlier "flat MC first" recommendation, and why the plan was right to want
   MMD for the result.)
3. **The result.** `LocalUpdateTeacher` deck-belief mode with its receipt
   version, substitution belief (C3), evaluated on held-out decks, with two
   bracketing arms: `ρ = 0` on training decks (oracle-ish ceiling) and the
   closed policy with no search (floor).

## Summary

Keep: hypothesize a whole deck; slot rewrite on a clone; sampling authority
separate from observation visibility; one admission rule.

Change before building:

1. Remove `sideboard_size` (leak) and `foretold` from `KnownDecklist`; make
   `seen` a monotone engine fact.
2. Drop `hand=`; compose with the existing hand calls on the branch.
3. Replace the two-game §1.4 test with a metamorphic whole-state test; fix the
   public-id layout leak as its own bug.
4. Blank or rebuild the opponent's decision log in hypothesized branches
   (verify), and confirm rollouts reseed.
5. One belief class with full support (metagame + substitutions) instead of
   `MetagameBelief` + `CardPoolBelief`; evaluate on held-out decks.
6. Joint (deck, deal) rejection instead of zeroing refused decks; typed
   infeasible error.
7. `DeckBelief.sample(known, history, count, seed, check)` over the existing
   `ViewerHistory`; no `State`, no `log_prob`, defined weights, state digest in
   receipts.
8. Treat `LocalUpdateTeacher` closed mode as a new receipt schema and source
   identity, after an engine-only slice and a flat-MC plumbing proof.
