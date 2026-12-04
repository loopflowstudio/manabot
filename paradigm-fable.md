# The evidence ledger: opponent-hand belief as inverted policy

A design for replacing the single-step `P(H | D, obs)` predictor. Nothing here
is built or measured. Claims about existing code were read at `4adb2de28`;
claims about what the new design will score are predictions and are marked.

## 0. Summary

- **What limits the current paradigm.** MTG-545 and MTG-557 model the hand as
  a function of one viewer snapshot. A hand is not caused by a board. It is
  caused by a deal and then filtered by the opponent's choices. The
  information is in the sequence of those choices, and most of it is in what
  the opponent declined to do. A snapshot keeps only the residue of that
  sequence, so no head on top of it can recover what the input dropped.
- **What replaces it.** Model the other direction, `P(action | hand, public)`,
  and get the hand by Bayes' rule. The physical deal is the exact prior, each
  public opponent event contributes a per-card log-likelihood ratio, and the
  posterior for any proposed deck is an exact Fisher noncentral hypergeometric
  (the DP already in `manabot/belief/fisher.py`). The belief state is a small
  public table, the **evidence ledger**, updated once per public event.
- **Why it cannot collapse to a static prior.** With no events the model is
  the physical deal exactly, by construction, at any training state. Evidence
  enters only through events. The turn-bucket survivorship effect that
  produced 94% of the pilot's gain becomes what it really is: the sum of many
  "did not play this card" observations.
- **First experiment.** One CPU afternoon on the pilot's own journals: an
  event ledger against a clock-only ledger and an event-shuffled control. Pass
  is `event − shuffled ≤ −0.04` nats/card overall and no regression in turns
  1–3. Numbers in section 4.
- **Recommendation on MTG-557.** Run this experiment before the 18-fit
  bake-off. The Fisher DP and the cross-attention block from the bake-off are
  reused; the sequential heads are not.

## 1. Core thesis

### 1.1 The assumption that limits MTG-545 and MTG-557

The current box is: encode one viewer observation `o_t`, score candidate cards
against it, emit `P(H_t | D, o_t)`. All six MTG-557 arms vary how the board
reaches the card scorer. They share three assumptions.

1. **The snapshot is a sufficient statistic.** It is not. The true posterior is

   ```
   P(H_t | history) ∝ P_phys(H_0..t) · ∏_{τ ≤ t, opponent decides} π_opp(a_τ | H_τ, public_τ)
   ```

   Each factor depends on the public state *at the moment of the decision*:
   how much mana was open, what was on the stack, whether a land had been
   played that turn. At the viewer's next decision the lands have untapped,
   the stack is empty and the turn has moved on. The fact "passed turn 3 with
   `{1}{U}` open and made no play" is not on the board at turn 5.

2. **The model should learn the posterior directly.** A discriminative
   `P(H | o)` must learn the prior, the card accounting and the behavior in
   one function. The prior and the accounting are known exactly (the engine
   computes them), and the easiest thing for the model to learn is the part
   that does not depend on `o`: which cards tend to remain in a hand of size
   `h` on turn `k`. That is the 94%.

3. **Each root is an independent example.** Roots are sampled from a game
   (`roots_per_seat`), each with its own encoder pass and one label. The 30
   opponent decisions that preceded the root, each of which is evidence, are
   not inputs, and the hand at each of those moments, which is known in
   hindsight, is not a label.

The pilot's two failures follow from these. Board shuffling costs 0.0138 nats
because the board carries little of the evidence. Turns 1–3 regress because a
free-form posterior has no way to say "nothing has happened yet, so the answer
is the deal", and 77% of its gradient came from turn 7+.

Track 2 in `docs/belief-and-memory.md` proposes a recurrent memory supervised
by hands. That fixes assumption 1 but keeps 2: an opaque `h_t` must still
discover the deal, the accounting, and that evidence about a card stops
applying when the card was drawn after the evidence.

### 1.2 The replacement

**Belief is the inverse of policy.** Learn (or read off the policy) how much
each public opponent event changes the odds that the opponent held each card,
and let exact machinery do the rest:

| Part | Who owns it | Learned? |
| --- | --- | --- |
| Prior over hands given deck and public card flow | engine (`hidden_hand_constraints_json`) | no |
| When each hidden slot was filled | public draw counts, tracked in the ledger | no |
| Evidence per card per event, `ψ(c, e)` | one network | yes |
| Combining evidence over time | prefix sums in log space | no |
| Normalizing over hands, sampling | Fisher DP (`manabot/belief/fisher.py`) | no |

This is the same Bayes rule as the INT-12/INT-17 range tracker
(`manabot/belief/tracker.py`, `likelihood.py`), which was stopped after 1 h 38
min because it evaluated the policy on every enumerated world (903,063 rows
for one trace). The ledger is its tractable form: it keeps one number per
candidate card and draw epoch instead of one per world, and it is exact for
the most common kind of evidence (section 2.4).

## 2. Mechanism and math

### 2.1 Objects

For one viewer and one game:

- **Public events** `e_1, e_2, …`: every publicly visible opponent act or
  declined opportunity, each with the viewer-safe state just before it
  (section 3.2 defines the stream).
- **Draw epochs** `s = 0, 1, …`: the opening hand is epoch 0; each later
  public increase of the opponent's hidden hand (draw step, draw spell,
  bounce of a face-down card) opens an epoch with `d_s` slots.
- **Slot ledger** `r_s(t)`: the expected number of hidden hand slots at time
  `t` that were filled in epoch `s`. `Σ_s r_s(t) = h_t`, the hidden hand size.
- **Evidence** `ψ(c, e) ∈ ℝ`: the log-likelihood ratio of event `e` given that
  one held hidden card is `c`, against that card being absent.
- **Evidence table** `M_t[c, s] = Σ_{e after epoch s opened, e ≤ t} ψ(c, e)`:
  what a copy of `c` drawn in epoch `s` has accumulated.

`c` ranges over candidate definitions, not over a deck. The table is
deck-independent.

### 2.2 The model

Assume the opponent's action likelihood factorizes over held hidden cards:

```
log π_opp(a_τ | H_τ, public_τ) ≈ b(e_τ) + Σ_{i ∈ H_τ} ψ(c_i, e_τ)
```

Then a currently hidden card of definition `c` that arrived in epoch `s`
carries weight `exp(M_t[c, s])`. Marginalizing the arrival epoch with the slot
ledger as its prior gives one weight per card:

```
w_c(t) = (1 / h_t) · Σ_s r_s(t) · exp(M_t[c, s])
```

For a proposed deck `D` with `a_c` unseen copies of `c` (the engine's
`available`), every unseen copy is in the hand or not, tilted by `w_c`, and
exactly `h_t` are in the hand:

```
P(H | D, history) = ∏_c C(a_c, H_c) · w_c^{H_c} / Z_t(D),     Σ_c H_c = h_t
```

This is Fisher's multivariate noncentral hypergeometric with
`φ_c(k) = k · log w_c`: `log_partition`, `multiset_nll` and `draw_multisets`
in `manabot/belief/fisher.py` apply unchanged. Sampling is exact backward
sampling with no network pass.

### 2.3 Updates

All three are public and closed-form.

- **Opponent event `e`.** For every candidate `c` and every open epoch `s`:
  `M[c, s] += ψ(c, e)`. One network pass yields `ψ(·, e)` for all candidates.
- **Hidden draw of `d` cards.** Open epoch `s'` with `r_{s'} = d` and
  `M[·, s'] = 0`. A fresh card is at the prior. This is why the just-drawn
  card stays near the deal however much evidence older cards have.
- **Public exit of a known card `c*` from the hidden hand** (cast, land drop,
  discard, reveal). The card's arrival epoch is uncertain; attribute it:
  `q(s) ∝ r_s · exp(M[c*, s])`, then `r_s −= q(s)`. Epochs whose cards would
  have been played earlier lose less mass. `c*` then leaves through the
  engine's own accounting (`pool`, `known_hand`), as today.

Cards the viewer already knows are in hand stay in `known_hand` and never
enter the ledger.

### 2.4 Why per-card evidence is the right first factorization

The factorization is exact whenever the evidence is a conjunction over held
cards: "they did not do X, and any card enabling X would have made them do
it". Then `π(a | H) = ∏_{i∈H} [c_i does not enable X]`, which is a product
over cards. Examples: a missed land drop (no land among cards held then),
passing with mana open on their own turn against a policy that casts on
curve, attacking into open mana without a trick being used.

It is an approximation for threshold and comparative evidence: "kept seven, so
two to five lands", "cast A when B was also castable". Section 2.7 gives the
two corrections and the experiment decides whether either is needed.

### 2.5 What `ψ` is and how it is trained

`ψ_θ(c, e)` is one network: the existing `ObjectEncoder` over the viewer-safe
rows at the event, an embedding of the public action, and the candidate's
`SemanticCardEncoder` row, combined by the candidate→board cross-attention
block built in MTG-557. The final layer is zero-initialised, so the untrained
model is the physical deal.

**Hindsight likelihood (main signal).** A finished closed game gives the true
hidden hand at every moment. Replay it once per viewer, compute
`ψ[T events, U candidates]` in one batched pass, form `M` and `r` by
cumulative sums, and minimize the exact Fisher NLL of the true hand at every
viewer decision:

```
L = Σ_t NLL_Fisher(H_t ; a(t), w(t), h_t) / Σ_t h_t        (nats per hidden card)
```

- Every encoder pass (one per event) is supervised by every later hand it
  affects. Today each encoder pass yields one label.
- Gradient reaches `ψ(c, e_τ)` from time `t` through a sum, not through a
  chain of recurrent Jacobians, so evidence from turn 2 is trained as directly
  as evidence from turn 9.
- Turn weighting stops being a sampling problem. Early events are inputs to
  every later loss term.

**Policy consistency (grounding, optional).** `ψ` has a definition that does
not involve hand labels:

```
ψ*(c, e) = log E[π(a_e | H) | c ∈ H] − log E[π(a_e | H) | c ∉ H]
```

It can be estimated by dealing counterfactual hands at a retained root
(`materialize_sampled_hand`), reading the acting policy's probability of the
observed public action, and averaging. That is label-free and tracks the
policy as it changes. Uses: a ceiling measurement (section 4), an auxiliary
loss for cards rarely held, and a test that a learned `ψ` means what it
claims. A recurrent state has no such definition to test against.

### 2.6 Why this extracts board and behavior signal, including turns 1–3

- **No path for a static prior.** A function of (card, turn, hand size) can
  only enter as `ψ` on events. If the events are removed the output is the
  deal. So `predictor − physical` at a root with no opponent events is exactly
  zero, and a regression in turns 1–3 can only come from events that happened,
  not from late-game statistics leaking backwards.
- **The early signal is in events a snapshot cannot hold.** Keep or mulligan,
  each land drop made or missed and which land, what was cast on turns 1–3 and
  with how much mana left over, on the play or the draw. Each is an event with
  its own pre-event state.
- **Survivorship is modeled as a consequence.** "Late hands are lands and
  uncastable cards" emerges as accumulated negative evidence on castable
  cards, conditioned on the mana that was actually available each turn, and it
  correctly does not apply to the card drawn this turn.
- **Explaining-away is partly free.** Fisher's normalizer couples cards: mass
  removed from castable two-drops moves to everything else in proportion to
  copies. The slot ledger couples time: casting a card moves the suspicion it
  explained off the older epochs.

### 2.7 Beyond the mean field, only if measured to matter

1. **A count potential.** Add `g_t(ℓ)` over the number of lands (or of
   instant-speed cards) in the hidden hand. The DP gains one small axis
   (`slots × lands`, at most 12 × 12). This covers keep/mulligan thresholds.
2. **Particle correction.** Draw `K` hands from the Fisher posterior, evaluate
   the true `π_opp` at the last few opponent decisions on counterfactual
   worlds, and reweight. This is the exact filter with the ledger as its
   proposal. It needs the opponent's policy, so it applies to self-play and
   known bots.

### 2.8 Deck evidence for free (hypothesis)

`Z_t(D) / C(N_D, h_t)` is the model's likelihood of the observed behavior
under deck `D`. It could multiply `DeckSample.weight` in `pooling_weights`, so
a deck full of cards the opponent evidently does not hold is downweighted. Not
part of the first experiment.

## 3. Architecture in Manabot

### 3.1 Data structures

All in `manabot/belief/`, Torch-free, internal (nothing joins
`PUBLIC_MODULES`).

```python
@dataclass(frozen=True, slots=True)
class PublicEvent:
    kind: int                 # index into the event vocabulary
    actor: int                # 0 viewer, 1 opponent
    definition_id: int        # public card of the event, 0 if none
    hidden_delta: int         # change in the opponent's hidden hand size
    rows: PolicyObservation   # viewer rows immediately before the event

@dataclass(frozen=True, slots=True)
class EvidenceLedger:
    """Public belief state of one viewer: per-card evidence by draw epoch."""
    candidates: np.ndarray    # [U] definition ids, sorted
    evidence: np.ndarray      # [U, S] float64, M
    slots: np.ndarray         # [S] float64, r; sums to the hidden hand size
    events: int               # how many public events it has absorbed
    identity: str             # digest of the predictor and the event prefix

def advance(ledger: EvidenceLedger, events: Sequence[PublicEvent],
            psi: np.ndarray) -> EvidenceLedger: ...        # pure, section 2.3
def card_log_weights(ledger: EvidenceLedger) -> np.ndarray: ...   # [U] log w_c
def hand_potentials(ledger: EvidenceLedger, inputs: HandInputs) -> np.ndarray: ...
                                                           # [rows, cards, slots] for fisher.py
```

A ledger is a value: `advance` returns the next one. Size is about
55 candidates × 25 epochs of float64.

`HandBelief.sample` changes its evidence argument from one observation to a
ledger; `HandConditions`, `HandDraw`, `validate_hand_counts` and
`materialize_sampled_hand` are unchanged.

The backend protocol shrinks to one method:

```python
class EventEvidenceModel(Protocol):
    def evidence(self, events: Sequence[PublicEvent],
                 candidates: np.ndarray) -> np.ndarray: ...   # [T, U] ψ
```

### 3.2 Rust/Python boundary

The network needs viewer-safe rows at moments when the viewer is not deciding.
That is the one engine change, and it is Track 2's stream with a sharper
contract.

- **Engine (`managym/src/agent/`).** A per-viewer public checkpoint log,
  opt-in by positive capacity like decision memory. A checkpoint is appended
  at: each public zone change of an opponent card; each change in the
  opponent's hidden hand size; each combat declaration; and each time the
  opponent passes priority, coalesced to one per step and stack state. Each
  holds the event header and the viewer's v11 observation rows from just
  before it, interned by prefix the way decision-memory rows are.
- **Viewer safety.** Whether a checkpoint exists depends on public facts only.
  A pass is recorded whether or not the opponent had more than one legal
  action and whether or not `skip_trivial` fired. This removes the
  `decision_memory.rs` `space.actions.len() <= 1` leak instead of inheriting
  it. Search clones do not append; rollback snapshots preserve the log.
- **Python.** `managym.recording` exposes the log read-only. The ledger is a
  pure function of the log and a predictor, cached by event-prefix digest, so
  a player needs no hidden mutable state: the engine owns the history.
- **For the first experiment no engine change is needed.** `replay_closed_game`
  already visits every recorded decision and `env.observation_for_player(viewer)`
  gives the viewer's rows there. That stream exists only where the opponent had
  a real choice, which is the leak above; section 4 measures how much of the
  result depends on it.

### 3.3 Torch and MLX

- The only learned function is `ψ`: `ObjectEncoder` + the `CrossAttention`
  block from `hand_heads.py` + a zero-initialised scalar output. Its
  parameters keep the flat `q`/`k`/`v`/`out` names, so the existing Torch→MLX
  loading applies.
- `advance`, the Fisher DP, likelihood and sampling are host NumPy float64 and
  shared. Cross-backend parity is `max |Δψ|` on a fixed event list; identical
  `ψ` gives bit-identical hands for a seed.
- Training needs a differentiable ledger and DP. Torch has
  `fisher_log_partition`; the ledger is two `cumsum`s and a `logsumexp`. MLX
  gets the same after adoption, as the plan already does for the winning head.
- Checkpoint: `opponent-hand-predictor/v1` with a new header value naming the
  evidence model. Older headers raise the `ValueError` naming `b97334650`.

### 3.4 Search

Today (`install_predicted_hands`): encode the root, then for each proposed
deck run a head pass per drawn card (sequential heads) or one potential pass
(Fisher).

With the ledger:

1. Between decisions, as public events arrive: one encoder pass per event,
   batched over the events since the viewer last acted (typically 3–15).
2. At the root: `hand_potentials(ledger, inputs)` and `draw_multisets` for all
   `M` decks. No network pass. Expected well under the incumbent's ~5 ms p95
   at 32 decks, to be measured.
3. `materialize_sampled_hand`, `flat_mc_scores_fixed_world` and the receipts
   are unchanged. `hand_belief_identity` becomes the ledger identity.

The network cost moves out of the search budget and is paid once per event
rather than once per search call.

### 3.5 Policy

The ledger is Track 3's "one opponent-hand channel", with a defined meaning:

- per candidate card, `log w_c` (evidence) and the Fisher marginal `E[H_c]`
  from one forward-backward pass of the DP;
- a known card has `E[H_c]` equal to its known copies; an oracle or
  counterfactual edit sets the same fields.

It stays detached from the policy loss. Because the ledger is public and
deterministic given the predictor, it can be computed in collection and stored
with the rows like any other prepared input.

### 3.6 Self-play training

`SelfPlay.hand_belief` keeps its place and its decoupled optimizer. The unit
of data changes from sampled roots to whole games: one replay walk per
finished game yields the event list, the per-decision conditions and the hands
for both viewers. That walk is the one Track 3 wants to share with
`deck_belief`.

### 3.7 What is deleted or replaced

If the experiment passes:

| Goes | Why |
| --- | --- |
| `HandHead` (additive) and `FilmHead` as hand heads, both backends | no snapshot head remains |
| `sequential_draw`, `draw_hidden_hands`, `hand_likelihood` and its 16-order fallback, `MAX_EXACT_STATES`, `NextCard` | every likelihood is exact through the DP |
| `prefixes_per_row`, `roots_per_seat`, root stratification, `root_weights` | whole-game training has no root sampling |
| `HandTrajectoryRoot` sampling in `hand_trajectories.py` | replaced by event trajectories |
| `FisherHead`'s free `φ_c(k)` table and the deck-attention arm | `φ` is `k · log w_c` from the ledger |
| Five of six bake-off arms and the 18-fit run | the comparison becomes ledger against the best snapshot arm |
| Track 2's recurrent `h_t` and "attend to K summaries" for the hand model | the ledger is the memory |

Kept: `manabot/belief/fisher.py`, `CrossAttention`, `HandConditions`,
`HandInputs`, `candidate_queries`, the checkpoint container, the search
receipts, and `experiments/hand_belief.py` scoring and bootstrap helpers.

Later candidates, outside this change: the exact-range tracker stack
(`range.py`, `tracker.py`, `likelihood.py`, `population.py`) and the
history-feature `LearnedHandSampler` in `sim/search/sampling.py`. Three
generations of hand belief coexist; the ledger is meant to be the one that
stays. `DecisionMemory` can go if the checkpoint log also serves the policy.

## 4. The first experiment

**Question.** Does evidence attached to public events predict the hidden hand
beyond what card, turn and hand size predict?

**Setup.** The pilot's data and protocol, so numbers are comparable:
`f93f655f2` journals, 1,200 heuristic training games, the same 96 held-out
games (1,478 roots, 4,683 hidden cards), true deck, nats per hidden card,
game-resampled paired bootstrap. Local CPU, no rental, cost cap USD 0. Events
come from `replay_closed_game` plus `observation_for_player(viewer)`; no
engine change.

**Arms.**

| Arm | `ψ` reads | Purpose |
| --- | --- | --- |
| Physical | nothing | 2.2233 in the pilot |
| Clock ledger | card, event kind, turn, hand size | the static-prior ceiling expressed as a ledger; expected near the pilot's shuffled 2.0003 |
| Event ledger | card, public action, viewer rows before the event | the paradigm |
| Event-shuffled | the event ledger scored with another game's event stream at the same turns, own deck, counts and epochs | how much the actual events matter |
| Own-decisions-only | the event ledger restricted to events at the viewer's own decisions and turn boundaries | bounds what the pause leak contributes |
| Pilot predictor | — | 1.9866, shuffled 2.0003, from the report |

One fit per learned arm, hidden 64, same encoder settings as the bake-off,
whole-game batches, until a 50-game dev slice moves less than 0.005 nats/card
over the last fifth of training. Estimated two to three hours in total. This
is an exploratory run under the repository's rules; its report ends it.

**Pass (all four).**

1. `event − event-shuffled ≤ −0.04` nats/card overall, 95% interval excluding
   −0.0138. That is three times the pilot's board effect and the same bar
   MTG-557 committed for its best head.
2. Turns 1–3: `event − physical ≤ 0`, interval upper bound at most +0.005.
   The pilot was +0.0151.
3. Turns 4–6: `event − clock ≤ −0.03`. The pilot's interval there spanned zero.
4. `event ≤ 1.95` overall, below both the pilot predictor and its shuffled
   control.

**Kill.** `event − event-shuffled > −0.02` at convergence, or criterion 2
fails with the interval above zero. Then event-conditioned evidence is no
better than a board snapshot on this surface, and the next step is the ceiling
check below, not more architecture.

**Ceiling check (run only on kill or a marginal result).** On 100 held-out
roots, estimate `ψ*` by counterfactual deals at the opponent's decisions
(`materialize_sampled_hand`, 16 hands with and 16 without each candidate, the
heuristic's action, smoothing 0.05), run the same ledger, score it. It uses no
hand labels and no training. If this also gains less than 0.03 nats/card over
the clock ledger, the heuristic's behavior does not carry more, and hand-belief
work on this surface should stop in favour of `w64` data or the oracle-hand
probe. If it gains much more than the learned ledger, the factorization is
fine and the learned `ψ` is the weak part. Whether the native heuristic can be
queried on a materialized branch from Python was not verified.

**If it passes, in order.** The same run on `w64` journals; the best MTG-557
snapshot arm fitted once on the same roots for a direct comparison; the engine
checkpoint log; open-decklist search Elo against uniform deals.

## 5. Risks, blind spots and costs

**Things that could make it wrong.**

- **The factorization may be too coarse.** Threshold and comparative evidence
  is not a product over cards. Corrections exist (2.7) but each adds
  machinery. The experiment's `own-decisions` and ceiling arms are how to tell
  a factorization problem from a learning problem.
- **The signal may not be there.** A greedy heuristic leaves strong traces. A
  trained policy that sometimes holds cards leaves weaker ones, and a strong
  policy that bluffs leaves ambiguous ones. The pass on heuristic games does
  not transfer to `w64` automatically.
- **Knowing the hand may not improve play.** Likelihood is not Elo. The
  oracle-hand probe in Track 3 bounds the value of any hand belief and has not
  been run. It is cheap and could reasonably come first; this design does not
  depend on its order but its result could make the whole line low priority.
- **Slot attribution is approximate.** `r_s` is an expectation, and soft
  attribution of exits ignores correlations between epochs. Library
  manipulation, tutors, "draw then discard", foretell and face-down exile
  change what an epoch means. `hand_conditions` already returns `None` for
  foretold and face-down cases; the ledger would need to skip the same roots
  at first.

**Things that are structurally awkward.**

- **Opponent mismatch.** `ψ` encodes one population's behavior. Against a
  different opponent the posterior is confidently wrong, which is worse than
  the deal. A temperature `β ∈ [0, 1]` on the evidence (`β = 0` is the deal)
  is the obvious guard and needs a held-out calibration per opponent
  population. Deliberate deception by an adaptive opponent is not handled.
- **Self-play circularity.** Once the policy reads the ledger, the behavior
  the ledger models depends on the ledger. Keeping it detached and trained on
  lagged games is the usual answer, not a proof of stability.
- **Viewer safety is a new surface.** The checkpoint log must be defined from
  public facts only, and "the opponent passed priority here" has to be
  recorded for forced passes too. Getting this wrong recreates the Arena-pause
  leak with a model trained to exploit it. The first experiment runs on a
  leaky stream by necessity and says so.
- **Deck uncertainty.** Evidence is deck-independent by assumption. In closed
  games the meaning of an action depends on what the opponent could hold;
  that dependence is dropped. Section 2.8 is a hypothesis, not a result.

**Costs.**

- One engine feature (checkpoint log with viewer rows), with capture, prefix
  interning, snapshot/rollback and recording paths. This is the largest item
  and it is on Track 2's list already.
- One encoder pass per public event during play and collection. At the
  probe's ~5 training steps/s on CPU this is not free in self-play; it should
  be measured on the L4 before enabling it in a recipe.
- Whole-game training holds `T × U` evidence and one DP per decision per game
  in memory; batches are games, not roots.
- The sequential heads built in MTG-557 (`film`, `cross_attention` as draw
  heads) and their MLX mirrors are discarded if this passes. The Fisher DP,
  the attention block and the protocol work carry over.

**What this design does not claim.** It has no measurement behind it. The
pass numbers are bars, not forecasts with evidence. The pilot shows the
snapshot carries little; it does not show the events carry more. That is what
the experiment is for.
